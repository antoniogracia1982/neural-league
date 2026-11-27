"""Gestora aprendida: regresión bayesiana contextual con etiquetas diferidas.

La IA gestora NO usa una fórmula fija de rentabilidad+antigüedad para decidir.
Aprende a predecir rendimiento neto futuro sobre muestras posteriores al
momento de la decisión. Antes de tener etiquetas usa exploración fría.
Los límites económicos (DD, suelo global, cupo 20) NO son aprendidos.
"""
import json
import math
import time
import numpy as np
from storage_v5 import StorageV5, utc_ms, json_d
from market import BAR_MS
from correlation_v502 import CorrelationEngine
import adaptive_manager as am
import counterfactual as cf

FEATURES=am.FEATURES

def cap(x,limit=4.0):return am.cap(x,limit)


def shadow_is_stale(db,cfg,model_id):
    '''Señal verificable de deterioro prolongado; no fuerza swaps sin aspirantes.'''
    acc=db.db.execute('SELECT equity,observed_bars,closed FROM shadow_accounts WHERE model_id=?',
                      (model_id,)).fetchone()
    member=db.db.execute('SELECT entry_bars FROM shadow_memberships WHERE model_id=?',
                         (model_id,)).fetchone()
    if not acc or not member:return False
    age=int(acc['observed_bars'])-int(member['entry_bars'])
    min_age=max(288,int(getattr(cfg,'lab_future_horizon_bars',2000)))
    if age<min_age or float(acc['equity'])>=cfg.strategy_capital-1.0:
        return False
    recent=db.db.execute('SELECT equity FROM shadow_observations WHERE model_id=? '
                         'ORDER BY candle_ts DESC LIMIT 289',(model_id,)).fetchall()
    if len(recent)<145:return False
    return float(recent[0]['equity'])<=float(recent[-1]['equity'])+.05


def top_is_stale(db,cfg,model_id):
    '''TOP persistente negativo y sin recuperación reciente: candidato a relevo controlado.'''
    row=db.db.execute("SELECT equity,observed_bars FROM models WHERE id=? AND status='active'",
                      (model_id,)).fetchone()
    membership=db.db.execute('SELECT entry_bars FROM top_memberships WHERE model_id=?',
                             (model_id,)).fetchone()
    if not row or not membership:return False
    age=int(row['observed_bars'])-int(membership['entry_bars'])
    min_age=max(288,int(getattr(cfg,'lab_future_horizon_bars',2000)))
    if age<min_age or float(row['equity'])>=cfg.strategy_capital-1.0:return False
    recent=db.db.execute('SELECT equity FROM observations WHERE model_id=? '
                         'ORDER BY candle_ts DESC LIMIT 289',(model_id,)).fetchall()
    if len(recent)<145:return False
    return float(recent[0]['equity'])<=float(recent[-1]['equity'])+.05


class PortfolioManager:
    def __init__(self,db:StorageV5):
        self.db=db
        self.cfg=db.cfg
        self.seed=self.cfg.seed
        self.corr=CorrelationEngine(db)

    def features(self,m,active,context=None):
        return am.features(self.db,m,active,self.corr,context)

    def _resolve_samples(self,current_ts):
        # Nuevas muestras: la rama independiente las resuelve en PAPER.
        # Legado: solo recuperar etiquetas si toda la trayectoria original es
        # comprobable; una salida/hueco invalida, no se usa un cero ni un dato posterior.
        self.db.db.execute("""UPDATE manager_samples SET resolution='RAMA_CENSURADA',resolved_ms=?
          WHERE resolved_ms IS NULL AND id IN (SELECT sample_id FROM counterfactuals WHERE state='censored')""",(utc_ms(),))
        pending=self.db.db.execute("""SELECT s.* FROM manager_samples s
          WHERE s.resolved_ms IS NULL AND s.due_ts<=? AND NOT EXISTS
          (SELECT 1 FROM counterfactuals c WHERE c.sample_id=s.id) ORDER BY s.id""",(current_ts,)).fetchall()
        resolved=0
        for s in pending:
            table='observations' if s['venue']=='top' else 'shadow_observations'
            rows=self.db.db.execute(f"""SELECT candle_ts,equity FROM {table}
              WHERE model_id=? AND candle_ts>? AND candle_ts<=? ORDER BY candle_ts""",
              (s['model_id'],s['start_ts'],s['due_ts'])).fetchall()
            expected=list(range(s['start_ts']+BAR_MS,s['due_ts']+1,BAR_MS))
            membership=('TOP_EXIT','TOP_EXIT_RISK','TOP_ENTER') if s['venue']=='top' else ('SHADOW_EXIT','SHADOW_ENTER','TOP_ENTER')
            changed=self.db.db.execute('SELECT 1 FROM membership_events WHERE model_id=? AND event IN (?,?,?) AND ts>? AND ts<=? LIMIT 1',
                        (s['model_id'],*membership,max(s['start_ts']+BAR_MS,s['created_ms'] or 0),s['due_ts']+BAR_MS)).fetchone()
            if changed or [r['candle_ts'] for r in rows]!=expected or not rows:
                self.db.db.execute("UPDATE manager_samples SET resolution='LEGADO_SIN_TRAYECTORIA',resolved_ms=? WHERE id=? AND resolved_ms IS NULL",(utc_ms(),s['id']))
                continue
            eq=np.asarray([s['start_equity']]+[r['equity'] for r in rows],dtype=float)
            reward=float(eq[-1]-eq[0]-.25*np.max(np.maximum.accumulate(eq)-eq))
            self.db.db.execute("UPDATE manager_samples SET learned_reward=?,resolved_ms=?,resolution='LEGADO_CONTINUO' WHERE id=? AND resolved_ms IS NULL",(reward,utc_ms(),s['id']))
            resolved+=1
        return resolved

    def _fit(self):
        # Los vectores V5.3 se amplían con ceros neutrales; V5.2 no se reinterpretan.
        trained=am.fit_predictor(self.db)
        mode='MODELO_APRENDIDO_V55' if trained['trained'] else 'EXPLORACION_INICIAL_V55'
        self.db.db.execute('''INSERT INTO manager_weights(id,updated_ms,samples,weights,model_version)
              VALUES(1,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
              updated_ms=excluded.updated_ms,samples=excluded.samples,
              weights=excluded.weights,model_version=excluded.model_version''',
              (utc_ms(),trained['n'],json_d(trained['weights'].tolist()),mode))
        self._fit_info=trained
        return trained['weights'],trained['A'],trained['n'],mode

    def _sample(self,m,features,ts):
        if m['status'] in ('qualified','retired'):return
        venue='top' if m['status']=='active' else 'shadow'
        t='observations' if venue=='top' else 'shadow_observations'
        s=self.db.db.execute(f'''SELECT candle_ts,equity FROM {t} WHERE model_id=?
                                 ORDER BY candle_ts DESC LIMIT 1''',(m['id'],)).fetchone()
        if s is None:return
        prev=self.db.db.execute('''SELECT id FROM manager_samples WHERE model_id=? AND venue=?
                   AND start_ts>=? LIMIT 1''',
                   (m['id'],venue,s['candle_ts']-(self.cfg.manager_horizon_bars-1)*BAR_MS)).fetchone()
        if prev:return
        if int(s['candle_ts'])!=ts:return
        with self.db.atomic():
            market=self.db.db.execute('SELECT last_ts FROM live_market WHERE id=1').fetchone()
            if not market or market['last_ts']!=ts:return
            current=self.db.db.execute('SELECT status FROM models WHERE id=?',(m['id'],)).fetchone()
            if not current or current['status']!=m['status']:return
            cur=self.db.db.execute("""INSERT INTO manager_samples
                 (model_id,created_ms,start_ts,due_ts,venue,start_equity,features)
                 VALUES(?,?,?,?,?,?,?)""",(m['id'],utc_ms(),ts,ts+self.cfg.manager_horizon_bars*BAR_MS,
                 venue,s['equity'],json_d([float(x) for x in features])))
            if not cf.start_sample(self.db,cur.lastrowid,m['id'],venue,ts,ts+self.cfg.manager_horizon_bars*BAR_MS):
                self.db.db.execute("UPDATE manager_samples SET resolved_ms=?,resolution='SIN_SNAPSHOT' WHERE id=?",(utc_ms(),cur.lastrowid))

    def _audit_similarity(self,mid,other_ids,action,mode):
        summary=self.corr.against(mid,other_ids)
        reference=summary['most_similar']
        pair=self.corr.pair(mid,reference) if reference is not None else None
        self.db.db.execute('''INSERT INTO selection_correlations
            (created_ms,model_id,reference_id,action,similarity,pearson,
             observations,source,selection_mode) VALUES(?,?,?,?,?,?,?,?,?)''',
            (utc_ms(),mid,reference,action,pair['similarity'] if pair else None,
             pair['pearson'] if pair else None,pair['observations'] if pair else 0,
             pair['source'] if pair else None,mode))

    def _pair_novelty(self,outgoing,incoming):
        n=self.db.db.execute("""SELECT COUNT(*) n FROM counterfactuals
            WHERE kind='swap' AND model_id=? AND peer_id=?""",(outgoing,incoming)).fetchone()['n']
        return 1./math.sqrt(1+int(n))

    def _candidate_evidence(self, mid, model=None):
        """Evidencia histórica y supervivencia PAPER, sin premiar solo antigüedad."""
        model = model or self.db.model(mid)
        summary = self.db.db.execute(
            "SELECT * FROM robustness_summary WHERE model_id=?", (mid,)).fetchone()
        segments = self.db.db.execute(
            "SELECT pnl,trades FROM robustness_segments WHERE model_id=? ORDER BY segment_no",
            (mid,)).fetchall()
        if summary:
            robust_trades = int(summary['combined_trades'])
            positive_segments = sum(float(r['pnl']) > 0 for r in segments)
            segment_count = len(segments)
        else:
            robust_trades = int((model['val_trades'] or 0) if model else 0)
            positive_segments = int(bool(model and float(model['val_pnl'] or 0) > 0))
            segment_count = 1 if model else 0
        account = self.db.db.execute(
            'SELECT observed_bars,closed,equity,stopped FROM shadow_accounts WHERE model_id=?',
            (mid,)).fetchone()
        membership = self.db.db.execute(
            'SELECT entry_bars FROM shadow_memberships WHERE model_id=?', (mid,)).fetchone()
        survival_bars = max(0, int(account['observed_bars']) - int(membership['entry_bars'] or 0)) if account else 0
        survival_closes = int(account['closed']) if account else 0
        shadow_net = float(account['equity']) - self.cfg.strategy_capital if account else None
        positive_ratio = positive_segments / max(1, segment_count)
        trade_strength = min(1., math.log1p(max(0, robust_trades)) / math.log1p(200.))
        evidence_score = trade_strength * positive_ratio
        survival_score = (min(1., survival_bars / max(1, self.cfg.min_survival_bars)) *
                          min(1., survival_closes / max(1, self.cfg.min_survival_trades)))
        return dict(robust_trades=robust_trades, positive_segments=int(positive_segments),
                    segment_count=int(segment_count), evidence_score=float(evidence_score),
                    survival_bars=survival_bars, survival_closes=survival_closes,
                    survival_score=float(survival_score), shadow_net=shadow_net,
                    shadow_stopped=bool(account['stopped']) if account else False)

    @staticmethod
    def _portfolio_curve_stats(returns, start_equity):
        values=np.asarray(returns,dtype=float)
        if len(values)==0:return dict(net=0.,drawdown=0.,volatility=0.,loss_bars=0)
        curve=float(start_equity)+np.cumsum(values)
        full=np.concatenate(([float(start_equity)],curve))
        peak=np.maximum.accumulate(full)
        dd=float(np.max((peak-full)/np.maximum(peak,1e-9)))
        return dict(net=float(np.sum(values)),drawdown=dd,
                    volatility=float(np.std(values)),loss_bars=int(np.count_nonzero(values<0)))

    def _model_direction_mix(self, mid, venue, since_ts):
        trades='trades' if venue=='top' else 'shadow_trades'
        positions='positions' if venue=='top' else 'shadow_positions'
        membership_table='top_memberships' if venue=='top' else 'shadow_memberships'
        boundary_col='entry_bar'
        membership=self.db.db.execute(f'SELECT {boundary_col} boundary FROM {membership_table} WHERE model_id=?',(mid,)).fetchone()
        if membership and membership['boundary'] is not None:
            since_ts=max(int(since_ts),int(membership['boundary']))
        rows=self.db.db.execute(
            f'''SELECT side,notional FROM {trades} WHERE model_id=? AND opened_ts>=?
                UNION ALL SELECT side,notional FROM {positions} WHERE model_id=?''',
            (mid,int(since_ts),mid)).fetchall()
        long=sum(float(r['notional']) for r in rows if r['side']=='LONG')
        short=sum(float(r['notional']) for r in rows if r['side']=='SHORT')
        gross=long+short
        return dict(long=long,short=short,gross=gross,
                    bias=(long-short)/gross if gross else 0.)

    def _current_membership_returns(self, mid, venue):
        status='active' if venue=='top' else 'shadow'
        series=self.corr.live_returns(mid,status,self.corr.structural_bars)
        if venue=='top':
            row=self.db.db.execute('SELECT entry_bar FROM top_memberships WHERE model_id=?',(mid,)).fetchone()
            boundary=int(row['entry_bar']) if row and row['entry_bar'] is not None else 0
            return {ts:value for ts,value in series.items() if ts>boundary}
        row=self.db.db.execute('SELECT entry_bar FROM shadow_memberships WHERE model_id=?',(mid,)).fetchone()
        boundary=int(row['entry_bar']) if row and row['entry_bar'] is not None else 0
        return {ts:value for ts,value in series.items() if ts>boundary}

    def _portfolio_swap_metrics(self, loser_id, candidate_id, active_returns,
                                active_sum, active_coverage):
        """Compara TOP actual contra TOP con una sustitución en las mismas velas."""
        loser=self._current_membership_returns(loser_id,'top')
        candidate=self._current_membership_returns(candidate_id,'shadow')
        common=sorted(loser.keys() & candidate.keys())
        if common:
            cutoff=common[-1]-(self.corr.structural_bars-1)*BAR_MS
            common=[ts for ts in common if ts>=cutoff]
        if len(common)<self.cfg.portfolio_min_common_bars:
            return dict(available=False,reason='HISTORIAL_COMUN_INSUFICIENTE',observations=len(common))
        coverage=float(np.mean([active_coverage.get(ts,0)/max(1,len(active_returns)) for ts in common]))
        if coverage < self.cfg.portfolio_min_coverage:
            return dict(available=False,reason='COBERTURA_TOP_INSUFICIENTE',
                        observations=len(common),coverage=coverage)
        base=[];swapped=[];other=[];cand=[]
        for ts in common:
            old=float(loser[ts]);new=float(candidate[ts])
            rest=float(active_sum.get(ts,old))-old
            other.append(rest);cand.append(new)
            base.append(rest+old);swapped.append(rest+new)
        start_ts=int(common[0])
        base_row=self.db.db.execute(
            'SELECT equity FROM global_equity WHERE candle_ts<=? ORDER BY candle_ts DESC LIMIT 1',
            (start_ts,)).fetchone()
        start_equity=float(base_row['equity']) if base_row else self.cfg.global_capital
        before=self._portfolio_curve_stats(base,start_equity)
        after=self._portfolio_curve_stats(swapped,start_equity)
        loss_stat=self.corr._stat({t:float(v) for t,v in zip(common,cand)},
                                  {t:float(v) for t,v in zip(common,other)},
                                  'PAPER_PORTFOLIO',self.cfg.portfolio_min_common_bars)
        exposure=self.corr.portfolio_exposure()
        since=start_ts-self.corr.structural_bars*BAR_MS
        outgoing_mix=self._model_direction_mix(loser_id,'top',since)
        incoming_mix=self._model_direction_mix(candidate_id,'shadow',since)
        reference_gross=max(outgoing_mix['gross'],self.cfg.entry_usdc)
        current_long=max(0.,exposure['long_notional']-outgoing_mix['long'])
        current_short=max(0.,exposure['short_notional']-outgoing_mix['short'])
        add_long=reference_gross*(1+incoming_mix['bias'])/2
        add_short=reference_gross*(1-incoming_mix['bias'])/2
        gross_after=current_long+current_short+add_long+add_short
        net_after=current_long-current_short+add_long-add_short
        imbalance_after=abs(net_after)/gross_after if gross_after else 0.
        return dict(available=True,observations=len(common),coverage=coverage,
                    delta_net=after['net']-before['net'],
                    dd_before=before['drawdown'],dd_after=after['drawdown'],
                    dd_delta=after['drawdown']-before['drawdown'],
                    vol_before=before['volatility'],vol_after=after['volatility'],
                    loss_overlap=(loss_stat['loss_overlap'] if loss_stat else None),
                    directional_before=exposure['directional_imbalance'],
                    directional_after=imbalance_after,
                    current_net=before['net'],swapped_net=after['net'])

    def _record_portfolio_decision(self, bar_ts, loser_id, candidate_id, expected_net,
                                   expected_lcb, uncertainty, evidence, portfolio,
                                   corr_summary, decision, reason):
        portfolio=portfolio or {}
        self.db.db.execute('''INSERT INTO manager_portfolio_decisions(
          bar_ts,created_ms,incumbent_id,candidate_id,expected_net,expected_lcb,uncertainty,
          evidence_trades,positive_segments,survival_bars,survival_closes,
          portfolio_delta_net,portfolio_dd_before,portfolio_dd_after,portfolio_dd_delta,
          portfolio_vol_before,portfolio_vol_after,loss_overlap,pearson_recent,
          pearson_structural,pearson_robustness,directional_imbalance_before,
          directional_imbalance_after,decision,reason)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
          (int(bar_ts),utc_ms(),int(loser_id) if loser_id is not None else None,
           int(candidate_id),float(expected_net),float(expected_lcb),float(uncertainty),
           int(evidence.get('robust_trades',0)),int(evidence.get('positive_segments',0)),
           int(evidence.get('survival_bars',0)),int(evidence.get('survival_closes',0)),
           portfolio.get('delta_net'),portfolio.get('dd_before'),portfolio.get('dd_after'),
           portfolio.get('dd_delta'),portfolio.get('vol_before'),portfolio.get('vol_after'),
           portfolio.get('loss_overlap'),corr_summary.get('recent_max_pearson'),
           corr_summary.get('structural_max_pearson'),corr_summary.get('robustness_max_pearson'),
           portfolio.get('directional_before'),portfolio.get('directional_after'),
           str(decision),str(reason)[:500]))
    def _calibration(self):
        """Desconfianza contextual si aumentan errores de predicción recientes.
        Solo etiquetas completas de la gestora; una racha plana no crea falsa certeza.
        """
        rows=am.training_rows(self.db,400)
        if len(rows)<40:return dict(deteriorating=False)
        X=np.asarray([r[1] for r in rows]);y=np.asarray([r[2] for r in rows])
        w=getattr(self,'_fit_info',{}).get('weights',np.zeros(len(FEATURES)))
        errors=np.abs(y-X@w)
        recent=float(np.mean(errors[:min(80,len(errors)//2)]))
        older=float(np.mean(errors[-min(80,len(errors)//2):]))
        return dict(deteriorating=recent>max(.08,older*1.5))

    def evaluate(self,allow_replacements=True):
        if self.db.get_meta('kill_switch','0')=='1':return dict(action='KILL_SWITCH')
        row=self.db.db.execute('SELECT last_ts FROM live_market WHERE id=1').fetchone()
        if not row:return dict(action='ESPERANDO_DATOS')
        current_ts=int(self.db.get_meta('last_processed_candle',str(row['last_ts'])))
        if current_ts!=int(row['last_ts']):return dict(action='ESPERANDO_PAPER')
        labeled=self._resolve_samples(current_ts)
        weights,a,n,mode=self._fit()
        fit_info=getattr(self,'_fit_info',dict(weights=weights,A=a,n=n,trained=('MODELO_APRENDIDO' in mode),informative=n,residual=.35))
        market_info=am.market_context(self.db)
        active=list(self.db.active())
        shadow=list(self.db.shadow_models())
        # Rotación justa por último examen, NO por fecha de generación.
        qualified=list(self.db.candidate_batch(current_ts))
        scores={};data={};uncertainties={};vectors={}
        swap_weights,swap_n,swap_bars=cf.fit_swaps(self.db,2*len(FEATURES)+1)
        self.corr=CorrelationEngine(self.db)
        inverse_a=np.linalg.solve(a,np.eye(len(FEATURES)))
        for m in active+shadow+qualified:
            f=self.features(m,active,market_info)
            if f is None:continue
            self._sample(m,f,current_ts)
            if fit_info['trained']:
                prediction,uncertainty=am.predict(f,fit_info)
            else:
                # Priori OOS atenuado: OOS no es PAPER independiente.
                # La evidencia PAPER de cierres efectivos va sustituyendo al prior.
                evidence=min(1.,max(0.,float(f[13])))
                paper_projection=float(f[7])*5.
                prediction=(1-evidence)*.06*cap(float(m['val_pnl'] or 0.),3.)+evidence*paper_projection
                # Mayor incertidumbre en modelos apenas probados, no mayor premio de antigüedad.
                uncertainty=.35+(1-evidence)*.30
            if self.cfg.mode=='laboratory' and self.cfg.lab_variant=='learned':
                # La evaluación prospectiva es una señal complementaria;
                # la gestora conserva controles de PAPER y evidencia marginal.
                ep=self.db.db.execute('SELECT forecast_json FROM evaluator_predictions WHERE model_id=?',(m['id'],)).fetchone()
                if ep:
                    forecast=json.loads(ep['forecast_json'])
                    if forecast.get('trained'):
                        prediction=.5*prediction+.5*float(forecast['net'])
                        uncertainty=max(uncertainty,float(forecast['uncertainty']))
            vectors[m['id']]=f; scores[m['id']]=prediction;uncertainties[m['id']]=uncertainty;data[m['id']]=m
            self.db.db.execute('''INSERT INTO manager_scores(
              id,updated_ms,bar_ts,status,predicted_net,uncertainty,top_net,shadow_net,
              paper_recent,smoothness,effective_closes,concentration,bars,similarity,mode)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
              updated_ms=excluded.updated_ms,bar_ts=excluded.bar_ts,status=excluded.status,
              predicted_net=excluded.predicted_net,uncertainty=excluded.uncertainty,
              top_net=excluded.top_net,shadow_net=excluded.shadow_net,
              paper_recent=excluded.paper_recent,smoothness=excluded.smoothness,
              effective_closes=excluded.effective_closes,concentration=excluded.concentration,
              bars=excluded.bars,similarity=excluded.similarity,mode=excluded.mode''',
              (m['id'],utc_ms(),current_ts,m['status'],prediction,uncertainty,
               float(f[5])*5,float(f[6])*5,float(f[8])*5,float(f[10]),
               float(f[13]),float(f[12]),float(f[15]),float(f[23]),mode))
        top_limit=self.cfg.max_active
        pending_enter={r['model_id'] for r in self.db.db.execute('''SELECT model_id FROM manager_requests
                                                WHERE action='ENTER_TOP' AND state='pending' ''')}
        pending_exit={r['model_id'] for r in self.db.db.execute('''SELECT model_id FROM manager_requests
                                               WHERE action='EXIT_TOP' AND state='pending' ''')}
        pair_pending=self.db.db.execute("SELECT 1 FROM manager_requests WHERE action IN ('REPLACE_TOP','OBSERVE_TOP') AND state IN ('pending','processing')").fetchone()
        capacity=top_limit-len(active)-len(pending_enter)+len(pending_exit)
        trial_ready=[];mature=[]
        for m in shadow:
            evidence=self._candidate_evidence(m['id'],m)
            if evidence['survival_bars']>=self.cfg.min_shadow_bars:
                trial_ready.append(m)
            # La sustitución TOP requiere evidencia PAPER cerrada y supervivencia.
            # Una posición abierta por sí sola no equivale a evidencia estadística.
            if (evidence['survival_bars']>=self.cfg.min_survival_bars and
                    evidence['survival_closes']>=self.cfg.min_survival_trades and
                    not evidence['shadow_stopped']):
                mature.append(m)

        # Precalcular una sola vez los retornos de los miembros TOP. Para cada
        # pareja saliente/entrante se reconstruye la cartera contrafactual con
        # los mismos timestamps, sin volver a recorrer los otros 19 modelos.
        active_returns={mid:self._current_membership_returns(mid,'top')
                        for mid in [m['id'] for m in active]}
        active_sum={};active_coverage={}
        for series in active_returns.values():
            for ts,value in series.items():
                active_sum[ts]=active_sum.get(ts,0.)+float(value)
                active_coverage[ts]=active_coverage.get(ts,0)+1

        def expected_lcb(mid):
            uncertainty=float(uncertainties.get(mid,.65))
            # Exploración fría: se conserva la capacidad de admitir OOS aptos.
            # Con predictor entrenado se exige un margen de confianza mayor.
            z=.75 if fit_info['trained'] else .05
            return float(scores.get(mid,-1e9)-z*uncertainty)

        def evidence_rank(mid):
            return self._candidate_evidence(mid,data.get(mid))

        def diversity_summary(mid,others):
            return self.corr.against(mid,others)

        def diversified(mid,others,portfolio=None):
            summary=diversity_summary(mid,others)
            if summary['max_similarity'] is None or summary['max_similarity']<self.cfg.max_corr:
                return True
            # La similitud deja de ser veto absoluto: solo bloquea clones que no
            # mejoran materialmente la expectativa ni la cartera que los recibe.
            reference=summary.get('most_similar')
            uplift=scores.get(mid,-1e9)-scores.get(reference,-1e9)
            material=max(.25,.5*float(uncertainties.get(mid,.65)))
            marginal=(portfolio or {}).get('delta_net')
            portfolio_better=(marginal is not None and marginal>.25) or (
                (portfolio or {}).get('dd_delta') is not None and portfolio['dd_delta']<-.005)
            return uplift>material or portfolio_better

        calibrations=self._calibration()
        effective=fit_info['informative']
        basic_explore=min(.70,max(.08,1.-np.log1p(effective)/np.log1p(500)))
        exploration=min(.85,basic_explore + (.25 if calibrations['deteriorating'] else 0.))
        eval_bar=int(current_ts//BAR_MS)
        explore_slot=(eval_bar%max(1,int(round(1/max(.08,exploration))))==0)

        pool=sorted(shadow+qualified,key=lambda m:(
            expected_lcb(m['id']), evidence_rank(m['id'])['evidence_score'],
            evidence_rank(m['id'])['survival_score'], scores.get(m['id'],-1e9),
            -float(diversity_summary(m['id'],[x['id'] for x in active])['max_similarity'] or 0.)
        ),reverse=True)
        selected=[]
        occupied=[m['id'] for m in active]+list(pending_enter)
        if capacity>0:
            for m in pool:
                if len(selected)>=capacity:break
                mid=m['id']
                if mid in pending_enter or expected_lcb(mid)<=0:continue
                summary=diversity_summary(mid,occupied)
                if not diversified(mid,occupied):
                    self._record_portfolio_decision(current_ts,None,mid,scores[mid],expected_lcb(mid),
                        uncertainties.get(mid,.65),evidence_rank(mid),{},summary,'RECHAZADA',
                        'CLON_SIN_MEJORA_MATERIAL')
                    continue
                self.db.enqueue(mid,'ENTER_TOP','V55_PRIORIDAD_PROFIT_EVIDENCIA_CARTERA',
                                scores[mid],mode)
                self._audit_similarity(mid,occupied,'ENTER_TOP',mode)
                self._record_portfolio_decision(current_ts,None,mid,scores[mid],expected_lcb(mid),
                    uncertainties.get(mid,.65),evidence_rank(mid),{},summary,'ADMISION_TOP',
                    'PLAZA_LIBRE_CANDIDATA_APROBADA')
                pending_enter.add(mid);occupied.append(mid);selected.append(mid)

        elif allow_replacements and not pair_pending and trial_ready:
            veterans=[]
            for m in active:
                entry=self.db.db.execute('SELECT entry_bars FROM top_memberships WHERE model_id=?',
                                         (m['id'],)).fetchone()
                baseline=int(entry['entry_bars']) if entry else 0
                if int(m['observed_bars'])-baseline>=self.cfg.manager_min_tenure_bars:
                    veterans.append(m)
            horizons=cf.fit_horizon_models(self.db,len(FEATURES),kind='swap')

            def swap_forecast(loser,candidate):
                f=np.concatenate(([1.],vectors[loser['id']],vectors[candidate['id']]))
                available=[(h,info) for h,info in horizons.items() if info['ready']]
                if not available:
                    return scores[candidate['id']]-scores.get(loser['id'],0.),f,False
                weights=[];values=[]
                for h,info in available:
                    forecast=float(f@info['weights'])*math.sqrt(12/h)
                    reliability=math.sqrt(info['distinct']) / max(.15,info['mae'])
                    weights.append(reliability);values.append(forecast)
                return float(np.average(values,weights=weights)),f,True

            candidates=[]
            for loser in veterans:
                if loser['id'] in pending_exit:continue
                portfolio_ids=[x['id'] for x in active if x['id']!=loser['id']]
                for candidate in mature:
                    cid=candidate['id']
                    if cid in pending_enter:continue
                    ev=evidence_rank(cid)
                    # Prioridad 1: expectativa neta positiva. Prioridad 2: cierres
                    # suficientes; prioridad 3: supervivencia PAPER ya observada.
                    if ev['robust_trades']<self.cfg.min_valid_trades:continue
                    if ev['survival_bars']<self.cfg.min_survival_bars or ev['survival_closes']<self.cfg.min_survival_trades:continue
                    lcb=expected_lcb(cid)
                    if lcb<=0:continue
                    gain,f,learned=swap_forecast(loser,candidate)
                    forced_top=(top_is_stale(self.db,self.cfg,loser['id'])
                                and scores[cid]>=scores[loser['id']]+.5)
                    uncertainty=float(uncertainties.get(cid,.65)+uncertainties.get(loser['id'],.65))
                    gain_lcb=gain-(.75 if fit_info['trained'] else .05)*uncertainty
                    if learned and gain_lcb<=0 and not forced_top:continue
                    if not learned and gain<=0 and not explore_slot and not forced_top:continue
                    portfolio=self._portfolio_swap_metrics(loser['id'],cid,active_returns,
                                                           active_sum,active_coverage)
                    corr_summary=diversity_summary(cid,portfolio_ids)
                    if not diversified(cid,portfolio_ids,portfolio):
                        continue
                    # Orden lexicográfico explícito: expectativa > evidencia >
                    # supervivencia > mejora marginal de cartera > diversificación.
                    marginal=portfolio.get('delta_net') if portfolio.get('available') else -1e9
                    dd_delta=portfolio.get('dd_delta') if portfolio.get('available') else 0.
                    diversity=-(corr_summary.get('max_similarity') or 0.)
                    candidates.append(dict(
                        rank=(int(forced_top),lcb,ev['evidence_score'],ev['survival_score'],marginal,-dd_delta,
                              -float(portfolio.get('directional_after',self.corr.portfolio_exposure()['directional_imbalance'])),
                              diversity),
                        optimistic=gain+exploration*uncertainty*.20*self._pair_novelty(loser['id'],cid),
                        gain=gain,gain_lcb=gain_lcb,novelty=self._pair_novelty(loser['id'],cid),
                        loser=loser,candidate=candidate,features=f,learned=learned,forced=forced_top,
                        uncertainty=uncertainty,lcb=lcb,evidence=ev,portfolio=portfolio,
                        correlation=corr_summary))
            candidates.sort(key=lambda x:(x['rank'],x['optimistic'],x['novelty']),reverse=True)
            # Auditoría acotada: se conservan los diez mejores pares evaluados
            # por vela, no miles de filas repetidas en cada actualización.
            for item in candidates[:10]:
                self._record_portfolio_decision(current_ts,item['loser']['id'],
                    item['candidate']['id'],scores[item['candidate']['id']],item['lcb'],
                    item['uncertainty'],item['evidence'],item['portfolio'],item['correlation'],
                    'CANDIDATA_EVALUADA','RANKING_JERARQUICO_V55')

            real_swap=False
            if candidates and (explore_slot or fit_info['trained'] or any(c['forced'] for c in candidates)):
                for item in candidates[:64]:
                    # El predictor debe anticipar ventaja neta. En frío se permite
                    # exploración solo cuando el pronóstico diferencial es positivo.
                    if fit_info['trained'] and item['gain_lcb']<=0 and not item['forced']:continue
                    if not fit_info['trained'] and item['gain']<=0 and not item['forced']:continue
                    loser=item['loser'];candidate=item['candidate']
                    if self.db.enqueue_pair(loser['id'],candidate['id'],'REPLACE_TOP',current_ts,
                                            json_d(item['features'].tolist()),item['gain'],mode):
                        self._audit_similarity(candidate['id'],
                            [x['id'] for x in active if x['id']!=loser['id']],
                            'RELEVO_TOP',mode)
                        self._record_portfolio_decision(current_ts,loser['id'],candidate['id'],
                            scores[candidate['id']],item['lcb'],item['uncertainty'],
                            item['evidence'],item['portfolio'],item['correlation'],
                            'RELEVO_PROPUESTO',('DETERIORO_TOP_CONTROLADO' if item['forced'] else 'MEJORA_ESPERADA_Y_EVALUACION_MARGINAL'))
                        if item['forced']:
                            self.db.event('INFO','TOP_ROTACION_DETERIORO',
                                          f'#{loser["id"]} → #{candidate["id"]}: pérdidas persistentes, sustituto con mayor expectativa')
                        pending_exit.add(loser['id']);pending_enter.add(candidate['id'])
                        selected.append(candidate['id']);real_swap=True
                    break

            if not real_swap and veterans:
                # El contrafactual KEEP continúa explorando salientes diferentes.
                counts=dict((int(r['model_id']),int(r['n'])) for r in self.db.db.execute("""
                    SELECT model_id,COUNT(*) n FROM counterfactuals
                    WHERE kind='swap' GROUP BY model_id"""))
                for loser in sorted(veterans,key=lambda m:(counts.get(m['id'],0),scores.get(m['id'],0.))):
                    portfolio_ids=[x['id'] for x in active if x['id']!=loser['id']]
                    possibilities=[]
                    for candidate in trial_ready:
                        if candidate['id'] in pending_enter:continue
                        novelty=self._pair_novelty(loser['id'],candidate['id'])
                        gain,f,learned=swap_forecast(loser,candidate)
                        possibilities.append((novelty,uncertainties.get(candidate['id'],0.),
                                              gain,candidate,f,learned))
                    if not possibilities:continue
                    novelty,_,gain,candidate,f,learned=max(
                        possibilities,key=lambda x:(x[0],x[1],x[2],-x[3]['id']))
                    if self.db.enqueue_pair(loser['id'],candidate['id'],'OBSERVE_TOP',current_ts,
                                            json_d(f.tolist()),gain,mode):
                        pending_enter.add(candidate['id'])
                        self._record_portfolio_decision(current_ts,loser['id'],candidate['id'],
                            scores.get(candidate['id'],0.),expected_lcb(candidate['id']),
                            uncertainties.get(candidate['id'],.65),evidence_rank(candidate['id']),{},
                            diversity_summary(candidate['id'],portfolio_ids),'OBSERVACION_CONTRAFACTUAL',
                            'EXPLORACION_KEEP_SIN_SUSTITUCION')
                    break
        # No seleccionadas: SHADOW no afecta la cuenta global de 5.000 USDC.
        pending_shadow={r['model_id'] for r in self.db.db.execute("SELECT model_id FROM manager_requests WHERE action='ADD_SHADOW' AND state='pending'")}
        free_shadow=max(0,self.cfg.max_shadow-len(shadow)-len(pending_shadow))
        for m in sorted(qualified,key=lambda m:scores.get(m['id'],-1e9),reverse=True):
            if free_shadow<=0:break
            if m['id'] in pending_enter or m['id'] in pending_shadow:continue
            self.db.enqueue(m['id'],'ADD_SHADOW','CANDIDATA_APTA_OOS_NO_ELEGIDA',mode=mode)
            pending_shadow.add(m['id']);free_shadow-=1
        # Con SHADOW lleno, reservar una oportunidad de exploración por vela.
        # Selección del incumbente y aspirante por predictor/incertidumbre;
        # tenure mínimo evita expulsiones antes de completar una evaluación.
        # Se prioriza quien menos veces/menos recientemente estuvo en SHADOW.
        shadow_swap=0
        shadow_weights,shadow_n,shadow_bars=cf.fit_swaps(self.db,2*len(FEATURES)+1,'shadow_swap')
        if allow_replacements and free_shadow==0 and len(shadow)>=self.cfg.max_shadow:
            incumbents=[];challengers=[]
            for m in shadow:
                row=self.db.db.execute("""SELECT s.observed_bars,COALESCE(t.entry_bars,0) base
                    FROM shadow_accounts s LEFT JOIN shadow_memberships t USING(model_id) WHERE s.model_id=?""",(m['id'],)).fetchone()
                if row and row['observed_bars']-row['base']>=self.cfg.min_shadow_bars and m['id'] in scores and m['id'] not in pending_enter:
                    incumbents.append(m)
            for m in qualified:
                if m['id'] in pending_enter or m['id'] in pending_shadow or m['id'] not in scores:continue
                row=self.db.db.execute('SELECT exit_bar FROM shadow_memberships WHERE model_id=?',(m['id'],)).fetchone()
                if row and int(row['exit_bar'])>0 and current_ts-int(row['exit_bar'])<self.cfg.min_shadow_bars*BAR_MS:continue
                challengers.append((m,int(row['exit_bar']) if row else 0))
            if incumbents and challengers:
                # Desgaste sostenido: ninguna estrategia perdedora debe quedar
                # indefinidamente en SHADOW solo por falta de ventaja estimada.
                # Exigir antigüedad y escasa recuperación; sin fijar ganancias
                # históricas como requisito de admisión. Rotación máx. 1 por ciclo.
                stale=[m for m in incumbents if shadow_is_stale(self.db,self.cfg,m['id'])]
                loser=(min(stale,key=lambda m:(scores[m['id']],m['id'])) if stale
                       else min(incumbents,key=lambda m:scores[m['id']]))
                # Exploración justa: sin examen primero; dentro de esa clase, la IA elige.
                # Alternar exploración de nuevas y reingreso de antiguas.
                # Un flujo infinito de OOS nuevos no condena las retiradas al archivo.
                unseen=[(m,t) for m,t in challengers if t==0]
                returning=[(m,t) for m,t in challengers if t>0]
                group=(returning if (current_ts//BAR_MS)%2 else unseen) or (unseen or returning)
                shortlist=sorted(group,key=lambda mt:(mt[1],mt[0]['created_ms'],mt[0]['id']))[:16]
                def shadow_priority(m):
                    if shadow_n>=12 and shadow_bars>=12:
                        return float(np.concatenate(([1.],vectors[loser['id']],vectors[m['id']]))@shadow_weights)+.08*uncertainties[m['id']]
                    return scores[m['id']]+.08*uncertainties[m['id']]
                candidate=max((m for m,t in shortlist),key=shadow_priority)
                shadow_gain=(shadow_priority(candidate) if shadow_n>=12 and shadow_bars>=12
                             else scores[candidate['id']]-scores[loser['id']])
                forced=bool(stale and loser in stale and scores[candidate['id']] >= scores[loser['id']]-1.5)
                if (shadow_gain>0 or explore_slot or forced) and self.db.enqueue_pair(loser['id'],candidate['id'],'REPLACE_SHADOW',current_ts,
                                        features=json_d(np.concatenate(([1.],vectors[loser['id']],vectors[candidate['id']])).tolist()),
                                        gain=(float(np.concatenate(([1.],vectors[loser['id']],vectors[candidate['id']]))@shadow_weights)
                                              if shadow_n>=12 and shadow_bars>=12 else scores[candidate['id']]-scores[loser['id']]),mode=mode):
                    pending_shadow.add(candidate['id']);shadow_swap=1
                    if forced:self.db.event('INFO','SHADOW_ROTACION_DETERIORO',f'#{loser["id"]} → #{candidate["id"]}: pérdidas persistentes tras ventana mínima')
        # Todas las candidatas de la rotación quedan auditadas; las no elegidas
        # se revisarán de nuevo cuando todas las anteriores hayan tenido turno.
        for m in qualified:
            if m['id'] not in scores:continue
            status=('TOP_PROPUESTO' if m['id'] in pending_enter else
                    'SHADOW_PROPUESTO' if m['id'] in pending_shadow else 'EN_SEGUIMIENTO')
            similarity=self.corr.against(m['id'],[a['id'] for a in active])['max_similarity']
            self.db.candidate_review(m['id'],current_ts,scores[m['id']],similarity,status)
        return dict(action='EVALUADA',mode=mode,version='V5.5.0',samples=n,new_labels=labeled,
                    active=len(active),shadow=len(shadow),ready=len(pool),selected=len(selected),
                    pending=len(pending_enter)+len(pending_exit),shadow_rotations=shadow_swap,
                    counterfactual_samples=swap_n,counterfactual_ready=swap_bars>=12 and swap_n>=12)
