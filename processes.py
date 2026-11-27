"""Procesos independientes: investigación PPO, cotizaciones/PAPER, IA gestora.
NINGUNA función envía órdenes al exchange. """
import json
import os
import time
import traceback
import numpy as np
from config import Config,DATA,LOGS
from market import BinanceMarket,DemoMarket,MarketError,BAR_MS
from neural import Policy,train_policy,validation,market_observation,precompute_market_observations
from simulator import ACTIONS
from runtime import control,command,save_telemetry
from storage_v5 import StorageV5,utc_ms
from manager import PortfolioManager
import counterfactual as cf
from universe import ensure_universe,random_blocks
from robustness import prepare_blocks,evaluate_frozen
import evaluator
import diversity
from optimization import POLICIES, PROFILE
from indicators import IndicatorPolicy
from symbolic import SymbolicPolicy


def log(db,role,level,stage,message):
    message=str(message)
    db.event(level,stage,message)
    with (LOGS/f'{role}_{db.cfg.mode}.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(ts=utc_ms(),role=role,level=level,stage=stage,message=message),ensure_ascii=False)+'\n')
    print(f'{role:<9} {level:<7} {stage:<16} {message}',flush=True)


def state(db,role,stage,detail,**kwargs):
    obj=dict(pid=os.getpid(),mode=db.cfg.mode,role=role,stage=stage,detail=detail,
             heartbeat_ms=utc_ms(),**kwargs)
    save_telemetry(DATA/f'{role}_{db.cfg.mode}.json',obj)


def is_stopping():return bool(control().get('stop'))


def model_action(db,m,obs,mask):
    """Inferencia greedy con una sola forward y pesos LRU inmutables."""
    policy=POLICIES.from_row(db,m)
    probs,_=policy.forward(obs,np.asarray(mask,dtype=bool))
    return int(np.argmax(probs[0])),probs[0]


def execute_model(db,m,candles,q,ts,venue,market_cache=None):
    if venue=='top':
        if db.db.execute('SELECT id FROM decisions WHERE model_id=? AND candle_ts=?',
                         (m['id'],ts)).fetchone():return False
        acc=db.account(m);db.attach_account(m['id'],acc)
    else:
        if db.db.execute('SELECT id FROM shadow_decisions WHERE model_id=? AND candle_ts=?',
                         (m['id'],ts)).fetchone():return False
        acc=db.shadow_account(m)
        if acc is None or acc.stopped:return False
        db.attach_shadow(m['id'],acc)
    bid,ask=q['bid'],q['ask']
    arch=json.loads(m['architecture']);win=int(arch['window'])
    obs=np.concatenate([(market_cache[win] if market_cache is not None and win in market_cache else market_observation(candles,len(candles)-1,win)),acc.state(bid,ask)])
    acc.last_bid,acc.last_ask=bid,ask
    mask=acc.mask()
    a,probs=model_action(db,m,obs,mask)
    previous=acc.closed
    acc.action(a,bid,ask,ts)
    if venue=='top':
        eq=db.persist_account(m,acc,bid,ask,ts,1)
        db.decision(m['id'],ts,a,ACTIONS[a],bid,ask,eq,probs,mask,obs)
    else:
        eq=db.persist_shadow(m['id'],acc,bid,ask,ts,1)
        db.db.execute('''INSERT OR IGNORE INTO shadow_decisions
           (model_id,candle_ts,action,action_name,bid,ask,equity)
           VALUES(?,?,?,?,?,?,?)''',(m['id'],ts,a,ACTIONS[a],bid,ask,eq))
    cf.snapshot(db,m['id'],venue,ts,acc,bid,ask)
    if a!=0 or acc.closed>previous:
        log(db,'paper','INFO','OPERACION',f'{venue.upper()} #{m["id"]}: {ACTIONS[a]}, cierres +{acc.closed-previous}, equity {eq:.4f}')
    if acc.stopped:
        log(db,'paper','WARN','DRAWDOWN',f'{venue.upper()} #{m["id"]}: suspendida por DD del 20%')
    return True


def update_marks(db,q):
    bid,ask=q['bid'],q['ask']
    for m in list(db.active()):
        if db.open_count(m['id'])<=0:continue
        acc=db.account(m);db.attach_account(m['id'],acc)
        acc.mark(bid,ask,q['ts'])
        db.persist_account(m,acc,bid,ask,q['ts'],0)
    for m in list(db.shadow_models()):
        row=db.db.execute('SELECT COUNT(*) n FROM shadow_positions WHERE model_id=?',(m['id'],)).fetchone()
        if row['n']==0:continue
        acc=db.shadow_account(m);db.attach_shadow(m['id'],acc)
        acc.mark(bid,ask,q['ts'])
        db.persist_shadow(m['id'],acc,bid,ask,q['ts'],0)
    eq=db.record_global(q['ts'],bid,ask)
    if eq<=db.cfg.global_floor or db.get_meta('kill_switch','0')=='1':
        # Revisión de seguridad irreversible sin autorización explícita.
        db.finalize_all(bid,ask,q['ts'])
        db.record_global(q['ts'],bid,ask)
        log(db,'paper','ERROR','KILL_SWITCH',f'Equity global {eq:.2f} USDC <= {db.cfg.global_floor}')
        command(stop=True)
    return eq


def transient_market_error(db,exc):
    """Un fallo puntual de red no es prueba de velas perdidas.

    Solo cf.advance y el control de huecos del loop pueden censurar por
    discontinuidad real. Esta función NO altera posiciones, estados ni etiquetas.
    """
    log(db,'paper','WARN','CONEXION',f'{exc} · reintento, contrafactuales preservados')
    state(db,'paper','ERROR CONEXION',str(exc))


def resume_counterfactuals(db,previous_bar,latest_bar):
    """Continuar si no hubo salto de velas cerradas durante el reinicio."""
    if previous_bar and previous_bar!=latest_bar:
        cf.censor_pending(db,'REINICIO_SIN_COTIZACIONES_CONTINUAS')


def paper_loop(cfg):
    db=StorageV5(cfg)
    cfg=db.cfg
    feed=BinanceMarket(cfg) if cfg.mode=='binance' else DemoMarket(cfg)
    try:
        if db.get_meta('kill_switch','0')=='1':
            raise RuntimeError('KILL SWITCH PERSISTENTE: no arrancar hasta revisión y reinicio explícito')
        state(db,'paper','DATOS',f'Descargando {cfg.history_bars} velas cerradas')
        if cfg.mode=='binance':
            sym=feed.check_symbol()
            log(db,'paper','SUCCESS','BINANCE',f'{sym["symbol"]}: {sym["status"]}, solo lectura')
        bars=feed.latest_candles()
        db.publish_market(bars,'BINANCE_PUBLIC' if cfg.mode=='binance' else 'SINTETICO_DEMO')
        log(db,'paper','SUCCESS','DATOS',f'{len(bars)} velas 5m disponibles · train {cfg.train_bars} / OOS {len(bars)-cfg.train_bars}')
        prev=int(db.get_meta('last_processed_candle','0'))
        # Un reinicio dentro de la misma vela cerrada NO invalida las ramas.
        # Cuando el motor estuvo apagado durante una o mas velas cerradas, no
        # disponemos de sus fills observados: esas ramas siguen siendo censuradas.
        resume_counterfactuals(db,prev,bars[-1]['ts'])
        if prev!=bars[-1]['ts']:
            db.set_meta('last_processed_candle',bars[-1]['ts'])
            log(db,'paper','INFO','REINICIO','No se inventan operaciones durante velas transcurridas con el motor apagado')
        # Órdenes de la V5.1 (salida/entrada por separado) no se reanudan:
        # la nueva gestora volverá a evaluarlas antes de operar.
        db.db.execute("UPDATE manager_requests SET state='skipped',error='REINICIO_REEVALUAR',applied_ms=? WHERE state IN ('pending','processing')",(utc_ms(),))
        db.set_meta('paper_ready_v52','1')
        quote_count=0
        last_quote=None
        while not is_stopping():
            try:
                q=feed.quote();last_quote=q
                if q['ts']-quote_count>14000:
                    db.record_quote(q);quote_count=q['ts']
                eq=update_marks(db,q)
                if db.get_meta('kill_switch','0')=='1':
                    cf.censor_pending(db,'CORTE_GLOBAL');break
                db.apply_manager(q['bid'],q['ask'],q['ts'])
                # En ausencia de vela nueva solo evaluar el riesgo en las ramas.
                cf.advance(db,q)
                if cfg.mode=='demo':
                    newer=feed.latest_candles()
                else:
                    # 3 velas por consulta para detectar cambio; 4k solo ante vela nueva.
                    raw=feed.get('/fapi/v1/klines',{'symbol':cfg.symbol,'interval':cfg.interval,'limit':3})
                    closed=[r for r in raw if int(r[6])<utc_ms()-2000]
                    if not closed or int(closed[-1][0])==bars[-1]['ts']:
                        newer=bars
                    else:newer=feed.latest_candles()
                if newer[-1]['ts']!=bars[-1]['ts']:
                    gap=newer[-1]['ts']-bars[-1]['ts']
                    bars=newer;db.publish_market(bars,'BINANCE_PUBLIC' if cfg.mode=='binance' else 'SINTETICO_DEMO')
                    processed=int(db.get_meta('last_processed_candle','0'))
                    if gap!=BAR_MS:
                        log(db,'paper','WARN','HUECO',f'{gap//BAR_MS} velas desde la anterior: no se inventan fills')
                        cf.censor_pending(db,'HUECO_DE_MERCADO')
                        db.set_meta('last_processed_candle',bars[-1]['ts'])
                    elif bars[-1]['ts']>processed:
                        ts=bars[-1]['ts']
                        log(db,'paper','INFO','VELA',f'5m {ts}: TOP={len(db.active())} SHADOW={len(db.shadow_models())}')
                        # Ventana OHLCV compartida entre todas las políticas del bar.
                        market_cache={}
                        for m in list(db.active())+list(db.shadow_models()):
                            try:
                                w=int(json.loads(m['architecture'])['window'])
                                if w not in market_cache:
                                    market_cache[w]=market_observation(bars,len(bars)-1,w)
                            except Exception:pass
                        for m in list(db.active()):
                            try:execute_model(db,m,bars,q,ts,'top',market_cache)
                            except Exception:log(db,'paper','ERROR','MODELO',traceback.format_exc())
                        for m in list(db.shadow_models()):
                            try:execute_model(db,m,bars,q,ts,'shadow',market_cache)
                            except Exception:log(db,'paper','ERROR','SHADOW',traceback.format_exc())
                        completed=cf.advance(db,q,ts,bars,market_cache)
                        if completed:log(db,'paper','INFO','CONTRAFACTUAL',f'{completed} evaluaciones resueltas')
                        updated_pairs=db.update_paper_correlations(ts)
                        if updated_pairs:
                            log(db,'paper','INFO','CORRELACION',f'Actualizadas {updated_pairs} parejas con la nueva vela')
                        db.set_meta('last_complete_paper_bar',ts)
                        db.set_meta('last_processed_candle',ts)
                        db.record_global(q['ts'],q['bid'],q['ask'])
                state(db,'paper','EN VIVO','Mercado y riesgos monitorizados',
                      last_bar_ts=bars[-1]['ts'],equity=eq,top=len(db.active()),shadow=len(db.shadow_models()))
            except MarketError as exc:
                # Un timeout de una solicitud NO implica un hueco de velas.
                # Mantener las ramas y reintentar: cf.advance solo progresa con
                # cotizaciones observadas. Si falta una vela cerrada, la rama
                # se censura mas adelante por HUECO_DE_MERCADO o por la
                # comprobacion estricta de continuidad en cf.advance.
                transient_market_error(db,exc)
            except Exception:
                log(db,'paper','ERROR','PAPER',traceback.format_exc())
                state(db,'paper','ERROR','Error de mercado; consulta logs')
                raise
            end=time.monotonic()+(cfg.poll_seconds if cfg.mode=='binance' else .5)
            while time.monotonic()<end and not is_stopping():time.sleep(.15)
        state(db,'paper','DETENIDO','Proceso de mercado detenido')
    finally:
        db.set_meta('paper_ready_v52','0')
        db.close()


def _spawn_candidate(cfg,db,parents,probes,cseed):
    prng=np.random.default_rng(cseed)
    if cfg.mode=='laboratory' and cfg.lab_variant!='legacy':
        fraction=float(prng.random())
        family=('neural' if fraction<cfg.lab_neural_fraction else
                'symbolic' if fraction<cfg.lab_neural_fraction+cfg.lab_symbolic_fraction else
                'indicator')
        if family in ('indicator','symbolic'):
            matching=[r for r in parents if json.loads(r['architecture']).get('policy_type')==family]
            policy=(SymbolicPolicy(cfg.input_dim,cfg.hidden,prng) if family=='symbolic'
                    else IndicatorPolicy(cfg.input_dim,cfg.hidden,prng))
            parent_id=None;origin=('SIMBOLICO_NUEVO' if family=='symbolic' else 'INDICADOR_NUEVO')
            noise=0.;sim=0.
            if matching and prng.random()<.60:
                old=matching[int(prng.integers(len(matching)))]
                policy=Policy.unpack(old['weights'],cfg.input_dim,cfg.hidden)
                noise=float(prng.uniform(.02,.15));policy.mutate(prng,noise=noise)
                parent_id=int(old['id'])
                origin=('SIMBOLICO_MUTACION' if family=='symbolic' else 'INDICADOR_MUTACION')
                sim=diversity.similarity(diversity.fingerprint(policy,probes),old['signature'])
            return policy,parent_id,origin,noise,sim,prng
        # No seleccionar indicadores como progenitores de PPO ni al contrario.
        parents=[r for r in parents if json.loads(r['architecture']).get('policy_type','neural')=='neural']
    if cfg.mode=='laboratory' and cfg.lab_variant=='legacy':
        policy=Policy(cfg.input_dim,cfg.hidden,prng)
        parent_id=None;origin='NUEVA';mutation_noise=0.;ancestor_similarity=0.
        if parents and prng.random()<.35:
            old_parent=parents[int(prng.integers(0,len(parents)))]
            try:
                policy=Policy.unpack(db.weights_for(old_parent),cfg.input_dim,cfg.hidden)
                policy.mutate(prng,noise=.015)
                parent_id=int(old_parent['id']);origin='MUTACION_V55';mutation_noise=.015
            except (ValueError,KeyError):
                policy=Policy(cfg.input_dim,cfg.hidden,prng)
    else:
        policy,parent_id,origin,mutation_noise,ancestor_similarity=diversity.spawn(
            cfg,prng,parents,probes)
    return policy,parent_id,origin,mutation_noise,ancestor_similarity,prng


def research_round(db,candles,universe=None):
    cfg=db.cfg
    rid=None
    seed=int(cfg.seed+(int(candles[-1]['ts'])//BAR_MS*17 if cfg.mode=='laboratory' else utc_ms()%2_000_000_000))
    rng=np.random.default_rng(seed)
    rid,reused=db.round_start(seed,candles)
    # Todos los candidatos de esta ronda comparten las MISMAS ocho pruebas.
    # El universo de 200k se descarga solo la primera vez y queda archivado.
    if universe is None:
        universe=ensure_universe(db,candles)
    if (universe[-1]['ts']!=candles[-1]['ts'] or
        (cfg.mode!='laboratory' and len(universe)!=200_000)):
        raise ValueError('Universo histórico desactualizado')
    block_starts=random_blocks(len(universe),seed,cfg.window,
        block=cfg.robust_block_bars,n=cfg.robust_blocks,recent=cfg.history_bars)
    historical_blocks=prepare_blocks(universe,block_starts,cfg)
    # Todos los progenitores se proyectan sobre los MISMOS escenarios causales.
    if cfg.mode=='laboratory' and cfg.lab_variant=='legacy':
        parents=list(db.parents(8))
        probes=diversity.common_probes(candles,cfg)
    else:
        parents,probes=diversity.parent_pool(db,candles,cfg)
    # Solo etiquetas futuras ya vencidas pueden entrenar el evaluador.
    eval_model=evaluator.fit(db,asof_ts=int(candles[-1]['ts'])) if cfg.mode=='laboratory' else None
    # Preparar datos de mercado exactamente UNA vez por ronda, antes de crear
    # cualquiera de las ocho políticas. Nunca cachear los estados de cartera.
    market_cache=precompute_market_observations(candles,cfg.window)
    train_cache=market_cache[:cfg.train_bars]
    created=approved=0
    log(db,'research','INFO','RONDA',f'#{rid} · {len(universe):,} velas visibles; {cfg.train_bars} TRAIN + {cfg.oos_bars} OOS + {cfg.robust_blocks} × {cfg.robust_block_bars} históricas; ventana repetida={bool(reused)}')
    # Opt-in: 1 trabajador por defecto, 2 recomendados en CPU multicore.
    # Los ocho modelos y todas las etiquetas se conservan; la persistencia
    # permanece secuencial y determinista.
    requested_workers=max(1,min(4,int(os.environ.get('BTC_PPO_WORKERS','1'))))
    workers=min(requested_workers,cfg.candidates_per_round)
    pool=None;scheduled=None
    try:
        if workers>1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            from research_parallel import initialize,compute
            scheduled=[]
            # Spawn y decisiones aleatorias en el proceso principal, en el
            # mismo orden exacto de semillas que la implementación original.
            for i in range(cfg.candidates_per_round):
                cseed=int(rng.integers(1,2**31-1))
                policy,parent_id,origin,mutation_noise,ancestor_similarity,prng=_spawn_candidate(
                    cfg,db,parents,probes,cseed)
                scheduled.append((cseed,policy,parent_id,origin,mutation_noise,ancestor_similarity,prng))
            pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
                initializer=initialize,initargs=(cfg,candles,historical_blocks,train_cache,market_cache))
            futures=[pool.submit(compute,record[0],record[1]) for record in scheduled]
        for i in range(cfg.candidates_per_round):
            if is_stopping():break
            if scheduled is not None:
                cseed,policy,parent_id,origin,mutation_noise,ancestor_similarity,prng=scheduled[i]
            else:
                cseed=int(rng.integers(1,2**31-1))
                policy,parent_id,origin,mutation_noise,ancestor_similarity,prng=_spawn_candidate(
                    cfg,db,parents,probes,cseed)
            state(db,'research','ENTRENAMIENTO',f'Red {i+1}/{cfg.candidates_per_round}',
                  round=rid,candidate=i+1,total=cfg.candidates_per_round,
                  percent=int(100*i/cfg.candidates_per_round))
            if scheduled is not None:
                (policy,trained,recent_val,passes_recent,curve,val,legacy_ok,
                 segments,combined_curve,train_trades,oos_trades)=futures[i].result()
                accepted=legacy_ok if cfg.mode!='laboratory' else False
            else:
                train_trades=[];oos_trades=[]
                def progress(ep,total,met):
                    state(db,'research',('SIMBOLICO' if isinstance(policy,SymbolicPolicy) else 'INDICADOR' if isinstance(policy,IndicatorPolicy) else 'PPO'),f'Candidata {i+1}/{cfg.candidates_per_round} · episodio {ep}/{total} · neto {met["pnl"]:+.4f}',
                          round=rid,candidate=i+1,total=cfg.candidates_per_round)
                trained=train_policy(policy,candles[:cfg.train_bars],cfg,cseed,progress,train_trades,market_cache=train_cache)
                recent_val,passes_recent,curve=validation(
                    policy,candles,cfg,oos_trades,market_cache=market_cache)
                val=recent_val;accepted=False;legacy_ok=False;segments=None;combined_curve=None
                if passes_recent or cfg.mode=='laboratory':
                    val,legacy_ok,segments,combined_curve=evaluate_frozen(
                        policy,historical_blocks,cfg,recent_val,curve,
                        candles[cfg.train_bars]['ts'],candles[-1]['ts'])
                    accepted=legacy_ok if cfg.mode!='laboratory' else False
            mid=db.add_model(rid,cseed,parent_id,policy,trained,val,accepted,curve,
                             candles[-1]['ts'],train_history=train_trades,oos_history=oos_trades,oos_recent_val=recent_val)
            db.db.execute('''INSERT INTO lineage_v56(model_id,parent_id,origin,mutation_noise,
                      ancestor_similarity,created_bar) VALUES(?,?,?,?,?,?)''',
                      (mid,parent_id,origin,float(mutation_noise),float(ancestor_similarity),candles[-1]['ts']))
            if segments is not None:
                # Guardar la evidencia ANTES de anunciar una decisión aprendida.
                db.save_robustness(mid,universe,seed,recent_val,val,accepted,segments,combined_curve)
            if cfg.mode=='laboratory':
                vec=evaluator.features(trained,recent_val,val,segments,combined_curve,
                                        cfg.strategy_capital,ancestor_similarity)
                accepted,forecast,reason=evaluator.register(db,mid,candles[-1]['ts'],
                         vec,eval_model,origin,ancestor_similarity,prng,legacy_approved=(passes_recent and legacy_ok),
                         selected_override=(passes_recent and legacy_ok) if cfg.lab_variant=='legacy' else None)
                log(db,'research','INFO','EVALUADORA',f'#{mid}: {reason} · pronóstico {forecast["net"]} · exploración={reason.startswith("EXPLORACION")}')
            if segments is not None and cfg.mode=='laboratory':
                db.db.execute('UPDATE robustness_summary SET approved=? WHERE model_id=?',
                              (int(accepted),mid))
            created+=1;approved+=int(accepted)
            log(db,'research','SUCCESS' if accepted else 'INFO','MODELO',
                f'#{mid}: {"APTA" if accepted else "RECHAZADA"} · TRAIN {trained["pnl"]:+.4f} · OOS reciente {recent_val["pnl"]:+.4f} · 9 pruebas {val["pnl"]:+.4f} · {val["trades"]} cierres')
        db.round_finish(rid,created,approved,0)
        db.sync_candidate_pool()
        try:
            archive=db.compact_archive(max_groups=cfg.archive_batch,
                                       max_artifacts=cfg.archive_batch,max_datasets=8)
            log(db,'research','INFO','ARCHIVO',f'Comprimidos {archive["trades"]} trades históricos, {archive["models"]} pesos y {archive["datasets"]} datasets')
        except (TimeoutError,__import__('sqlite3').OperationalError) as exc:
            # El archivado es mantenimiento diferible. Jamás invalidar una ronda
            # de investigación ya confirmada por una contención temporal de SQLite.
            if isinstance(exc,TimeoutError) or 'locked' in str(exc).lower() or 'busy' in str(exc).lower():
                log(db,'research','WARN','ARCHIVO_APLAZADO',f'{exc}; se reintentará en la próxima ronda')
            else:raise
        log(db,'research','SUCCESS','RONDA',f'#{rid}: {created} nuevas estrategias, {approved} aprobadas; archivo permanente')
        state(db,'research','ESPERANDO','Nueva ronda según reloj',round=rid,percent=100)
    except Exception as exc:
        db.round_finish(rid,created,approved,0,error=str(exc))
        log(db,'research','ERROR','RONDA',traceback.format_exc())
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=True)


def research_loop(cfg):
    db=StorageV5(cfg)
    cfg=db.cfg
    try:
        archive=db.compact_archive(max_groups=cfg.archive_batch,max_artifacts=cfg.archive_batch,max_datasets=8)
        log(db,'research','INFO','MIGRACION',f'Archivo histórico inicial: {archive}')
        next_round=time.monotonic()
        while not is_stopping():
            if control().get('train_now'):
                command(train_now=False)
                next_round=time.monotonic()
            if time.monotonic()>=next_round:
                bars=db.read_market()
                if not bars or len(bars)!=cfg.history_bars:
                    state(db,'research','ESPERANDO DATOS',f'Esperando {cfg.history_bars} velas reales')
                    time.sleep(1)
                    continue
                next_round=time.monotonic()+cfg.round_seconds
                try:
                    def universe_progress(done,total):
                        state(db,'research','DESCARGA HISTORICA',
                              f'Universo Binance: {done:,} / {total:,} velas')
                    universe=ensure_universe(db,bars,on_progress=universe_progress)
                    research_round(db,bars,universe=universe)
                except Exception as exc:
                    log(db,'research','ERROR','UNIVERSO_O_RONDA',traceback.format_exc())
                    state(db,'research','ERROR HISTORICO',str(exc))
                    # Una conexión temporalmente fallida no detiene PAPER.
                    # No reintentar 134 páginas en bucle sin pausa.
                    time.sleep(20)
                # Nunca solapar dos entrenamientos: si tarda 2 min, ronda siguiente inmediata.
                next_round=max(next_round,time.monotonic())
            else:
                state(db,'research','ESPERANDO','Investigación próxima',
                      next_round_ms=utc_ms()+int(max(0,next_round-time.monotonic())*1000))
                time.sleep(.5)
        state(db,'research','DETENIDO','Investigación detenida')
    finally:db.close()


def manager_loop(cfg):
    """La IA solo plantea RELEVOS con vela NUEVA ya procesada por PAPER.

    Puede llenar huecos desde OOS en el intervalo, sin ejecutar relevos.
    Ninguna evaluación realiza operaciones reales: produce órdenes de PAPER.
    """
    db=StorageV5(cfg)
    cfg=db.cfg
    selector=PortfolioManager(db)
    try:
        last_bar=int(db.get_meta('last_processed_candle','0'))
        first=True
        last_top_count=-1
        last_candidate_id=-1
        while not is_stopping():
            try:
                if db.get_meta('paper_ready_v52','0')!='1':
                    state(db,'manager','ESPERANDO_PAPER','Esperando mercado y migración')
                    time.sleep(.5);continue
                processed=int(db.get_meta('last_processed_candle','0'))
                available=int(db.db.execute("SELECT COALESCE(MAX(id),0) x FROM models WHERE status IN ('qualified','retired')").fetchone()['x'])
                top_count=len(db.active())
                fresh=processed>last_bar and processed==int(db.get_meta('last_complete_paper_bar','0'))
                vacancy=top_count<cfg.max_active
                check=bool(first or processed>last_bar or (vacancy and (available!=last_candidate_id or top_count!=last_top_count)))
                if check:
                    result=selector.evaluate(allow_replacements=fresh)
                    if result.get('action')=='ESPERANDO_PAPER':
                        time.sleep(.25);continue
                    first=False
                    state(db,'manager','IA GESTORA',result.get('action','OBSERVANDO'),
                          selection_mode=result.get('mode','SIN_APRENDER'),
                          last_bar_ts=processed,allow_replacements=fresh,
                          **{k:v for k,v in result.items() if k!='mode'})
                    log(db,'manager','INFO','GESTORA',
                        f'Vela nueva={fresh} · selección={result.get("action")} · etiquetas={result.get("samples",0)} · TOP={result.get("active",0)}')
                    last_bar=max(last_bar,processed)
                    last_candidate_id=available;last_top_count=top_count
                else:
                    state(db,'manager','ESPERANDO_VELA','Sustituciones solo al cerrar nueva vela de 5 minutos',
                          last_bar_ts=processed)
            except Exception:
                log(db,'manager','ERROR','GESTORA',traceback.format_exc());raise
            end=time.monotonic()+min(5,cfg.manager_seconds)
            while time.monotonic()<end and not is_stopping():time.sleep(.3)
        state(db,'manager','DETENIDO','IA gestora detenida')
    finally:db.close()
