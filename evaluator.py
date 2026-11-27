"""V5.6: evaluadora prospectiva. Las etiquetas provienen SOLO del futuro ya revelado.

No aprende las etiquetas APTA de V5.5. Predice beneficio, DD, estabilidad y
éxito operacional de una política congelada. Las decisiones son inmutables.
El replay contrafactual de candidatos rechazados es una SIMULACIÓN, NO PAPER real.
"""
import json
import math
import numpy as np
from storage import json_d,utc_ms
from collections import Counter
from weakref import WeakKeyDictionary
import os
from market import BAR_MS
import nonlinear_evaluator

FEATURE_NAMES=(
 'train_net','train_dd','train_trades','oos_net','oos_dd','oos_trades',
 'robust_net','robust_dd','robust_trades','fraction_positive','pnl_dispersion',
 'max_positive_concentration','mean_segment_dd','max_segment_dd',
 'equity_regression_r2','max_underwater_fraction','return_volatility',
 'positive_return_fraction','ancestor_novelty','historical_gain_gap')
TARGETS=('future_net_usdc','future_drawdown','future_stability','future_success')


def setup(db):
    db.db.executescript('''CREATE TABLE IF NOT EXISTS evaluator_predictions(
       model_id INTEGER PRIMARY KEY REFERENCES models(id),
       decision_ts INTEGER NOT NULL,due_ts INTEGER NOT NULL,
       feature_json TEXT NOT NULL,forecast_json TEXT NOT NULL,
       selected INTEGER NOT NULL,selection_reason TEXT NOT NULL,
       origin TEXT,ancestor_similarity REAL,
       resolved_ts INTEGER,actual_net REAL,actual_dd REAL,
       actual_stability REAL,actual_success INTEGER,actual_trades INTEGER,
       resolution TEXT NOT NULL DEFAULT 'PENDIENTE',
       predictor_version TEXT NOT NULL);
       CREATE INDEX IF NOT EXISTS ix_ev_due ON evaluator_predictions(resolution,due_ts);
       CREATE INDEX IF NOT EXISTS ix_ev_resolved_clock ON evaluator_predictions(resolution,resolved_ts,model_id);
       CREATE TABLE IF NOT EXISTS evaluator_models(
       id INTEGER PRIMARY KEY CHECK(id=1),trained_at_ts INTEGER,
       labels INTEGER,epochs INTEGER,metrics_json TEXT);
       CREATE TABLE IF NOT EXISTS lineage_v56(
       model_id INTEGER PRIMARY KEY REFERENCES models(id),parent_id INTEGER,
       origin TEXT NOT NULL,mutation_noise REAL NOT NULL,
       ancestor_similarity REAL,created_bar INTEGER NOT NULL);
       CREATE INDEX IF NOT EXISTS ix_lineage_parent ON lineage_v56(parent_id);
    ''')
    db.ensure_columns('evaluator_predictions',{'legacy_approved':'INTEGER'})


def features(train,recent,combined,segments,curve,capital,ancestor_similarity=0.0):
    a=np.asarray(curve,dtype=float)
    pnl=np.array([s['pnl'] for s in segments],dtype=float)
    dd=np.array([s['drawdown'] for s in segments],dtype=float)
    d=np.diff(np.concatenate(([capital],a)))
    w=np.maximum.accumulate(np.concatenate(([capital],a)))
    underwater=(w[1:]-a)>1e-9
    # Usar intervalos menos finos para que un paso plano no domine la estabilidad.
    stride=max(1,len(d)//100)
    chunks=np.array([np.sum(d[i:i+stride]) for i in range(0,len(d),stride)])
    trend=np.arange(len(a),dtype=float)
    if len(a)>1 and np.std(a)>1e-9:
        r=np.corrcoef(trend,a)[0,1]
        r2=float(r*r) if np.isfinite(r) else 0.
    else:r2=0.
    winners=np.maximum(pnl,0.).sum()
    top=float(np.maximum(pnl,0.).max(initial=0.)/max(winners,1e-6))
    x=[train['pnl']/capital,train['drawdown'],train['trades']/100.,
       recent['pnl']/capital,recent['drawdown'],recent['trades']/100.,
       combined['pnl']/capital,combined['drawdown'],combined['trades']/300.,
       float((pnl>0).mean()),float(np.std(pnl)/capital),top,
       float(dd.mean()),float(dd.max(initial=0.)),r2,float(underwater.mean()),
       float(np.std(d)/capital),float((chunks>0).mean()),
       1-float(ancestor_similarity),
       (train['pnl']-recent['pnl'])/capital]
    return [float(np.clip(v,-10,10)) for v in x]


def future_stability(changes):
    x=np.asarray(changes,dtype=float)
    if not len(x):return 0.
    chunks=np.array_split(x,min(10,len(x)))
    return float(np.mean([np.sum(part)>0 for part in chunks]))


def _training_rows(db,cutoff_ts=None,limit=10000):
    rows=db.db.execute('''SELECT decision_ts,due_ts,feature_json,actual_net,actual_dd,
            actual_stability,actual_success FROM evaluator_predictions
          WHERE resolution='RESUELTA' AND (? IS NULL OR resolved_ts<=?)
          ORDER BY due_ts DESC,model_id DESC LIMIT ?''',
          (cutoff_ts,cutoff_ts,limit)).fetchall()
    result=[]
    for row in rows:
        try:
            x=np.asarray(json.loads(row['feature_json']),dtype=float)
            y=np.asarray([row['actual_net'],row['actual_dd'],row['actual_stability'],row['actual_success']],dtype=float)
            if x.shape==(len(FEATURE_NAMES),) and np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
                result.append((int(row['due_ts']),x,y))
        except (TypeError,ValueError):continue
    return result


# No recalcular Ridge si no ha madurado ni una etiqueta nueva. El fingerprint
# se calcula con resultados ya RESUELTOS y dentro del cutoff temporal.
_FIT_CACHE=WeakKeyDictionary()

def fit(db,asof_ts=None):
    stamp=db.db.execute('''SELECT COUNT(*) n,MAX(resolved_ts) last_resolved,
             MAX(model_id) max_model FROM evaluator_predictions
             WHERE resolution='RESUELTA' AND (? IS NULL OR resolved_ts<=?)''',
             (asof_ts,asof_ts)).fetchone()
    fingerprint=(int(stamp['n']),int(stamp['last_resolved'] or 0),int(stamp['max_model'] or 0),
                 os.environ.get('BTC_EVAL_OVERLAP_WEIGHTING','0'),int(stamp['n'])//64)
    cached=_FIT_CACHE.get(db)
    if cached is not None and cached[0]==fingerprint:
        return cached[1]
    if cached is not None and cached[1].get('trained') and asof_ts is not None:
        old=cached[0]
        if (fingerprint[0]-old[0] < 64 and fingerprint[-1]==old[-1]):
            return cached[1]
    model=_fit_uncached(db,asof_ts)
    _FIT_CACHE[db]=(fingerprint,model)
    return model

def _fit_uncached(db,asof_ts=None):
    rows=_training_rows(db,asof_ts)
    distinct=len({r[0] for r in rows})
    if len(rows)<40 or distinct<3:
        return dict(trained=False,n=len(rows),epochs=distinct,version='EXPLORACION_V56')
    if getattr(db.cfg,'mode',None)=='laboratory' and os.environ.get('BTC_EVALUATOR_KIND','mlp')=='mlp':
        network=nonlinear_evaluator.train(rows)
        if network is not None:return network
    X=np.asarray([r[1] for r in rows]);Y=np.asarray([r[2] for r in rows])
    mean=X.mean(axis=0);sd=np.maximum(X.std(axis=0),.05)
    X=np.clip((X-mean)/sd,-5,5)
    Z=np.concatenate([np.ones((len(X),1)),X],axis=1)
    # Ponderación inversa por grupos con la misma fecha de vencimiento.
    groups=Counter(r[0] for r in rows)
    weights=np.array([1/math.sqrt(groups[r[0]]) for r in rows])
    if os.environ.get('BTC_EVAL_OVERLAP_WEIGHTING','0').lower() in ('1','true','yes'):
        # Experimental: menor peso a etiquetas con horizontes solapados.
        # Desactivado por defecto para conservar estricta comparabilidad V5.6.2.
        stamps=np.sort(np.array([r[0] for r in rows],dtype=np.int64))
        horizon=int(db.cfg.lab_future_horizon_bars)*db.cfg.bar_ms
        due=np.array([r[0] for r in rows],dtype=np.int64)
        count=np.searchsorted(stamps,due+horizon,side='right')-np.searchsorted(stamps,due-horizon,side='left')
        weights/=np.sqrt(np.maximum(1,count))
    weights/=weights.mean()
    lam=10.
    eye=np.eye(Z.shape[1]);eye[0,0]=0.
    A=Z.T@(Z*weights[:,None])+lam*eye
    coef=np.linalg.solve(A,Z.T@(Y*weights[:,None]))
    residual=Y-Z@coef
    rms=np.maximum(np.sqrt(np.average(residual*residual,weights=weights,axis=0)),
                   [.05,.02,.08,.07])
    return dict(trained=True,n=len(rows),epochs=distinct,version='RIDGE_PROSPECTIVA_V56',
                mean=mean,sd=sd,Ainv=np.linalg.inv(A),coef=coef,rms=rms)


def predict(model,features_vector):
    if not model['trained']:
        return dict(net=None,drawdown=None,stability=None,success_probability=None,
                    uncertainty=None,trained=False,samples=model['n'],epochs=model['epochs'])
    if model.get('version')=='MLP_ENSEMBLE_V564':
        return nonlinear_evaluator.forecast(model,features_vector)
    x=np.asarray(features_vector,dtype=float)
    z=np.concatenate(([1.],np.clip((x-model['mean'])/model['sd'],-5,5)))
    expected=z@model['coef']
    inflation=math.sqrt(max(1.,1.+float(z@model['Ainv']@z)))
    uncertainty=float(model['rms'][0]*inflation)
    return dict(net=float(expected[0]),drawdown=float(np.clip(expected[1],0,1)),
                stability=float(np.clip(expected[2],0,1)),
                success_probability=float(np.clip(expected[3],0,1)),
                uncertainty=uncertainty,trained=True,samples=model['n'],epochs=model['epochs'])


def decide(model,forecast,rng,explore_rate=.20,capital=100.):
    # Antes de etiquetas independientes suficientes: aprender con exploración
    # balanceada, SIN convertir beneficio OOS en una etiqueta de verdad.
    if not model['trained']:
        selected=bool(rng.random()<.65)
        return selected,'EXPLORACION_FRIA_V56'
    if rng.random()<explore_rate:
        selected=bool(rng.random()<.5)
        return selected,'EXPLORACION_ALEATORIZADA_V56'
    # Utilidad de cartera predicha. Los coeficientes representan aversión al
    # riesgo/costo de DD, no umbrales históricos para declarar APTA.
    utility=(forecast['net']/capital-.35*forecast['drawdown']+.05*forecast['stability'])
    lower=utility-.25*forecast['uncertainty']/capital
    return bool(lower>0.),'EVALUADORA_APRENDIDA_V56'


def register(db,model_id,decision_ts,feature_vector,model,origin,ancestor_similarity,rng,legacy_approved=False,selected_override=None):
    forecast=predict(model,feature_vector)
    chosen,reason=decide(model,forecast,rng,db.cfg.lab_explore_rate,db.cfg.strategy_capital)
    if selected_override is not None:
        chosen,reason=bool(selected_override),'BASELINE_OOS_ROBUSTEZ_V55'
    due=decision_ts+db.cfg.lab_future_horizon_bars*BAR_MS
    db.db.execute('''INSERT INTO evaluator_predictions(
         model_id,decision_ts,due_ts,feature_json,forecast_json,selected,
         selection_reason,origin,ancestor_similarity,predictor_version,legacy_approved)
         VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
         (model_id,int(decision_ts),int(due),json_d(feature_vector),json_d(forecast),
          int(chosen),reason,origin,float(ancestor_similarity),model['version'],int(legacy_approved)))
    db.db.execute("UPDATE models SET status=?,reason=? WHERE id=?",
                  ('qualified' if chosen else 'rejected',reason,model_id))
    return chosen,forecast,reason


def resolve_due(db,tape,cursor_ts,max_items=128):
    """Sólo resuelve cuando el reloj virtual YA ha cruzado todo el horizonte."""
    from neural import Policy,rollout,precompute_market_observations
    rows=db.db.execute("""SELECT p.model_id,p.decision_ts,p.due_ts FROM evaluator_predictions p
       WHERE p.resolution='PENDIENTE' AND p.due_ts<=? ORDER BY p.due_ts,p.model_id LIMIT ?""",
       (int(cursor_ts),max_items)).fetchall()
    resolved=0
    for row in rows:
        mid=int(row['model_id']);decision=int(row['decision_ts']);due=int(row['due_ts'])
        if due>cursor_ts:raise RuntimeError('Fuga temporal: etiqueta no madura')
        candles=tape.between(decision-(db.cfg.window-1)*BAR_MS,due,asof_ts=cursor_ts)
        if len(candles)!=db.cfg.lab_future_horizon_bars+db.cfg.window:
            db.db.execute("UPDATE evaluator_predictions SET resolution='CENSURADA_SIN_VELAS',resolved_ts=? WHERE model_id=?",(int(cursor_ts),mid))
            continue
        row_model=db.model(mid)
        if row_model is None:continue
        try:
            import json
            a=json.loads(row_model['architecture'])
            policy=Policy.unpack(db.weights_for(row_model),db.cfg.input_dim,int(a['hidden']))
            met,_,changes,_=rollout(policy,candles,db.cfg,train=False,
                                       start_idx=db.cfg.window-1,
                                       market_cache=precompute_market_observations(candles,db.cfg.window),
                                       collect_transitions=False)
            success=int(met['pnl']>0 and met['drawdown']<db.cfg.max_dd and met['trades']>=1)
            db.db.execute('''UPDATE evaluator_predictions SET resolved_ts=?,actual_net=?,actual_dd=?,
                        actual_stability=?,actual_success=?,actual_trades=?,resolution='RESUELTA'
                        WHERE model_id=? AND resolution='PENDIENTE' ''',
                    (int(cursor_ts),float(met['pnl']),float(met['drawdown']),
                     future_stability(changes),success,int(met['trades']),mid))
            resolved+=1
        except Exception as exc:
            db.event('ERROR','EVALUADORA',f'No se resuelve modelo #{mid}: {str(exc)[:300]}')
            raise
    return resolved


def overview(db):
    row=db.db.execute('''SELECT COUNT(*) n,SUM(CASE WHEN resolution='RESUELTA' THEN 1 ELSE 0 END) resolved,
                  SUM(CASE WHEN resolution='PENDIENTE' THEN 1 ELSE 0 END) pending,
                  SUM(CASE WHEN selected=1 THEN 1 ELSE 0 END) selected FROM evaluator_predictions''').fetchone()
    freeze=db.get_meta('lab_holdout_start_ts')
    model=fit(db,asof_ts=int(freeze)-1 if freeze is not None else None)
    return dict(candidates=row['n'] or 0,resolved=row['resolved'] or 0,pending=row['pending'] or 0,
                selected=row['selected'] or 0,trained=model['trained'],labels=model['n'],epochs=model['epochs'])


def diagnostics(db):
    """Evaluación *prequential*: solo pronósticos registrados antes del resultado.

    La comparación V5.5 vs V5.6 aquí es por CANDIDATO, no reproduce dos
    carteras independientes con distinta gestión de capital.
    """
    rows=db.db.execute("""SELECT selected,legacy_approved,forecast_json,actual_net,
                actual_dd,actual_success,decision_ts,due_ts
            FROM evaluator_predictions WHERE resolution='RESUELTA'""").fetchall()
    data=[]
    for r in rows:
        forecast=json.loads(r['forecast_json'])
        data.append((r,forecast))
    learned=[(r,f) for r,f in data if f.get('trained')]
    def calc(items):
        if not items:return dict(n=0,mean_future_net=None,success_rate=None,mean_dd=None)
        return dict(n=len(items),mean_future_net=float(np.mean([r['actual_net'] for r,f in items])),
                    success_rate=float(np.mean([r['actual_success'] for r,f in items])),
                    mean_dd=float(np.mean([r['actual_dd'] for r,f in items])))
    mae=(float(np.mean([abs(f['net']-r['actual_net']) for r,f in learned])) if learned else None)
    brier=(float(np.mean([(f['success_probability']-r['actual_success'])**2
                    for r,f in learned])) if learned else None)
    return dict(resolved=len(data),prospective_learned=len(learned),
                forecast_mae_net=mae,brier_success=brier,
                v56_selected=calc([(r,f) for r,f in data if r['selected']]),
                v56_not_selected=calc([(r,f) for r,f in data if not r['selected']]),
                v55_legacy_approved=calc([(r,f) for r,f in data if r['legacy_approved']]),
                v55_legacy_rejected=calc([(r,f) for r,f in data if not r['legacy_approved']]),
                recovered_good=int(sum((not r['legacy_approved']) and r['selected'] and r['actual_success'] for r,f in data)))
