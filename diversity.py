"""V5.6: evolución por diversidad de comportamiento en escenarios COMUNES.

Los pesos neuronales no sirven para medir similitud de estrategias. Se comparan
probabilidades de acción y decisiones sobre las mismas ventanas causales.
"""
import json
import numpy as np
from neural import Policy,market_observation
from optimization import POLICIES

ORIGINS=('NUEVA','MUTACION_PROBADA','MUTACION_DIVERSA','MUTACION_AMPLIA')
PROB=(.40,.25,.25,.10)


def common_probes(candles,cfg,n=48):
    if len(candles)<cfg.window+1:raise ValueError('Insuficientes escenarios para diversidad')
    idx=np.linspace(cfg.window-1,len(candles)-1,num=min(n,len(candles)-cfg.window+1),dtype=int)
    x=np.asarray([np.concatenate([market_observation(candles,int(t),cfg.window),
                         np.zeros(5,dtype=float)]) for t in idx],dtype=float)
    return x


def fingerprint(policy,probes):
    p,_=policy.forward(probes)
    return np.asarray(p,dtype=np.float32)


def similarity(first,second):
    a=np.asarray(first);b=np.asarray(second)
    if a.shape!=b.shape or a.ndim!=2:raise ValueError('Huellas comparables requeridas')
    agreement=float(np.mean(np.argmax(a,axis=1)==np.argmax(b,axis=1)))
    total_variation=float(np.mean(np.sum(np.abs(a-b),axis=1)/2))
    return float(np.clip(.50*agreement+.50*(1-total_variation),0,1))


def parent_pool(db,candles,cfg,limit=12,candidates=120):
    """Farthest-first de políticas evaluadas en una misma instantánea.

    Las etiquetas FUTURAS resueltas tienen precedencia sobre `val_score`.
    Ninguna característica del mercado posterior al reloj virtual se usa aquí.
    """
    rows=db.db.execute('''SELECT m.*,p.actual_net,p.actual_dd,p.resolution
        FROM models m LEFT JOIN evaluator_predictions p ON p.model_id=m.id
        WHERE m.status IN ('active','qualified','shadow','retired','rejected')
        AND (m.status!='rejected' OR p.resolution='RESUELTA')
        ORDER BY CASE WHEN p.resolution='RESUELTA' THEN 0 ELSE 1 END,
                 COALESCE(p.actual_net,0) DESC,m.id DESC LIMIT ?''',(candidates,)).fetchall()
    probes=common_probes(candles,cfg)
    choices=[]
    for m in rows:
        try:
            arch=json.loads(m['architecture'])
            if int(arch['window'])!=cfg.window or int(arch['hidden'])!=cfg.hidden:continue
            policy=POLICIES.from_row(db,m,weights_loader=lambda row=m:db.weights_for(row))
            sig=fingerprint(policy,probes)
            score=(float(m['val_score'] or 0)*.01+(.5*float(m['realized'] or 0)))
            if m['resolution']=='RESUELTA':
                score+=float(m['actual_net'] or 0)-float(m['actual_dd'] or 0)*cfg.strategy_capital
            choices.append(dict(id=m['id'],architecture=m['architecture'],
                                family=arch.get('policy_type','neural'),
                                score=score,signature=sig,prospective=m['resolution']=='RESUELTA'))
        except (ValueError,KeyError):continue
    if not choices:return [],probes
    # No seleccionar siempre al que mejor regresó históricamente.
    vals=np.asarray([q['score'] for q in choices],dtype=float)
    ranks=np.argsort(np.argsort(vals))/(max(1,len(vals)-1))
    pool=[];remaining=list(range(len(choices)))
    # En un NUEVO laboratorio con indicadores inventados se preserva al menos
    # un progenitor por familia disponible, antes de maximizar la diversidad.
    # En laboratorios antiguos (fracción simbólica=0) no altera la selección.
    if cfg.mode=='laboratory' and cfg.lab_variant!='legacy' and getattr(cfg,'lab_symbolic_fraction',0)>0:
        proportions={'neural':cfg.lab_neural_fraction,
                     'symbolic':cfg.lab_symbolic_fraction,
                     'indicator':max(0.,1-cfg.lab_neural_fraction-cfg.lab_symbolic_fraction)}
        for family in ('neural','indicator','symbolic'):
            if proportions[family]<=0 or len(pool)>=limit:continue
            candidates=[i for i in remaining if choices[i]['family']==family]
            if candidates:
                idx=max(candidates,key=lambda i:(ranks[i],-choices[i]['id']))
                pool.append(choices[idx]);remaining.remove(idx)
    while remaining and len(pool)<limit:
        if not pool:idx=max(remaining,key=lambda i:(ranks[i],-choices[i]['id']))
        else:
            idx=max(remaining,key=lambda i:(
              .80*min(1-similarity(choices[i]['signature'],a['signature']) for a in pool)
              +.20*ranks[i],-choices[i]['id']))
        pool.append(choices[idx]);remaining.remove(idx)
    # Solo los 12 progenitores seleccionados necesitan sus BLOB de pesos para
    # mutar; los otros ~108 ya no se descomprimen sin necesidad.
    for candidate in pool:
        model=db.model(candidate['id'])
        if model is None:raise ValueError('Progenitor retirado durante selección')
        candidate['weights']=db.weights_for(model)
    return pool,probes


def spawn(cfg,rng,parents,probes):
    """40% nuevas, 25% probadas, 25% novedosas, 10% mutación amplia."""
    origin=str(rng.choice(ORIGINS,p=PROB))
    fresh=Policy(cfg.input_dim,cfg.hidden,rng)
    if not parents or origin=='NUEVA':
        return fresh,None,'NUEVA',0.,0.
    if origin=='MUTACION_PROBADA':
        chosen=max(parents,key=lambda p:p['score'])
        noise=.015
    elif origin=='MUTACION_DIVERSA':
        chosen=parents[int(rng.integers(len(parents)//2,len(parents)))]
        noise=float(rng.uniform(.025,.08))
    else:
        chosen=parents[int(rng.integers(len(parents)))]
        noise=float(rng.uniform(.08,.20))
    policy=Policy.unpack(chosen['weights'],cfg.input_dim,cfg.hidden)
    policy.mutate(rng,noise=noise)
    sim=similarity(fingerprint(policy,probes),chosen['signature'])
    return policy,int(chosen['id']),origin,noise,sim
