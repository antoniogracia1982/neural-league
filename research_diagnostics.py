"""Diagnósticos del laboratorio. Descriptivos, NO prueba de significación.
Los grupos por origen de selección no son aleatorios emparejados; estos
indicadores no sustituyen un experimento A/B prospectivo ni el holdout.
"""
import json
from collections import defaultdict
import numpy as np


def _stat(rows):
    if not rows:return dict(n=0,mean_net=None,success_rate=None,positive_rate=None,mean_dd=None)
    n=len(rows)
    net=np.asarray([r['actual_net'] for r in rows],float)
    return dict(n=n,mean_net=float(net.mean()),success_rate=float(np.mean([r['actual_success'] for r in rows])),
                positive_rate=float(np.mean(net>0)),mean_dd=float(np.mean([r['actual_dd'] for r in rows])))


def report(db):
    rows=[dict(r) for r in db.db.execute('''SELECT e.model_id,e.decision_ts,e.due_ts,
      e.selected,e.selection_reason,e.forecast_json,e.actual_net,e.actual_dd,
      e.actual_success,e.actual_trades,m.architecture
      FROM evaluator_predictions e JOIN models m ON m.id=e.model_id
      WHERE e.resolution='RESUELTA' ORDER BY e.decision_ts,e.model_id''')]
    learned=[r for r in rows if r['selection_reason']=='EVALUADORA_APRENDIDA_V56']
    explore=[r for r in rows if r['selection_reason']=='EXPLORACION_ALEATORIZADA_V56']
    cold=[r for r in rows if r['selection_reason']=='EXPLORACION_FRIA_V56']
    # Resultados entre las candidatas realmente priorizadas; los grupos no son
    # aleatorizaciones balanceadas, por lo que se declaran descriptivos.
    policies={
        'aprendida':_stat([r for r in learned if r['selected']]),
        'exploracion_aleatoria':_stat([r for r in explore if r['selected']]),
        'exploracion_inicial':_stat([r for r in cold if r['selected']]),
        'no_seleccionadas_aprendida':_stat([r for r in learned if not r['selected']]),
    }
    # Cohortes cronológicas (por tiempo de decisión, no por ID): nunca se
    # mezcla la rentabilidad de candidatas aún pendientes de maduración.
    times=sorted({r['decision_ts'] for r in learned})
    cohorts=[]
    for part in np.array_split(np.asarray(times,dtype=np.int64),min(12,len(times))) if times else []:
        if not len(part):continue
        lo,hi=int(part[0]),int(part[-1]);data=[r for r in learned if lo<=r['decision_ts']<=hi and r['selected']]
        cohorts.append(dict(from_ts=lo,to_ts=hi,**_stat(data)))
    ranked=[]
    for r in learned:
        f=json.loads(r['forecast_json'])
        if f.get('net') is not None and np.isfinite(f['net']):ranked.append((float(f['net']),r))
    ranked.sort(key=lambda v:v[0])
    quantiles=[]
    if len(ranked)>=25:
        for i,part in enumerate(np.array_split(np.arange(len(ranked)),5)):
            group=[ranked[j] for j in part]
            quantiles.append(dict(quantile=i+1,predicted_net=float(np.mean([p for p,r in group])),**_stat([r for p,r in group])))
    families=defaultdict(list)
    for r in rows:
        try:family=json.loads(r['architecture']).get('policy_type','neural')
        except (TypeError,ValueError):family='desconocido'
        families[family].append(r)
    return dict(observations=len(rows),independent_due_dates=len({r['due_ts'] for r in rows}),
                caveat='Descriptivo: selecciones con dependencia temporal; contrastar contra A/B en holdout.',
                selection=policies,chronological=cohorts,predictive_ranking=quantiles,
                generator=dict(total=_stat(rows),by_family={k:_stat(v) for k,v in families.items()},
                               future_positive=int(sum(r['actual_net']>0 for r in rows)),
                               future_acceptable=int(sum(r['actual_success'] for r in rows))))
