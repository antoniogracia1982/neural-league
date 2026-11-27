"""Nueve evaluaciones OOS congeladas: reciente y ocho bloques históricos.

La microcuenta se reinicia en cada bloque. La equity unida es una suma
HIPOTÉTICA de PnL, no un único backtest cronológico con capital compartido.
Los resultados sirven para filtrar candidatas, NO son una prueba prospectiva.
"""
import math
import numpy as np
from neural import rollout,precompute_market_observations
from simulator import metrics


def prepare_blocks(universe,starts,cfg):
    """Precalcular OHLCV sin observar ninguna vela posterior a cada decisión."""
    blocks=[]
    for idx,start in enumerate(starts):
        begin=start-cfg.window
        end=start+cfg.robust_block_bars
        if begin<0 or end>len(universe)-cfg.history_bars:
            raise ValueError('Bloque aleatorio fuera del universo histórico permitido')
        candles=universe[begin:end]
        cache=precompute_market_observations(candles,cfg.window)
        blocks.append((start,candles,cache))
    return blocks



def _full_horizon_returns(changes,expected,label):
    """Tras STOP de riesgo, la cuenta queda liquidada y sin nuevas operaciones.

    `rollout` interrumpe la simulación cuando Account.stopped. La prueba debe
    seguir ocupando el horizonte cronológico completo: la parte posterior al
    STOP tiene retorno CERO, no datos inventados ni operaciones adicionales.
    Es un error si se reciben más pasos de los previstos o ninguno.
    """
    actual=np.asarray(changes,dtype=np.float64)
    if actual.ndim!=1 or not 1<=len(actual)<=expected or not np.isfinite(actual).all():
        raise ValueError(f'{label}: retornos inválidos: {len(actual)} / {expected}')
    if len(actual)==expected:
        return actual,len(actual)
    return np.pad(actual,(0,expected-len(actual)),mode='constant'),len(actual)


def evaluate_frozen(policy,prepared,cfg,immediate_metrics,immediate_returns,
                    immediate_start_ts,immediate_end_ts):
    """Una sola política con pesos congelados en 8 bloques y el OOS reciente.

    `immediate_returns` incluye 2000 cambios económicos (una cuenta nueva);
    no se suman curvas de equity de cuentas reiniciadas, sino sus DELTAS.
    """
    segments=[];increments=[]
    for start,candles,cache in prepared:
        m,_,changes,_=rollout(policy,candles,cfg,train=False,
                              start_idx=cfg.window-1,market_cache=cache,collect_transitions=False)
        filled,actual=_full_horizon_returns(changes,cfg.robust_block_bars,'HISTORICO_ALEATORIO')
        segments.append(dict(index=0,start_index=int(start),start_ts=int(candles[cfg.window]['ts']),
                             end_ts=int(candles[-1]['ts']),bars=len(filled),actual_bars=actual,
                             pnl=float(m['pnl']),trades=int(m['trades']),
                             drawdown=float(m['drawdown']),kind='HISTORICO_ALEATORIO'))
        increments.append(filled)
    recent_filled,recent_actual=_full_horizon_returns(immediate_returns,cfg.oos_bars,'OOS_RECIENTE')
    segments.append(dict(index=0,start_index=None,start_ts=int(immediate_start_ts),
                         end_ts=int(immediate_end_ts),bars=len(recent_filled),actual_bars=recent_actual,
                         pnl=float(immediate_metrics['pnl']),
                         trades=int(immediate_metrics['trades']),
                         drawdown=float(immediate_metrics['drawdown']),kind='OOS_RECIENTE'))
    increments.append(recent_filled)
    for i,s in enumerate(segments,1):s['index']=i
    returns=np.concatenate(increments)
    if not np.isfinite(returns).all():raise ValueError('Rentabilidades históricas no finitas')
    curve=cfg.strategy_capital+np.cumsum(returns)
    # Usar suma exacta de métricas por bloque para evitar errores de precisión.
    net=sum(s['pnl'] for s in segments)
    traded=sum(s['trades'] for s in segments)
    final=metrics(cfg.strategy_capital,curve.tolist(),traded)
    final['pnl']=float(net)
    final['final_equity']=float(cfg.strategy_capital+net)
    final['score']=float(net-final['drawdown']*20+min(traded,30)*.003)
    approved=bool(final['pnl']>0 and traded>=cfg.min_valid_trades and
                  final['drawdown']<cfg.max_dd)
    return final,approved,segments,curve
