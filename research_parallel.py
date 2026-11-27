"""Entrenamiento PPO en procesos limitados; nunca escribe SQLite.

Cada trabajo recibe una política con estado completo float64, se computa por
semilla y se devuelve al hilo principal para registrar en el mismo orden
que el modo secuencial. Windows usa spawn y la inicialización es explícita.
"""
from neural import train_policy,validation
from robustness import evaluate_frozen

_CTX=None

def initialize(cfg,candles,blocks,train_cache,market_cache):
    global _CTX
    _CTX=(cfg,candles,blocks,train_cache,market_cache)

def compute(cseed,policy):
    if _CTX is None:raise RuntimeError('Worker PPO sin contexto')
    cfg,candles,blocks,train_cache,market_cache=_CTX
    train_trades=[];oos_trades=[]
    trained=train_policy(policy,candles[:cfg.train_bars],cfg,cseed,None,train_trades,market_cache=train_cache)
    recent_val,passes_recent,curve=validation(policy,candles,cfg,oos_trades,market_cache=market_cache)
    val=recent_val;legacy_ok=False;segments=None;combined_curve=None
    if passes_recent or cfg.mode=='laboratory':
        val,legacy_ok,segments,combined_curve=evaluate_frozen(
            policy,blocks,cfg,recent_val,curve,
            candles[cfg.train_bars]['ts'],candles[-1]['ts'])
    return policy,trained,recent_val,passes_recent,curve,val,legacy_ok,segments,combined_curve,train_trades,oos_trades
