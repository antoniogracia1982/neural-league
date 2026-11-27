"""Resumen gráfico min/max sin perder picos ni valles de la serie completa."""
from collections import OrderedDict

_CACHE=OrderedDict()

def sampled(db,max_points=2100):
    name=str(db.cfg.database)
    state=db.db.execute('SELECT COUNT(*) n,MAX(candle_ts) ts FROM global_equity').fetchone()
    key=(name,int(state['n'] or 0),int(state['ts'] or 0),max_points)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    rows=[dict(r) for r in db.db.execute('''SELECT candle_ts ts,equity,realized_balance,open_pnl
       FROM global_equity ORDER BY candle_ts''')]
    if len(rows)<=max_points:result=rows
    else:
        # Dos puntos extremos de cada variable y segmento; conservar extremos
        # reales de los datos, no inventar nuevas cotizaciones.
        bins=max(1,max_points//5)
        width=max(1,(len(rows)+bins-1)//bins)
        picks={0,len(rows)-1}
        for lo in range(0,len(rows),width):
            hi=min(len(rows),lo+width)
            picks.add(lo);picks.add(hi-1)
            for keyfield in ('equity','realized_balance'):
                vals=[float(rows[j][keyfield]) for j in range(lo,hi)]
                picks.add(lo+min(range(len(vals)),key=vals.__getitem__))
                picks.add(lo+max(range(len(vals)),key=vals.__getitem__))
        result=[rows[i] for i in sorted(picks)]
    _CACHE[key]=result
    while len(_CACHE)>5:_CACHE.popitem(last=False)
    return result
