"""Universo histórico de 200.000 velas cerradas para pruebas de robustez.

La fuente histórica se archiva una sola vez por timestamp en el SQLite de archivo.
La descarga inicial usa datos públicos; después se añaden las velas de live_market.
Ningún resultado de los ocho bloques aleatorios modifica los pesos PPO.
"""
import math
import time
import numpy as np
from market import BAR_MS, BinanceMarket
from storage import utc_ms
from archive_lock import archive_lock

TOTAL_BARS = 200_000
RECENT_BARS = 4_000
EXTRA_BLOCKS = 8
BLOCK_BARS = 2_000
COLUMNS = ('ts','open','high','low','close','volume')


def check_continuity(bars, expected=None):
    if expected is not None and len(bars)!=expected:
        raise ValueError(f'Universo incompleto: {len(bars)}/{expected} velas')
    if not bars:
        raise ValueError('No hay velas históricas')
    times=np.fromiter((int(b['ts']) for b in bars),dtype=np.int64,count=len(bars))
    if np.any(np.diff(times)!=BAR_MS):
        raise ValueError('Hueco o duplicado entre velas históricas')
    return True


def fetch_binance_universe(feed, end_ts, amount=TOTAL_BARS, on_progress=None):
    """Paginar hacia atrás hasta el cierre de end_ts, sin consultar velas futuras.

    Binance permite un máximo de 1500 klines por consulta. Se controla el
    número de páginas y se reutiliza la descarga para todas las rondas.
    """
    if amount<1:raise ValueError('Universo de tamaño inválido')
    unique={};end_time=int(end_ts)+BAR_MS-1
    max_pages=math.ceil(amount/1500)+5
    for page in range(max_pages):
        remaining=amount-len(unique)
        if remaining<=0:break
        limit=min(1500,remaining)
        rows=feed.get('/fapi/v1/klines',{
            'symbol':feed.cfg.symbol,'interval':feed.cfg.interval,
            'limit':limit,'endTime':end_time})
        if not rows:raise RuntimeError(f'Binance no devolvió histórico: {len(unique)}/{amount}')
        for r in rows:
            ts=int(r[0]);end=int(r[6])
            if ts<=end_ts and end<utc_ms()-2000:
                unique[ts]=dict(ts=ts,open=float(r[1]),high=float(r[2]),
                                low=float(r[3]),close=float(r[4]),volume=float(r[5]))
        oldest=int(rows[0][0]);nxt=oldest-1
        if nxt>=end_time:raise RuntimeError('Binance no permite avanzar en la paginación histórica')
        end_time=nxt
        if on_progress:on_progress(len(unique),amount)
        # Evita descargar 200.000 velas en una ráfaga de peticiones.
        if page and page%25==0:time.sleep(.2)
    bars=[unique[k] for k in sorted(unique)][-amount:]
    check_continuity(bars,amount)
    if bars[-1]['ts']!=int(end_ts):
        raise RuntimeError('La descarga no termina en la última vela esperada')
    return bars


def demo_universe(recent,seed,total=TOTAL_BARS):
    """Prefijo sintético reproducible SOLO para DEMO. Nunca se etiqueta Binance."""
    check_continuity(recent)
    extra=total-len(recent)
    if extra<0:return list(recent[-total:])
    rng=np.random.default_rng(seed)
    old=[None]*extra
    price=float(recent[0]['open'])
    for i in range(extra-1,-1,-1):
        ret=float(rng.normal(0,.0012))
        start=price/math.exp(ret)
        noise=float(abs(rng.normal(0,.0003)))
        old[i]=dict(ts=int(recent[0]['ts']-(extra-i)*BAR_MS),
                    open=start,high=max(start,price)*(1+noise),
                    low=min(start,price)*(1-noise),close=price,
                    volume=float(rng.lognormal(3.4,.4)))
        price=start
    bars=old+list(recent)
    check_continuity(bars,total)
    return bars


def store_candles(db,bars):
    """Archivar sin sobrescribir información histórica anterior."""
    with archive_lock(db.cfg.archive_database.with_suffix('.lock')):
        with db.atomic():
            db.db.executemany('''INSERT OR IGNORE INTO archive.market_bars
               (ts,open,high,low,close,volume) VALUES(?,?,?,?,?,?)''',
               ((int(r['ts']),float(r['open']),float(r['high']),float(r['low']),
                 float(r['close']),float(r['volume'])) for r in bars))


def read_universe(db,end_ts,total=TOTAL_BARS):
    rows=db.db.execute('''SELECT ts,open,high,low,close,volume
          FROM archive.market_bars WHERE ts<=? ORDER BY ts DESC LIMIT ?''',
          (int(end_ts),int(total))).fetchall()
    bars=[dict(row) for row in reversed(rows)]
    try:check_continuity(bars,total)
    except ValueError:return None
    if bars[-1]['ts']!=int(end_ts):return None
    return bars


def ensure_universe(db,recent,feed=None,on_progress=None,total=TOTAL_BARS):
    """Una sola precarga; siguientes rondas solo incorporan velas nuevas.

    El archivo histórico es parte de archive_*.sqlite3 y por tanto se incluye
    en la copia de seguridad conjunta del proyecto.
    """
    check_continuity(recent,RECENT_BARS if total==TOTAL_BARS else None)
    if len(recent)>total:recent=recent[-total:]
    end_ts=int(recent[-1]['ts'])
    # La escritura de 4k rows duplicadas se evita comprobando los extremos.
    last=db.db.execute('SELECT MAX(ts) AS ts FROM archive.market_bars').fetchone()['ts']
    if last is None or last<end_ts:
        if last is not None and last>=int(recent[0]['ts']):
            store_candles(db,[r for r in recent if int(r['ts'])>last])
        else:
            if db.cfg.mode in ('binance','laboratory'):
                source=feed or BinanceMarket(db.cfg)
                bars=fetch_binance_universe(source,end_ts,total,on_progress)
                # Evitar una descarga inconsistente con la serie PAPER reciente.
                if [r['ts'] for r in bars[-len(recent):]] != [r['ts'] for r in recent]:
                    raise RuntimeError('Histórico Binance no coincide temporalmente con PAPER')
                store_candles(db,bars)
            else:
                store_candles(db,demo_universe(recent,db.cfg.seed,total))
    bars=read_universe(db,end_ts,total)
    if bars is None:
        # Recuperar huecos antiguos de un archivo parcial sin borrar velas.
        if db.cfg.mode in ('binance','laboratory'):
            source=feed or BinanceMarket(db.cfg)
            bars=fetch_binance_universe(source,end_ts,total,on_progress)
            store_candles(db,bars)
            bars=read_universe(db,end_ts,total)
        if bars is None:raise RuntimeError('No se pudo reconstruir un universo continuo de 200.000 velas')
    # Verificar que la cola coincide con las velas ya procesadas por PAPER.
    if [r['ts'] for r in bars[-len(recent):]] != [r['ts'] for r in recent]:
        raise RuntimeError('Las 4.000 velas recientes no coinciden con el universo de investigación')
    return bars


def random_blocks(total,seed,window=16,block=BLOCK_BARS,n=EXTRA_BLOCKS,
                  recent=RECENT_BARS):
    """Seleccionar índices de inicio sin solapar pruebas ni las 4k recientes."""
    if total < recent+n*block+window:
        raise ValueError('Universo insuficiente para bloques históricos independientes')
    rng=np.random.default_rng(int(seed))
    # Distribuir aleatoriamente los espacios libres entre bloques. A diferencia
    # del rechazo secuencial, siempre funciona incluso cuando hay poco margen.
    slack=total-recent-window-n*block
    cuts=np.sort(rng.choice(slack+n,size=n,replace=False))
    gaps=np.diff(np.concatenate(([-1],cuts,[slack+n])))-1
    cursor=window+int(gaps[0]);chosen=[]
    for i in range(n):
        chosen.append(cursor)
        cursor+=block+int(gaps[i+1])
    return chosen
