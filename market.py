"""OHLCV real Binance USD-M y cotización BBO pública; modo demo claramente ficticio."""
import time
import math
import os
import requests
import numpy as np
from config import Config

INTERVAL_MS={'5m':300_000,'15m':900_000,'30m':1_800_000,'1h':3_600_000,
             '4h':14_400_000,'8h':28_800_000,'1d':86_400_000,'1w':604_800_000}
# Cada worker nace con BTC_INTERVAL de la configuración bloqueada del experimento.
BAR_MS=INTERVAL_MS.get(os.environ.get('BTC_INTERVAL','5m'),300_000)
BASE = 'https://fapi.binance.com'

class MarketError(RuntimeError):
    pass


class BinanceMarket:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'NeuralLeaguePaperResearch/4.0'})

    def get(self, path, params=None):
        try:
            r = self.session.get(BASE + path, params=params, timeout=12)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            raise MarketError(f'Binance {path}: {exc}; comprueba red, region y simbolo') from exc

    def check_symbol(self):
        data = self.get('/fapi/v1/exchangeInfo')
        item = next((s for s in data.get('symbols',[]) if s.get('symbol')==self.cfg.symbol),None)
        if not item or item.get('status')!='TRADING':
            raise MarketError(f'{self.cfg.symbol} no figura como TRADING en futuros USD-M')
        return item

    def latest_candles(self):
        # Binance limita las consultas a 1.500 velas: paginar hacia atrás
        # hasta obtener 4.000 velas cerradas (o el total configurado).
        now=int(time.time()*1000)
        unique={}
        end_time=None
        retries=0
        while len(unique)<self.cfg.history_bars:
            params={'symbol':self.cfg.symbol,'interval':self.cfg.interval,
                    'limit':min(1500,self.cfg.history_bars-len(unique)+2)}
            if end_time is not None:params['endTime']=end_time
            rows=self.get('/fapi/v1/klines',params)
            if not rows:
                raise MarketError(f'Histórico incompleto: {len(unique)}/{self.cfg.history_bars} velas')
            for r in rows:
                if int(r[6]) < now-2000:
                    unique[int(r[0])]=r
            oldest=int(rows[0][0]);end_time=oldest-1
            retries+=1
            if retries>20:
                raise MarketError('No se pudo paginar el histórico completo')
        rows=sorted(unique.values(),key=lambda r:int(r[0]))[-self.cfg.history_bars:]
        if len(rows)!=self.cfg.history_bars:
            raise MarketError(f'Esperadas {self.cfg.history_bars} velas, recibidas {len(rows)}')
        for a,b in zip(rows,rows[1:]):
            if int(b[0])-int(a[0])!=BAR_MS:
                raise MarketError('Huecos detectados en las velas históricas')
        return [dict(ts=int(r[0]),open=float(r[1]),high=float(r[2]),low=float(r[3]),
                     close=float(r[4]),volume=float(r[5])) for r in rows]

    def quote(self):
        d = self.get('/fapi/v1/ticker/bookTicker',{'symbol':self.cfg.symbol})
        bid,ask = float(d['bidPrice']),float(d['askPrice'])
        if not (0 < bid <= ask and math.isfinite(bid) and math.isfinite(ask)):
            raise MarketError('Cotización bookTicker invalida')
        return {'bid':bid,'ask':ask,'ts':int(time.time()*1000),'source':'BINANCE_LIVE'}


class DemoMarket:
    """NUNCA representa datos históricos reales. Solo para la prueba de software."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.rng=np.random.default_rng(cfg.seed)
        self.now=int(time.time()*1000)//BAR_MS*BAR_MS-cfg.history_bars*BAR_MS
        self.last_price=63000.
        self.candles=[self._next() for _ in range(cfg.history_bars)]
        self.last_step=time.monotonic()

    def _next(self):
        old=self.last_price
        step=float(self.rng.normal(0,0.0014))
        close=max(1000.,old*math.exp(step))
        up=float(abs(self.rng.normal(0,0.0005)))
        dn=float(abs(self.rng.normal(0,0.0005)))
        h=max(old,close)*(1+up)
        l=min(old,close)*(1-dn)
        candle=dict(ts=self.now,open=old,high=h,low=l,close=close,
                    volume=float(self.rng.lognormal(3.4,.35)))
        self.now+=BAR_MS
        self.last_price=close
        return candle

    def latest_candles(self):
        # Una vela ficticia nueva por 1.5 segundos; el entrenamiento sigue usando 2000 x 5m.
        if time.monotonic()-self.last_step>=1.5:
            self.candles.append(self._next())
            self.candles=self.candles[-self.cfg.history_bars:]
            self.last_step=time.monotonic()
        return list(self.candles)

    def quote(self):
        mid=self.last_price
        spr=self.cfg.hist_spread_bps/20000
        return {'bid':mid*(1-spr),'ask':mid*(1+spr),
                'ts':int(time.time()*1000),'source':'SINTETICO_DEMO'}


def quote_from_close(close,spread_bps):
    delta=close*spread_bps/20000.0
    return (close-delta,close+delta)
