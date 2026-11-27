"""V5.4: universo 200k, nueve bloques, curva virtual, selección agregada."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from config import Config
from market import BAR_MS
from universe import (check_continuity,random_blocks,ensure_universe,
                      read_universe,fetch_binance_universe)
from robustness import prepare_blocks,evaluate_frozen
from neural import Policy,validation,precompute_market_observations
from storage_v5 import StorageV5

START=1_700_000_000_000

def make_bars(n, ts=START):
    return [dict(ts=ts+i*BAR_MS,open=100.+i*.001,high=100.05+i*.001,
                 low=99.95+i*.001,close=100.+i*.001,volume=10.+(i%10))
            for i in range(n)]

class UniverseTests(unittest.TestCase):
    def test_random_eight_2000_blocks_within_200k(self):
        for seed in [0,1,1500,987654]:
            starts=random_blocks(200_000,seed,16)
            self.assertEqual(starts,sorted(set(starts)))
            self.assertEqual(starts,random_blocks(200_000,seed,16))
            self.assertEqual(len(starts),8)
            for s in starts:
                self.assertGreaterEqual(s,16)
                self.assertLessEqual(s+2_000,196_000)
            self.assertTrue(all(b-a>=2000 for a,b in zip(starts,starts[1:])))
    def test_missing_bar_rejected(self):
        bars=make_bars(10);bars.pop(4)
        with self.assertRaises(ValueError):check_continuity(bars)
    def test_public_binance_pagination_to_last_closed_bar(self):
        rows=[]
        for b in make_bars(3600):
            rows.append([b['ts'],b['open'],b['high'],b['low'],b['close'],b['volume'],b['ts']+BAR_MS-1])
        class Fake:
            cfg=Config(mode='binance')
            def __init__(self):self.calls=[]
            def get(self,p,params):
                self.calls.append(params)
                avail=[r for r in rows if r[0]<=params['endTime']]
                return avail[-params['limit']:]
        f=Fake()
        got=fetch_binance_universe(f,rows[-1][0],len(rows))
        self.assertEqual([b['ts'] for b in got],[b['ts'] for b in make_bars(3600)])
        self.assertEqual(len(f.calls),3)
        self.assertTrue(all(x['limit']<=1500 for x in f.calls))
    def test_sqlite_archives_universe_only_once_then_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('config.DATA',Path(tmp)):
                cfg=Config(mode='demo')
                db=StorageV5(cfg)
                recent=make_bars(4000)
                try:
                    uni=ensure_universe(db,recent,total=5000)
                    self.assertEqual(len(uni),5000)
                    again=ensure_universe(db,recent,total=5000)
                    self.assertEqual(uni,again)
                    self.assertEqual(db.db.execute('SELECT COUNT(*) FROM archive.market_bars').fetchone()[0],5000)
                    nxt=recent[1:]+make_bars(1,ts=recent[-1]['ts']+BAR_MS)
                    # make_bars last candle starts at next ts, only the timestamp matters.
                    later=ensure_universe(db,nxt,total=5000)
                    self.assertEqual(later[-1]['ts'],nxt[-1]['ts'])
                    self.assertEqual(db.db.execute('SELECT COUNT(*) FROM archive.market_bars').fetchone()[0],5001)
                finally:db.close()
    def test_robustness_metrics_stored_and_archived_with_original_oos_trades(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('config.DATA',Path(tmp)):
                cfg=Config(mode='demo')
                db=StorageV5(cfg)
                try:
                    bars=make_bars(4000)
                    rid,_=db.round_start(31,bars)
                    p=Policy(cfg.input_dim,cfg.hidden,np.random.default_rng(55))
                    trained=dict(pnl=.2,drawdown=.01,trades=10,score=.3)
                    aggregate=dict(pnl=4.8,drawdown=.04,trades=90,score=4.)
                    recent=dict(pnl=.6,drawdown=.02,trades=8,score=.6)
                    mid=db.add_model(rid,99,None,p,trained,aggregate,True,
                        np.ones(2000,dtype=float)*.0003,bars[-1]['ts'],
                        train_history=[],oos_history=[],oos_recent_val=recent)
                    segments=[dict(index=i+1,start_ts=bars[0]['ts']+i*2000*BAR_MS,
                        end_ts=bars[0]['ts']+(i+1)*2000*BAR_MS-1,
                        kind='OOS_RECIENTE' if i==8 else 'HISTORICO_ALEATORIO',
                        bars=2000,pnl=aggregate['pnl']/9,drawdown=.01,trades=10)
                        for i in range(9)]
                    curve=100+np.linspace(0,aggregate['pnl'],18000)
                    db.save_robustness(mid,[bars[0],bars[-1]],31,recent,aggregate,True,segments,curve)
                    m=db.model(mid)
                    self.assertAlmostEqual(m['val_pnl'],4.8) # gestora: nueve pruebas
                    record=db.db.execute('SELECT final_pnl FROM historical_replays WHERE model_id=? AND stage="oos"',(mid,)).fetchone()
                    self.assertAlmostEqual(record['final_pnl'],.6) # inspector: OOS reciente
                    d=db.robustness_detail(mid)
                    self.assertEqual(len(d['tests']),9)
                    self.assertEqual(d['total_bars'],18000)
                    self.assertAlmostEqual(d['points'][-1]['equity'],104.8,places=3)
                    from model_export import build_model_bundle
                    import zipfile,io
                    root=Path(__file__).resolve().parent.parent
                    with zipfile.ZipFile(io.BytesIO(build_model_bundle(db,mid,root))) as zipfile_:
                        self.assertIn('robustez_9_tramos.json',zipfile_.namelist())
                        self.assertIn('curva_robustez_virtual.float32.zlib',zipfile_.namelist())
                finally:db.close()

    def test_eight_historical_plus_recent_cumulative(self):
        cfg=Config(mode='demo')
        # 22k permite pruebas cortas: en producción la misma regla exige 200k.
        bars=make_bars(22000)
        starts=random_blocks(len(bars),123,16)
        chunks=prepare_blocks(bars,starts,cfg)
        self.assertEqual(len(chunks),8)
        for s,c,_ in chunks:
            self.assertEqual(len(c),2016)
            self.assertEqual(c[16]['ts'],bars[s]['ts'])
        p=Policy(cfg.input_dim,cfg.hidden,np.random.default_rng(11))
        for v in p.p.values():v.fill(0)
        p.p['bp'][0]=12.  # Siempre ESPERAR, no se inventan beneficios.
        immediate,accepted,returns=validation(
            p,bars[-4000:],cfg,market_cache=precompute_market_observations(bars[-4000:],16))
        self.assertFalse(accepted)
        final,ok,segments,curve=evaluate_frozen(p,chunks,cfg,immediate,returns,
                                              bars[-2000]['ts'],bars[-1]['ts'])
        self.assertEqual(len(segments),9)
        self.assertEqual([x['bars'] for x in segments],[2000]*9)
        self.assertEqual(len(curve),18000)
        self.assertAlmostEqual(final['pnl'],sum(x['pnl'] for x in segments))
        self.assertAlmostEqual(float(curve[-1]),100.)
        self.assertEqual(segments[-1]['kind'],'OOS_RECIENTE')
        self.assertFalse(ok)

if __name__=='__main__':unittest.main()
