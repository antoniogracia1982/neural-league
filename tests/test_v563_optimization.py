"""Regresión de rendimiento V5.6.3: igualdad causal, cachés y PPO multiproceso.
No descarga datos de Binance ni envía órdenes de mercado.
"""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import config
import processes
from config import Config
from neural import Policy,market_observation,precompute_market_observations,rollout
from optimization import PolicyCache
from storage_v5 import StorageV5
from market import BAR_MS


def make_candles(n=500,start=1_600_000_000_000):
    rng=np.random.default_rng(1917)
    candles=[]
    value=100.
    for i in range(n):
        op=value;cl=op*(1+.0002*np.sin(i/13)+.0001*rng.normal())
        candles.append(dict(ts=start+i*BAR_MS,open=op,high=max(op,cl)*1.0002,
            low=min(op,cl)*.9998,close=cl,volume=float((i%17)-3)))
        value=cl
    return candles


class TestOptimizations(unittest.TestCase):
    def test_causal_vectorization_matches_original_exactly(self):
        for n,w in ((1,16),(2,16),(200,2),(500,16),(200,99)):
            bars=make_candles(n)
            old=np.stack([market_observation(bars,i,w) for i in range(len(bars))])
            new=precompute_market_observations(bars,w)
            np.testing.assert_allclose(new,old,rtol=0,atol=1e-13)
            if n>w:
                other=[dict(row) for row in bars]
                other[-1]['close']*=1.8
                changed=precompute_market_observations(other,w)
                np.testing.assert_allclose(changed[:-1],new[:-1],rtol=0,atol=0)

    def test_overlap_weighting_requires_new_scientific_signature(self):
        from laboratory import _signature
        cfg=Config(mode='laboratory',lab_universe_bars=700,lab_warmup_bars=500,
            train_bars=100,oos_bars=100,robust_blocks=2,robust_block_bars=100,
            lab_future_horizon_bars=12,lab_holdout_fraction=.1,lab_max_research_bars=500)
        with patch.dict(os.environ,{'BTC_EVAL_OVERLAP_WEIGHTING':'0'}):
            original=_signature(cfg)
        with patch.dict(os.environ,{'BTC_EVAL_OVERLAP_WEIGHTING':'1'}):
            experimental=_signature(cfg)
        self.assertNotEqual(original,experimental)
        self.assertIn('eval_overlap_weighting',experimental)

    def test_inference_cache_and_single_forward(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as folder:
            class Dummy:
                pass
            db=Dummy();db.cfg=Dummy();db.cfg.database=Path(folder)/'neural.sqlite3'
            db.db=sqlite3.connect(':memory:');db.db.row_factory=sqlite3.Row
            db.db.execute('CREATE TABLE models(id INTEGER PRIMARY KEY, sha256 TEXT,architecture TEXT,weights BLOB)')
            model=Policy(85,32,np.random.default_rng(3))
            blob=model.pack();sha=hashlib.sha256(blob).hexdigest()
            arch=json.dumps(dict(window=16,hidden=32))
            db.db.execute('INSERT INTO models VALUES (?,?,?,?)',(12,sha,arch,blob))
            m=db.db.execute('SELECT * FROM models').fetchone()
            cache=PolicyCache(2)
            p=cache.from_row(db,m)
            self.assertIs(cache.from_row(db,m),p)
            self.assertIs(cache.from_id(db,12)[0],p)
            self.assertEqual((cache.misses,cache.hits),(1,2))
            with patch.object(processes,'POLICIES',cache):
                from unittest.mock import MagicMock
                p.forward=MagicMock(wraps=p.forward)
                for _ in range(3):
                    act,probs=processes.model_action(db,m,np.zeros(85),np.ones(6,dtype=bool))
                    self.assertEqual(act,int(np.argmax(probs)))
                self.assertEqual(p.forward.call_count,3)
            # Cambiar pesos y SHA invalida la entrada anterior.
            other=Policy(85,32,np.random.default_rng(4))
            db.db.execute('UPDATE models SET sha256=?,weights=? WHERE id=?',
                (hashlib.sha256(other.pack()).hexdigest(),other.pack(),12))
            self.assertIsNot(cache.from_id(db,12)[0],p)
            db.db.close()

    def test_rollout_without_transitions_has_same_economics(self):
        cfg=Config(mode='demo',history_bars=4000)
        bars=make_candles(190)
        p=Policy(cfg.input_dim,cfg.hidden,np.random.default_rng(77))
        a=rollout(p,bars,cfg,start_idx=cfg.window-1,train=False)
        b=rollout(p,bars,cfg,start_idx=cfg.window-1,train=False,
                  collect_transitions=False,
                  market_cache=precompute_market_observations(bars,cfg.window))
        self.assertEqual(a[0],b[0])
        np.testing.assert_array_equal(a[2],b[2])
        np.testing.assert_array_equal(a[3],b[3])
        self.assertEqual(b[1],[])
        self.assertGreater(len(a[1]),0)

    def test_account_transactions_rollback(self):
        cfg=Config(mode='laboratory',lab_universe_bars=700,lab_warmup_bars=500,
            train_bars=100,oos_bars=100,robust_blocks=2,robust_block_bars=100,
            lab_future_horizon_bars=12,lab_holdout_fraction=.1,lab_max_research_bars=500)
        with tempfile.TemporaryDirectory() as folder,patch('config.DATA',Path(folder)):
            db=StorageV5(cfg)
            db.set_meta('lab_cursor_ts',100)
            with self.assertRaisesRegex(RuntimeError,'fallo simulado'):
                with db.atomic():
                    db.set_meta('lab_cursor_ts',200)
                    db.record_quote(dict(ts=200,bid=100,ask=101,source='PRUEBA'))
                    raise RuntimeError('fallo simulado')
            self.assertEqual(db.get_meta('lab_cursor_ts'),'100')
            self.assertIsNone(db.db.execute('SELECT 1 FROM quotes WHERE ts=200').fetchone())
            db.close()


def _research_result(parallel):
    import processes
    from unittest.mock import patch
    bars=make_candles(500)
    cfg=Config(mode='laboratory',lab_universe_bars=700,lab_warmup_bars=500,
            train_bars=100,oos_bars=100,robust_blocks=2,robust_block_bars=100,
            lab_future_horizon_bars=12,lab_holdout_fraction=.1,lab_max_research_bars=500,
            lab_variant='learned',candidates_per_round=2,train_episodes=1,ppo_epochs=1)
    with tempfile.TemporaryDirectory() as folder, patch('config.DATA',Path(folder)),\
         patch.object(processes,'DATA',Path(folder)), patch.object(processes,'LOGS',Path(folder)),\
         patch.dict(os.environ,{'BTC_PPO_WORKERS':str(parallel)}):
        db=StorageV5(cfg)
        processes.research_round(db,bars[-200:],universe=bars)
        rows=[tuple(r) for r in db.db.execute('''SELECT m.seed,m.parent_id,m.train_pnl,m.val_pnl,
          m.val_trades,p.selected,p.feature_json,p.forecast_json,l.origin
          FROM models m JOIN evaluator_predictions p ON p.model_id=m.id
          JOIN lineage_v56 l ON l.model_id=m.id ORDER BY m.id''')]
        db.close()
        return rows


class TestOptionalParallel(unittest.TestCase):
    def test_parallel_training_matches_serial_candidate_results(self):
        serial=_research_result(1)
        parallel=_research_result(2)
        self.assertEqual(serial,parallel)
        self.assertEqual(len(serial),2)


if __name__=='__main__':unittest.main()
