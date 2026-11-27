"""Regression tests for V5.6.1: stopped policies, persisted robustness, log diagnostics.

A stopped policy is liquidated and remains FLAT for the remaining test bars.
These are accounting zeros, not generated market data or profitable trades.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import app
import robustness
from config import Config
from market import BAR_MS
from storage_v5 import StorageV5
from neural import Policy


def lab_config():
    return Config(mode='laboratory',lab_universe_bars=700,lab_warmup_bars=500,
        train_bars=100,oos_bars=100,robust_blocks=2,robust_block_bars=100,
        lab_future_horizon_bars=12,lab_holdout_fraction=.1,
        lab_bars_per_tick=50,lab_tick_seconds=0,lab_research_every_bars=50,
        lab_manager_every_bars=10,lab_max_research_bars=500)


class StoppedSegmentTests(unittest.TestCase):
    def test_shortened_segment_is_padded_with_no_further_profit(self):
        cfg=lab_config()
        data=[{'ts':i*BAR_MS,'open':60_000.,'high':60_100.,'low':59_900.,
               'close':60_000.,'volume':100.} for i in range(500)]
        prepared=[(16,data[10:126],None),(132,data[126:242],None)]
        # Model hits max DD and stops after 2 bars in each historical test.
        loss=dict(pnl=-5.,drawdown=.05,trades=1,score=-5.)
        with patch.object(robustness,'rollout',return_value=(loss,[],np.array([-3.,-2.]),[])):
            final,approved,segments,curve=robustness.evaluate_frozen(
                None,prepared,cfg,loss,np.array([-4.]),data[300]['ts'],data[399]['ts'])
        self.assertEqual(len(curve),300)
        self.assertEqual([seg['bars'] for seg in segments],[100,100,100])
        self.assertEqual([seg['actual_bars'] for seg in segments],[2,2,1])
        self.assertAlmostEqual(final['pnl'],-15.)
        self.assertFalse(approved)
        delta=np.diff(np.r_[cfg.strategy_capital,curve])
        self.assertAlmostEqual(float(delta[2:100].sum()),0.,places=8)
        self.assertAlmostEqual(float(delta[102:200].sum()),0.,places=8)
        self.assertAlmostEqual(float(delta[201:].sum()),0.,places=8)

        with tempfile.TemporaryDirectory() as folder:
            with patch('config.DATA',Path(folder)):
                # StorageV5 uses cfg.database from config.DATA.
                db=StorageV5(cfg)
                rid,_=db.round_start(15,data[300:500])
                policy=Policy(cfg.input_dim,cfg.hidden,np.random.default_rng(3))
                mid=db.add_model(rid,15,None,policy,loss,loss,False,np.array([-4.]),data[499]['ts'])
                db.save_robustness(mid,data[:500],15,loss,final,approved,segments,curve)
                detail=db.robustness_detail(mid)
                self.assertEqual(detail['total_bars'],300)
                self.assertEqual([t['actual_bars'] for t in detail['tests']],[2,2,1])
                db.close()

    def test_inconsistent_segment_length_still_rejected(self):
        with self.assertRaisesRegex(ValueError,'retornos inválidos'):
            robustness._full_horizon_returns(np.ones(101),100,'HISTORICO')
        with self.assertRaisesRegex(ValueError,'retornos inválidos'):
            robustness._full_horizon_returns(np.array([]),100,'HISTORICO')
        out,n=robustness._full_horizon_returns(np.array([-.3]),100,'HISTORICO')
        self.assertEqual(n,1)
        self.assertEqual(len(out),100)
        self.assertAlmostEqual(float(out.sum()),-.3)

    def test_error_endpoint_reads_known_file_and_rejects_unknown_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            filepath=Path(folder)/'research_laboratory.jsonl'
            filepath.write_text(json.dumps(dict(ts=10,level='ERROR',message='Fallo de robustez',role='research'))+'\n',encoding='utf8')
            with patch.object(app,'LOGS',Path(folder)):
                with TestClient(app.app) as client:
                    d=client.get('/api/last-error?mode=laboratory')
                    self.assertEqual(d.status_code,200)
                    self.assertEqual(d.json()['error'],'Fallo de robustez')
                    self.assertEqual(client.get('/api/last-error?mode=../../etc').status_code,400)


if __name__=='__main__':unittest.main()
