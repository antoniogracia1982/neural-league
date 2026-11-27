"""V4.1: curva por trade, separación TRAIN/OOS/PAPER y migración V4.0."""
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from config import Config
from market import DemoMarket
from neural import Policy, rollout, train_policy, validation
from storage_v5 import StorageV5 as Storage


class TradeEquityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = replace(Config(mode='demo'), train_episodes=1,ppo_epochs=1,
                          candidates_per_round=1)
        cls.candles = DemoMarket(cls.cfg).latest_candles()
        cls.trained_policy = Policy(cls.cfg.input_dim,cls.cfg.hidden,np.random.default_rng(9321))
        cls.train_history=[]
        cls.oos_history=[]
        cls.train=train_policy(cls.trained_policy,cls.candles[:1000],cls.cfg,721,
                               trade_sink=cls.train_history)
        cls.oos,cls.accepted,cls.returns=validation(cls.trained_policy,cls.candles,cls.cfg,
                                                    trade_sink=cls.oos_history)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.patch=patch('config.DATA',Path(self.tmp.name))
        self.patch.start()
        self.db=Storage(self.cfg)
        rid,_=self.db.round_start(731,self.candles)
        self.mid=self.db.add_model(rid,731,None,self.trained_policy,
                                    self.train,self.oos,self.accepted,self.returns,
                                    self.candles[-1]['ts'],
                                    train_history=self.train_history,oos_history=self.oos_history)
        self.db.round_finish(rid,1,int(self.accepted),0)

    def tearDown(self):
        self.db.close()
        self.patch.stop()
        self.tmp.cleanup()

    def test_historical_counts_and_pnl_match_original(self):
        for stage,expected in [('train',self.train),('oos',self.oos)]:
            d=self.db.trade_equity(self.mid,stage)
            self.assertEqual(d['closed'],expected['trades'])
            self.assertEqual(len(d['points']),expected['trades']+1)
            self.assertAlmostEqual(d['total_net'],expected['pnl'],places=5)
            self.assertAlmostEqual(d['final_equity'],expected['final_equity'],places=5)
            self.assertAlmostEqual(d['points'][0]['equity'],100.,places=5)
            self.assertEqual(d['replay_source'],'CAPTURA_ORIGINAL')

    def test_each_trade_includes_costs_and_after_close_equity(self):
        d=self.db.trade_equity(self.mid,'oos')
        self.assertGreater(d['closed'],0)
        for trade in d['trades']:
            self.assertGreaterEqual(trade['costs'],0)
            self.assertTrue(math.isfinite(trade['equity_marked']))
            self.assertAlmostEqual(trade['gross']-trade['costs'],trade['net'],places=8)
        self.assertAlmostEqual(d['trades'][-1]['equity'],100.+d['total_net'],places=8)

    def test_existing_v4_model_replays_from_weights_and_dataset(self):
        self.db.db.execute('DELETE FROM historical_trades WHERE model_id=?',(self.mid,))
        self.db.db.execute('DELETE FROM historical_replays WHERE model_id=?',(self.mid,))
        historical=self.db.trade_equity(self.mid,'oos')
        self.assertEqual(historical['replay_source'],'REPLAY_4000_VELAS')
        self.assertEqual(historical['closed'],self.oos['trades'])
        self.assertAlmostEqual(historical['total_net'],self.oos['pnl'],places=5)
        # La segunda inspección no recalcula ni altera el histórico.
        again=self.db.trade_equity(self.mid,'oos')
        self.assertEqual(again['points'],historical['points'])
        self.assertEqual(again['replay_source'],'REPLAY_4000_VELAS')

    def test_paper_is_separate_and_preserves_actual_equity(self):
        m=self.db.model(self.mid)
        acc=self.db.account(m)
        self.db.attach_account(self.mid,acc)
        acc.action(1,100,100,3_000_000)
        self.db.persist_account(m,acc,100,100,3_000_000)
        acc.action(3,101,101,3_300_000)
        self.db.persist_account(m,acc,101,101,3_300_000)
        p=self.db.trade_equity(self.mid,'paper')
        self.assertEqual(p['closed'],1)
        self.assertAlmostEqual(p['total_net'],(15/100)*(101-100)-.009-.00909,places=5)
        self.assertAlmostEqual(p['final_equity'],acc.cash,places=8)
        self.assertAlmostEqual(p['trades'][0]['equity_marked'],acc.cash,places=8)
        self.assertNotEqual(self.db.trade_equity(self.mid,'train')['closed'],p['closed'])

    def test_backwards_compatible_migration_of_trades_column(self):
        self.db.db.execute('ALTER TABLE trades RENAME TO trades_temp')
        # Reproduce el esquema antiguo de V4.0 donde no existía equity_after_close.
        self.db.db.execute('''CREATE TABLE trades(
            id INTEGER PRIMARY KEY AUTOINCREMENT,model_id INTEGER NOT NULL,
            position_id INTEGER,side TEXT,opened_ts INTEGER,closed_ts INTEGER,
            entry REAL,exit REAL,qty REAL,notional REAL,
            entry_fee REAL,entry_penalty REAL,exit_fee REAL,exit_penalty REAL,
            gross REAL,net REAL,reason TEXT)''')
        self.db.db.execute('DROP TABLE trades_temp')
        self.db.close()
        self.db=Storage(self.cfg)
        cols=[r['name'] for r in self.db.db.execute('PRAGMA table_info(trades)')]
        self.assertIn('equity_after_close',cols)

    def test_direct_liquidation_snapshots_correct_market_quote(self):
        m=self.db.model(self.mid)
        acc=self.db.account(m)
        self.db.attach_account(self.mid,acc)
        self.assertTrue(acc.open('LONG',100,100,1_000_000))
        acc.liquidate(105,105,1_300_000,'CIERRE_RIESGO')
        self.db.persist_account(m,acc,105,105,1_300_000)
        data=self.db.trade_equity(self.mid,'paper')
        self.assertEqual(data['closed'],1)
        self.assertAlmostEqual(data['trades'][0]['equity_marked'],acc.cash,places=8)
        self.assertEqual(data['trades'][0]['reason'],'CIERRE_RIESGO')

    def test_paper_old_trades_no_marked_equity_fallback_to_realized(self):
        self.db.db.execute('''INSERT INTO trades(model_id,closed_ts,net,entry_fee,entry_penalty,
                           exit_fee,exit_penalty) VALUES(?,?,?,?,?,?,?)''',
                           (self.mid,100,0.5,.01,.005,.01,.005))
        paper=self.db.trade_equity(self.mid,'paper')
        self.assertEqual(paper['closed'],1)
        self.assertAlmostEqual(paper['final_equity'],100.5)
        self.assertIsNone(paper['trades'][0]['equity_marked'])
        self.assertFalse(paper['has_marked'])

    def test_missing_dataset_reports_replay_error_instead_of_fabrication(self):
        self.db.db.execute('DELETE FROM historical_trades WHERE model_id=?',(self.mid,))
        self.db.db.execute('DELETE FROM historical_replays WHERE model_id=?',(self.mid,))
        self.db.db.execute('UPDATE rounds SET dataset_id=NULL WHERE id=(SELECT round_id FROM models WHERE id=?)',(self.mid,))
        with self.assertRaisesRegex(RuntimeError,'Dataset original no archivado'):
            self.db.trade_equity(self.mid,'oos')

if __name__=='__main__':unittest.main()
