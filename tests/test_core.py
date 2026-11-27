import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from config import Config
from simulator import Account
from neural import Policy,market_observation,train_policy,validation,correlation,rollout
from market import DemoMarket,quote_from_close
from storage import Storage

class TestPaper(unittest.TestCase):
    def test_entry_cost_roundtrip_long(self):
        a=Account(100,15,0.0004,0.2)
        self.assertTrue(a.open('LONG',100,100,0))
        self.assertAlmostEqual(a.cash,84.991)
        t=a.close('LONG',100,100,300000,'TEST')
        self.assertAlmostEqual(t['entry_fee'],0.006)
        self.assertAlmostEqual(t['entry_penalty'],0.003)
        self.assertAlmostEqual(t['exit_fee'],0.006)
        self.assertAlmostEqual(t['exit_penalty'],0.003)
        self.assertAlmostEqual(t['net'],-0.018)
        self.assertAlmostEqual(a.cash,99.982)
    def test_short_bid_ask(self):
        a=Account(100,15,0.0004,0.2)
        a.open('SHORT',99,101,0)
        t=a.close('SHORT',99,101,300000,'TEST')
        self.assertTrue(t['net']<0)
    def test_cash_occupied_no_seventh(self):
        a=Account(100,15,0.0004,0.2)
        for i in range(6): self.assertTrue(a.open('LONG',100,100,i))
        self.assertFalse(a.open('SHORT',100,100,6))
        self.assertEqual(len(a.positions),6)
        self.assertAlmostEqual(a.cash,9.946)
        self.assertLess(a.free_cash(),a.cash)  # margen de comisiones de cierre y PnL flotante
    def test_drawdown_closes_positions(self):
        a=Account(100,15,0.0004,0.2)
        for i in range(6):a.open('LONG',100,100,i)
        a.mark(60,60,300000)
        self.assertTrue(a.stopped)
        self.assertEqual(len(a.positions),0)
    def test_mask_disallows_closing_empty(self):
        a=Account(100,15,0.0004,0.2)
        self.assertEqual(a.mask(),[True,True,True,False,False,False])

class TestNeural(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=replace(Config(mode='demo'),candidates_per_round=1,train_episodes=1,ppo_epochs=1)
        cls.rows=DemoMarket(cls.cfg).latest_candles()
    def test_no_future_leak(self):
        a=market_observation(self.rows,300,16)
        modified=[dict(r) for r in self.rows]
        modified[301]['close']*=1000
        self.assertTrue(np.allclose(a,market_observation(modified,300,16)))
    def test_policy_serialization(self):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(5))
        p2=Policy.unpack(p.pack(),self.cfg.input_dim,self.cfg.hidden)
        x=np.zeros(self.cfg.input_dim)
        self.assertTrue(np.allclose(p.forward(x)[0],p2.forward(x)[0]))
    def test_learning_changes_weights(self):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(9))
        initial=p.p['wp'].copy()
        train_policy(p,self.rows[:self.cfg.train_bars],self.cfg,121)
        self.assertFalse(np.allclose(initial,p.p['wp']))
    def test_out_of_sample(self):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(15))
        valid,passed,rets=validation(p,self.rows,self.cfg)
        self.assertIsInstance(passed,bool)
        self.assertLessEqual(len(rets),self.cfg.train_bars)
    def test_correlation(self):
        self.assertGreater(correlation(np.arange(100),np.arange(100)*3),.99)
        self.assertEqual(correlation(np.ones(100),np.ones(100)),0.)
    def test_execution_after_observed_candle(self):
        # La decisión basada en el cierre de la vela 1999 debe ejecutarse
        # en la APERTURA de la vela 2000; nunca al cierre 999 ni cierre 1000.
        class OpenPolicy:
            def select(self,obs,mask,rng=None,greedy=False):return 1,-1.0,0.
        candles=[dict(x) for x in self.rows]
        candles[self.cfg.train_bars]['open']=90000.
        observed=[]
        original=Account.open
        def tracked(acc,side,bid,ask,ts):
            observed.append((bid,ask,ts))
            return original(acc,side,bid,ask,ts)
        with patch.object(Account,'open',tracked):
            rollout(OpenPolicy(),candles,self.cfg,train=False)
        self.assertTrue(observed)
        self.assertAlmostEqual(observed[0][1],quote_from_close(90000,self.cfg.hist_spread_bps)[1])
        self.assertEqual(observed[0][2],candles[self.cfg.train_bars]['ts'])

    def test_synthetic_label(self):
        q=DemoMarket(self.cfg).quote()
        self.assertEqual(q['source'],'SINTETICO_DEMO')

class TestStorage(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.p=patch('config.DATA',Path(self.temp.name))
        self.p.start()
        self.cfg=replace(Config(mode='demo'),candidates_per_round=1,train_episodes=1,ppo_epochs=1)
        self.db=Storage(self.cfg)
    def tearDown(self):
        self.db.close()
        self.p.stop()
        self.temp.cleanup()
    def candidate(self,approved=True,val_pnl=2,curve=None):
        arr=DemoMarket(self.cfg).latest_candles()
        rid,_=self.db.round_start(23,arr)
        m=dict(pnl=val_pnl,drawdown=.05,trades=9,score=val_pnl-1)
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(123))
        id=self.db.add_model(rid,2,None,p,m,m,approved,np.asarray(curve if curve is not None else [1.,2.,0.,-1.]),arr[-1]['ts'])
        self.db.round_finish(rid,1,int(approved),0)
        return id
    def test_archive_all_and_promote(self):
        yes=self.candidate()
        no=self.candidate(False)
        self.assertEqual(len(self.db.recent('models')),2)
        self.assertIn(yes,self.db.select_league())
        self.assertEqual(self.db.model(no)['status'],'rejected')
    def test_reopen_keep_weights(self):
        mid=self.candidate()
        blob=self.db.model(mid)['weights']
        self.db.close()
        self.db=Storage(self.cfg)
        self.assertEqual(blob,self.db.model(mid)['weights'])
    def test_position_persistence(self):
        mid=self.candidate()
        self.db.select_league()
        model=self.db.model(mid)
        acc=self.db.account(model)
        self.db.attach_account(mid,acc)
        acc.action(1,100,100,300000)
        self.db.persist_account(model,acc,100,100,300000)
        self.assertEqual(self.db.open_count(mid),1)
        m=self.db.model(mid)
        acc=self.db.account(m)
        self.db.attach_account(mid,acc)
        acc.action(3,102,102,600000)
        self.db.persist_account(m,acc,102,102,600000)
        self.assertEqual(self.db.open_count(mid),0)
        self.assertEqual(len(self.db.recent('trades')),1)
    def test_immutable_dataset_per_window(self):
        arr=DemoMarket(self.cfg).latest_candles()
        rid,reused=self.db.round_start(6,arr)
        rid2,reused2=self.db.round_start(7,arr)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM datasets').fetchone()['n'],1)
        ids=[r['dataset_id'] for r in self.db.db.execute('SELECT dataset_id FROM rounds ORDER BY id')]
        self.assertEqual(ids[0],ids[1])

    def test_decisions_are_auditable(self):
        mid=self.candidate()
        self.db.select_league()
        observation=np.arange(self.cfg.input_dim,dtype=float)
        self.db.decision(mid,300000,1,'ABRIR_LONG',100,101,99.98,[.1,.6,.1,.1,.05,.05],
                         [True]*6,observation)
        row=self.db.db.execute('SELECT * FROM decisions WHERE model_id=?',(mid,)).fetchone()
        self.assertEqual(row['action_name'],'ABRIR_LONG')
        self.assertEqual(len(__import__('zlib').decompress(row['observation'])),4*self.cfg.input_dim)

    def test_global_kill_persistent(self):
        self.db.set_meta('kill_switch','1')
        self.db.close()
        self.db=Storage(self.cfg)
        self.assertEqual(self.db.get_meta('kill_switch'),'1')
    def test_selection_limit(self):
        self.db.cfg=replace(self.cfg,max_active=1)
        self.candidate(True,3)
        self.candidate(True,2)
        selected=self.db.select_league()
        self.assertEqual(len(selected),1)
        self.assertEqual(len(self.db.active()),1)

if __name__=='__main__':unittest.main()
