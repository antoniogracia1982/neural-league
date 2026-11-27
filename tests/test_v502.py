"""V5.0.2: admisión OOS sin espera, correlación causal, anti-clones y migración."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from config import Config
from market import DemoMarket, BAR_MS
from neural import Policy
from storage import pack_curve
from storage_v5 import StorageV5
from manager import PortfolioManager, FEATURES
from correlation_v502 import CorrelationEngine


class TestsV502(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.patcher=patch('config.DATA',Path(self.tmp.name))
        self.patcher.start()
        self.cfg=replace(Config(mode='demo'),candidates_per_round=1,train_episodes=1,ppo_epochs=1)
        self.db=StorageV5(self.cfg)
        self.candles=DemoMarket(self.cfg).latest_candles()
        self.rid,_=self.db.round_start(101,self.candles)
        self.db.publish_market(self.candles,'DEMO_SINTETICO')
        self.base=int(self.candles[-1]['ts'])

    def tearDown(self):
        self.db.close();self.patcher.stop();self.tmp.cleanup()

    def model(self,curve,round_id=None):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(101))
        met=dict(pnl=1.1,drawdown=.01,trades=10,score=1.1)
        return self.db.add_model(round_id or self.rid,100,None,p,met,met,True,curve,self.base)

    def test_empty_top_admits_approved_oos_without_shadow(self):
        mid=self.model(np.sin(np.arange(100)/3))
        m=PortfolioManager(self.db);out=m.evaluate()
        self.assertEqual(out['selected'],1)
        request=self.db.db.execute("SELECT * FROM manager_requests WHERE action='ENTER_TOP'").fetchone()
        self.assertEqual(request['model_id'],mid)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM shadow_accounts').fetchone()['n'],0)
        self.assertEqual(self.db.apply_manager(100,100,self.base),1)
        self.assertEqual(self.db.model(mid)['status'],'active')
        self.assertAlmostEqual(self.db.total_equity(),5000)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM selection_correlations').fetchone()['n'],1)

    def test_shadow_one_bar_can_enter_vacant_top(self):
        mid=self.model(np.cos(np.arange(100)/3))
        self.db.add_shadow(mid)
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=1,closed=0 WHERE model_id=?',(mid,))
        out=PortfolioManager(self.db).evaluate()
        self.assertEqual(out['selected'],1)
        self.db.apply_manager(100,100,self.base)
        self.assertEqual(self.db.model(mid)['status'],'active')

    def test_clones_rejected_from_new_top_while_shadow_retained(self):
        curve=np.sin(np.arange(200)/3)+0.2*np.cos(np.arange(200)/11)
        first=self.model(curve);second=self.model(curve)
        mgr=PortfolioManager(self.db);mgr.evaluate()
        cmds=[dict(r) for r in self.db.db.execute('SELECT * FROM manager_requests ORDER BY id')]
        self.assertEqual([r['action'] for r in cmds].count('ENTER_TOP'),1)
        self.assertEqual([r['action'] for r in cmds].count('ADD_SHADOW'),1)
        self.db.apply_manager(100,100,self.base)
        self.assertEqual(len(self.db.active()),1)
        self.assertEqual(len(self.db.shadow_models()),1)
        row=self.db.db.execute('SELECT model_id FROM selection_correlations').fetchone()
        self.assertEqual(row['model_id'],max(first,second) if len(cmds)==0 else
                         next(r['model_id'] for r in cmds if r['action']=='ENTER_TOP'))

    def test_correlation_aligns_oos_by_timestamp_not_tail_length(self):
        seq=np.sin(np.arange(50)/3)+0.3*np.cos(np.arange(50)/9)
        first=self.model(seq)
        shifted=[dict(c,ts=int(c['ts'])+5*BAR_MS) for c in self.candles]
        rid2,_=self.db.round_start(102,shifted)
        second=self.model(seq[5:],rid2)
        c=CorrelationEngine(self.db).pair(first,second)
        self.assertEqual(c['source'],'OOS')
        self.assertIsNone(c['robustness'])  # V5.4 OOS inmediato no se etiqueta como nueve tramos.
        self.assertEqual(c['observations'],45)
        self.assertAlmostEqual(c['pearson'],1.,places=5)
        self.assertAlmostEqual(c['similarity'],1.,places=5)

    def test_anticorrelation_is_zero_redundancy_and_missing_is_null(self):
        seq=np.sin(np.arange(100)/3)
        a=self.model(seq);b=self.model(-seq);c=self.model(np.zeros(100))
        engine=CorrelationEngine(self.db)
        self.assertAlmostEqual(engine.pair(a,b)['pearson'],-1.,places=5)
        self.assertEqual(engine.pair(a,b)['similarity'],0.)
        self.assertIsNone(engine.pair(a,c))
        self.assertIsNone(engine.against(c,[a])['max_similarity'])

    def test_paper_observations_used_only_when_temporally_aligned(self):
        seq=np.sin(np.arange(100)/3)
        a=self.model(seq);b=self.model(-seq)
        self.db.promote(a);self.db.promote(b)
        time0=self.base+BAR_MS
        eq_a=eq_b=100.
        for i in range(40):
            inc=float(np.sin(i/3)+0.2*np.cos(i/9))
            eq_a+=inc;eq_b+=inc
            ts=time0+i*BAR_MS
            self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(a,ts,eq_a))
            if i>=4:self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(b,ts,eq_b))
        p=CorrelationEngine(self.db).pair(a,b)
        self.assertEqual(p['source'],'PAPER')
        self.assertAlmostEqual(p['pearson'],1.,places=4)

    def test_legacy_manager_samples_preserved_but_not_misinterpreted_as_v53(self):
        mid=self.model(np.sin(np.arange(100)/3))
        for i in range(12):
            self.db.db.execute('''INSERT INTO manager_samples
                 (model_id,created_ms,start_ts,due_ts,venue,start_equity,features,learned_reward,resolved_ms)
                 VALUES(?,?,?,?,?,?,?,?,?)''',
                 (mid,100+i,1000+i,2000+i,'shadow',100.,json.dumps([1.]*10),.2+i*.02,5000+i))
        weights,mat,n,mode=PortfolioManager(self.db)._fit()
        self.assertEqual(n,0)  # el viejo vector de 10 factores no es compatible con 30 factores nuevos
        self.assertEqual(len(weights),len(FEATURES))
        self.assertEqual(mode,'EXPLORACION_INICIAL_V55')
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM manager_samples').fetchone()[0],12)

    def test_limit_20_and_persistent_balance_with_diversity(self):
        rng=np.random.default_rng(200)
        ids=[self.model(rng.normal(size=150)) for _ in range(23)]
        manager=PortfolioManager(self.db)
        manager.evaluate();self.db.apply_manager(100,100,self.base)
        self.assertLessEqual(len(self.db.active()),20)
        self.assertGreater(len(self.db.active()),0)
        self.assertAlmostEqual(self.db.total_equity(),5000)
        manager.evaluate();self.db.apply_manager(100,100,self.base)
        self.assertLessEqual(len(self.db.active()),20)
        self.assertAlmostEqual(self.db.total_equity(),5000)


if __name__=='__main__':unittest.main()
