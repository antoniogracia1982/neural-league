"""Regresiones de rotación bidireccional, decisión contrafactual y etiquetas."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from config import Config
from market import BAR_MS
from storage_v5 import StorageV5
from manager import PortfolioManager,FEATURES
from neural import Policy
from processes import execute_model
import counterfactual as cf


class V52(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.patch=patch('config.DATA',Path(self.tmp.name));self.patch.start()
        self.cfg=replace(Config(mode='demo'),history_bars=80,train_bars=40,max_active=1,max_shadow=2,
                         manager_horizon_bars=2,min_shadow_bars=2,manager_min_tenure_bars=2,max_corr=1.)
        self.db=StorageV5(self.cfg)
        self.bars=[dict(ts=1_800_000_000_000+i*BAR_MS,open=100.,high=101.,low=99.,close=100.,volume=100.) for i in range(80)]
        self.bar=self.bars[-1]['ts'];self.db.publish_market(self.bars,'TEST');self.db.set_meta('last_processed_candle',self.bar)
        self.rid,_=self.db.round_start(1,self.bars)
    def tearDown(self):self.db.close();self.patch.stop();self.tmp.cleanup()
    def model(self,action=0):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(1))
        for v in p.p.values():v.fill(0)
        p.p['bp'][action]=10.
        m=dict(pnl=1.,drawdown=.01,trades=8,score=1.)
        return self.db.add_model(self.rid,1,None,p,m,m,True,np.arange(40),self.bar)
    def quote(self,price=100.,bar=None):return dict(bid=price,ask=price,ts=(self.bar if bar is None else bar)+BAR_MS,source='TEST')
    def tick(self,i,price):
        t=self.bar+i*BAR_MS;data=self.bars+[dict(ts=self.bar+j*BAR_MS,open=price,high=price,low=price,close=price,volume=100.) for j in range(1,i+1)]
        return cf.advance(self.db,self.quote(price,t),t,data)
    def state(self,mid):return self.db.model(mid)['status']
    def branch(self,kind='swap'):
        return self.db.db.execute('SELECT * FROM counterfactuals WHERE kind=? ORDER BY id DESC LIMIT 1',(kind,)).fetchone()
    def test_full_shadow_rotates_and_old_model_can_return(self):
        x,y,z,top=[self.model() for _ in range(4)]
        self.db.promote(top);self.db.add_shadow(x);self.db.add_shadow(y)
        self.assertFalse(self.db.add_shadow(z))
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=3 WHERE model_id IN (?,?)',(x,y))
        mgr=PortfolioManager(self.db);mgr.evaluate()
        cmd=self.db.db.execute("SELECT * FROM manager_requests WHERE action='REPLACE_SHADOW'").fetchone()
        self.assertIsNotNone(cmd);self.assertEqual(cmd['peer_id'],z)
        self.assertEqual(self.db.apply_manager(100,100,self.bar),1)
        loser=cmd['model_id'];self.assertEqual(self.state(loser),'qualified');self.assertEqual(self.state(z),'shadow')
        self.assertEqual(len(self.db.shadow_models()),2);self.assertAlmostEqual(self.db.total_equity(),5000.)
        self.assertIsNotNone(self.branch('shadow_swap'))
        # La antigua candidata puede volver a ser elegible, sin borrar su cuenta.
        self.db.set_meta('last_processed_candle',self.bar+3*BAR_MS)
        self.assertTrue(self.db.enqueue_pair(z,loser,'REPLACE_SHADOW',self.bar+3*BAR_MS))
        self.assertEqual(self.db.apply_manager(100,100,self.bar+3*BAR_MS),1)
        self.assertEqual(self.state(loser),'shadow');self.assertEqual(self.state(z),'qualified')
        self.assertEqual(self.db.db.execute('SELECT observed_bars FROM shadow_accounts WHERE model_id=?',(loser,)).fetchone()[0],3)
    def test_top_swap_closes_ledger_and_moves_outgoing_to_shadow(self):
        a,b,c=[self.model() for _ in range(3)]
        self.db.promote(a);self.db.add_shadow(b);self.db.add_shadow(c)
        acc=self.db.account(self.db.model(a));self.db.attach_account(a,acc);acc.open('LONG',100,100,self.bar)
        self.db.persist_account(self.db.model(a),acc,100,100,self.bar,0)
        expected=self.db.global_components(110,110)['equity']
        self.assertTrue(self.db.enqueue_pair(a,b,'REPLACE_TOP',self.bar,'[1]',.1,'TEST'))
        self.assertEqual(self.db.apply_manager(110,110,self.bar),1)
        self.assertEqual(self.state(a),'shadow');self.assertEqual(self.state(b),'active');self.assertEqual(len(self.db.shadow_models()),2)
        self.assertAlmostEqual(self.db.total_equity(),expected)
        self.assertEqual(self.db.open_count(a),0)
        r=self.branch();self.assertEqual(len(cf.unpack(r['keep_state']).positions),1)
        self.assertEqual(len(cf.unpack(r['replace_state']).positions),0)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM portfolio_events').fetchone()[0],1)
        self.tick(1,120);self.assertEqual(self.branch()['state'],'pending')
        self.tick(2,130);r=self.branch();self.assertEqual(r['state'],'resolved');self.assertLess(r['advantage'],0)
        self.assertAlmostEqual(self.db.total_equity(),expected) # branches never move ledger
        prior=r['advantage'];self.tick(3,200);self.assertEqual(self.branch()['advantage'],prior)
    def test_atomic_rollback_if_promotion_fails(self):
        a,b=self.model(),self.model();self.db.promote(a);self.db.add_shadow(b)
        acc=self.db.account(self.db.model(a));self.db.attach_account(a,acc);acc.open('LONG',100,100,self.bar)
        self.db.persist_account(self.db.model(a),acc,100,100,self.bar,0)
        self.db.enqueue_pair(a,b,'REPLACE_TOP',self.bar)
        with patch.object(self.db,'promote',return_value=False):self.assertEqual(self.db.apply_manager(110,110,self.bar),0)
        self.assertEqual(self.state(a),'active');self.assertEqual(self.state(b),'shadow');self.assertEqual(self.db.open_count(a),1)
        self.assertIsNone(self.branch());self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM trades').fetchone()[0],0)
    def test_sample_continues_after_exit_top_and_resolves_exact_horizon(self):
        a=self.model(0);self.db.promote(a)
        acc=self.db.account(self.db.model(a));self.db.attach_account(a,acc);acc.open('LONG',100,100,self.bar)
        self.db.persist_account(self.db.model(a),acc,100,100,self.bar,1)
        cf.snapshot(self.db,a,'top',self.bar,acc,100,100)
        mgr=PortfolioManager(self.db);mgr._sample(self.db.model(a),np.zeros(len(FEATURES)),self.bar)
        self.db.demote(a,100,100,self.bar);self.db.add_shadow(a)
        self.tick(1,110)
        self.assertIsNone(self.db.db.execute('SELECT learned_reward FROM manager_samples').fetchone()[0])
        self.tick(2,120)
        s=self.db.db.execute('SELECT * FROM manager_samples').fetchone();self.assertEqual(s['resolution'],'RAMA_CONTINUA');self.assertGreater(s['learned_reward'],2.9)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM trades').fetchone()[0],1)
    def test_gap_never_fills_or_fabricates_label(self):
        a=self.model();self.db.promote(a)
        execute_model(self.db,self.db.model(a),self.bars,self.quote(),self.bar,'top')
        PortfolioManager(self.db)._sample(self.db.model(a),np.zeros(len(FEATURES)),self.bar)
        self.tick(3,130);s=self.db.db.execute('SELECT * FROM manager_samples').fetchone()
        self.assertIsNone(s['learned_reward']);self.assertEqual(s['resolution'],'SIN_CONTINUIDAD_DE_VELAS')
        self.assertEqual(self.branch('sample')['state'],'censored')
        self.assertEqual(PortfolioManager(self.db)._fit()[2],0)
    def test_legacy_overdue_does_not_use_later_reentry(self):
        a=self.model();self.db.promote(a)
        self.db.db.execute('INSERT INTO manager_samples(model_id,created_ms,start_ts,due_ts,venue,start_equity,features) VALUES(?,?,?,?,?,?,?)',(a,0,self.bar,self.bar+2*BAR_MS,'top',100,'[1]'))
        self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(a,self.bar+3*BAR_MS,120))
        mgr=PortfolioManager(self.db);self.assertEqual(mgr._resolve_samples(self.bar+3*BAR_MS),0)
        s=self.db.db.execute('SELECT * FROM manager_samples').fetchone();self.assertEqual(s['resolution'],'LEGADO_SIN_TRAYECTORIA');self.assertIsNone(s['learned_reward']);self.assertIsNotNone(s['resolved_ms'])
    def test_keep_trial_no_membership_and_no_mutation(self):
        a,b=self.model(),self.model(1);self.db.promote(a);self.db.add_shadow(b)
        self.db.enqueue_pair(a,b,'OBSERVE_TOP',self.bar,'[1]',-.1,'TEST')
        self.assertEqual(self.db.apply_manager(100,100,self.bar),1);self.assertEqual(self.branch()['decision'],'KEEP')
        self.assertEqual(self.state(a),'active');self.assertEqual(self.state(b),'shadow')
        self.tick(1,100);self.tick(2,120);self.assertGreater(self.branch()['advantage'],0)
        self.assertAlmostEqual(self.db.total_equity(),5000.)
        self.assertFalse(self.db.enqueue_pair(a,b,'REPLACE_TOP',self.bar))
    def test_predictor_actually_fits_advantage(self):
        a,b=self.model(),self.model();self.db.promote(a);self.db.add_shadow(b)
        for i in range(12):
            cf.start_swap(self.db,self.db.model(a),self.db.model(b),self.bar+i*BAR_MS,100,100,'[1,1]',0.)
        self.db.db.execute("UPDATE counterfactuals SET state='resolved',advantage=2,resolved_ms=1")
        w,n,t=cf.fit_swaps(self.db,2);self.assertEqual((n,t),(12,12));self.assertGreater(float(w.sum()),1.)
    def test_stale_pair_and_risk_paused_never_admit(self):
        a,b=self.model(),self.model();self.db.promote(a);self.db.add_shadow(b)
        self.db.enqueue_pair(a,b,'REPLACE_TOP',self.bar)
        self.db.set_meta('last_processed_candle',self.bar+BAR_MS)
        self.assertEqual(self.db.apply_manager(100,100,self.bar+BAR_MS),0)
        self.db.db.execute("UPDATE models SET status='paused' WHERE id=?",(b,))
        self.assertFalse(self.db.add_shadow(b));self.assertFalse(self.db.promote(b))
        self.assertEqual(self.state(a),'active')

if __name__=='__main__':unittest.main()
