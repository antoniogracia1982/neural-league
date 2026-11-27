"""Regresiones de reconexión y diversificación de ensayos TOP V5.2.1."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import test_v52 as old
from processes import transient_market_error,resume_counterfactuals
from manager import PortfolioManager
import counterfactual as cf
from market import BAR_MS


class Resilience(unittest.TestCase):
    setUp=old.V52.setUp
    tearDown=old.V52.tearDown
    model=old.V52.model
    quote=old.V52.quote
    tick=old.V52.tick
    state=old.V52.state
    branch=old.V52.branch
    def test_transient_timeout_keeps_sample_pending_and_next_bars_resolve(self):
        mid=self.model()
        self.db.promote(mid)
        acc=self.db.account(self.db.model(mid))
        cf.snapshot(self.db,mid,'top',self.bar,acc,100.,100.)
        # Crear una fila manager_samples real para mantener FK y auditar recompensa.
        cur=self.db.db.execute('''INSERT INTO manager_samples
            (model_id,created_ms,start_ts,due_ts,venue,start_equity,features)
            VALUES(?,?,?,?,?,?,?)''',(mid,1,self.bar,self.bar+2*BAR_MS,'top',100.,'[1]'))
        self.assertTrue(cf.start_sample(self.db,cur.lastrowid,mid,'top',self.bar,self.bar+2*BAR_MS))
        with patch('processes.log'),patch('processes.state'):
            transient_market_error(self.db,Exception('Binance Read timed out'))
        self.assertEqual(self.branch('sample')['state'],'pending')
        self.tick(1,100.)
        self.tick(2,100.)
        self.assertEqual(self.branch('sample')['state'],'resolved')
        self.assertEqual(self.db.db.execute('SELECT resolution FROM manager_samples WHERE id=?',(cur.lastrowid,)).fetchone()[0],'RAMA_CONTINUA')

    def test_restart_same_closed_bar_retains_branch_but_real_gap_censors(self):
        mid=self.model()
        self.db.promote(mid)
        acc=self.db.account(self.db.model(mid))
        cf.snapshot(self.db,mid,'top',self.bar,acc,100.,100.)
        self.db.db.execute("""INSERT INTO manager_samples(model_id,created_ms,start_ts,due_ts,venue,start_equity,features)
            VALUES(?,?,?,?,?,?,?)""",(mid,1,self.bar,self.bar+2*BAR_MS,'top',100.,'[1]'))
        sid=self.db.db.execute('SELECT MAX(id) FROM manager_samples').fetchone()[0]
        self.assertTrue(cf.start_sample(self.db,sid,mid,'top',self.bar,self.bar+2*BAR_MS))
        resume_counterfactuals(self.db,self.bar,self.bar)
        self.assertEqual(self.branch('sample')['state'],'pending')
        resume_counterfactuals(self.db,self.bar,self.bar+2*BAR_MS)
        self.assertEqual(self.branch('sample')['state'],'censored')
        self.assertIsNone(self.db.db.execute('SELECT learned_reward FROM manager_samples').fetchone()[0])

    def test_no_trades_shadow_still_supports_observation_but_not_real_replacement(self):
        top,candidate=self.model(),self.model()
        self.db.promote(top);self.db.add_shadow(candidate)
        self.db.db.execute('UPDATE models SET observed_bars=3 WHERE id=?',(top,))
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=3,closed=0 WHERE model_id=?',(candidate,))
        mgr=PortfolioManager(self.db)
        mgr.evaluate(allow_replacements=True)
        row=self.db.db.execute("SELECT * FROM manager_requests WHERE action IN ('OBSERVE_TOP','REPLACE_TOP')").fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row['action'],'OBSERVE_TOP')
        self.assertEqual(self.db.apply_manager(100.,100.,self.bar),1)
        self.assertEqual(self.db.model(top)['status'],'active')
        self.assertEqual(self.db.model(candidate)['status'],'shadow')
        self.assertEqual(self.branch('swap')['decision'],'KEEP')

    def test_top_trials_rotate_incumbent_instead_of_repeating_same_one(self):
        self.db.cfg=replace(self.db.cfg,max_active=2)
        a,b,c=self.model(),self.model(),self.model()
        self.db.promote(a);self.db.promote(b);self.db.add_shadow(c)
        self.db.db.execute('UPDATE models SET observed_bars=3 WHERE id IN (?,?)',(a,b))
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=3,closed=0 WHERE model_id=?',(c,))
        mgr=PortfolioManager(self.db)
        mgr.evaluate(allow_replacements=True)
        self.assertEqual(self.db.apply_manager(100.,100.,self.bar),1)
        first=self.branch('swap')['model_id']
        new_bar=self.bar+BAR_MS
        newer=self.bars[1:]+[dict(ts=new_bar,open=100.,high=101.,low=99.,close=100.,volume=100.)]
        self.db.publish_market(newer,'TEST')
        self.db.set_meta('last_processed_candle',new_bar)
        mgr.evaluate(allow_replacements=True)
        self.assertEqual(self.db.apply_manager(100.,100.,new_bar),1)
        second=self.branch('swap')['model_id']
        self.assertNotEqual(first,second)
        self.assertEqual({self.db.model(a)['status'],self.db.model(b)['status'],self.db.model(c)['status']},{'active','shadow'})
