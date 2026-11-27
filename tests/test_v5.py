"""Pruebas de la V5, especialmente invariantes contables y no anticipación."""
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from config import Config
from market import DemoMarket,BinanceMarket,BAR_MS
from neural import Policy
from storage import Storage as OldStorage, utc_ms
from storage_v5 import StorageV5
from manager import PortfolioManager, FEATURES


class V5Accounting(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.patch=patch('config.DATA',Path(self.temp.name))
        self.patch.start()
        self.cfg=replace(Config(mode='demo'),candidates_per_round=1,train_episodes=1,ppo_epochs=1)
        self.db=StorageV5(self.cfg)
        self.candles=DemoMarket(self.cfg).latest_candles()
        self.rid,_=self.db.round_start(123,self.candles)

    def tearDown(self):
        self.db.close();self.patch.stop();self.temp.cleanup()

    def model(self,pnl=1.0):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(10))
        met=dict(pnl=pnl,drawdown=.01,trades=11,score=pnl)
        return self.db.add_model(self.rid,5,None,p,met,met,True,np.arange(40),
                                 self.candles[-1]['ts'])

    def test_windows_4000_and_split(self):
        r=self.db.db.execute('SELECT * FROM rounds WHERE id=?',(self.rid,)).fetchone()
        self.assertEqual(len(self.candles),4000)
        self.assertEqual(r['split_ts'],self.candles[2000]['ts'])

    def test_persistent_global_net_after_two_generations(self):
        first=self.model();self.assertTrue(self.db.promote(first))
        m=self.db.model(first)
        acc=self.db.account(m);self.db.attach_account(first,acc)
        self.assertTrue(acc.open('LONG',100,100,10))
        open_eq=self.db.record_global(11,100,100)
        self.assertLess(open_eq,5000)
        acc.close('LONG',110,110,20,'PRUEBA')
        self.db.persist_account(m,acc,110,110,20,1)
        eq=self.db.record_global(20,110,110)
        self.assertGreater(eq,5000)
        self.assertTrue(self.db.demote(first,110,110,21))
        self.assertAlmostEqual(eq,self.db.total_equity())
        second=self.model();self.assertTrue(self.db.promote(second))
        self.assertAlmostEqual(eq,self.db.total_equity())
        m2=self.db.model(second);a2=self.db.account(m2);self.db.attach_account(second,a2)
        a2.open('LONG',100,100,22)
        a2.close('LONG',90,90,23,'PRUEBA_2')
        self.db.persist_account(m2,a2,90,90,23,1)
        expected=5000+float(self.db.db.execute('SELECT SUM(net) n FROM trades').fetchone()['n'])
        self.assertAlmostEqual(expected,self.db.total_equity(),places=8)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM portfolio_events').fetchone()['n'],2)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM membership_events').fetchone()['n'],3)
        self.db.close();self.db=StorageV5(self.cfg)
        self.assertAlmostEqual(expected,self.db.total_equity(),places=8)
        self.assertAlmostEqual(self.db.overview()['global_realized'],expected,places=8)

    def test_shadow_is_completely_excluded(self):
        mid=self.model()
        self.assertTrue(self.db.add_shadow(mid))
        m=self.db.model(mid);a=self.db.shadow_account(m);self.db.attach_shadow(mid,a)
        a.open('LONG',100,100,12)
        self.assertAlmostEqual(self.db.total_equity(),5000)
        a.close('LONG',120,120,15,'SHADOW_TEST')
        self.db.persist_shadow(mid,a,120,120,15,1)
        self.assertGreater(self.db.trade_equity(mid,'shadow')['total_net'],0)
        self.assertAlmostEqual(self.db.total_equity(),5000)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM trades').fetchone()['n'],0)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM shadow_trades').fetchone()['n'],1)

    def test_shadow_promote_closes_shadow_positions_without_global_pnl(self):
        mid=self.model();self.db.add_shadow(mid)
        m=self.db.model(mid);acc=self.db.shadow_account(m);self.db.attach_shadow(mid,acc)
        acc.open('SHORT',100,100,11)
        self.db.persist_shadow(mid,acc,100,100,11,1)
        self.assertTrue(self.db.promote(mid,bid=105,ask=105,ts=13))
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM shadow_positions').fetchone()['n'],0)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM shadow_trades').fetchone()['n'],1)
        self.assertAlmostEqual(self.db.total_equity(),5000)
        self.assertEqual(self.db.model(mid)['status'],'active')

    def test_no_seventh_position_and_drawdown_20(self):
        mid=self.model();self.db.promote(mid)
        m=self.db.model(mid);a=self.db.account(m);self.db.attach_account(mid,a)
        for i in range(6):self.assertTrue(a.open('LONG',100,100,100+i))
        self.assertFalse(a.open('LONG',100,100,200))
        a.mark(60,60,300)
        self.db.persist_account(m,a,60,60,300,1)
        self.assertTrue(a.stopped)
        self.assertEqual(self.db.model(mid)['status'],'paused')
        self.assertEqual(self.db.open_count(mid),0)
        self.assertAlmostEqual(self.db.total_equity(),5000+float(self.db.db.execute('SELECT SUM(net) n FROM trades').fetchone()['n']))

    def test_pagination_with_many_rows(self):
        for _ in range(53):self.model()
        a=self.db.page('models',limit=25,offset=0)
        b=self.db.page('models',limit=25,offset=25)
        c=self.db.page('models',limit=25,offset=50)
        self.assertEqual((a['total'],len(a['rows']),len(b['rows']),len(c['rows'])),(53,25,25,3))
        self.assertTrue({r['id'] for r in a['rows']}.isdisjoint({r['id'] for r in b['rows']}))
        self.assertEqual(self.db.page('models',limit=20,status='rejected')['total'],0)

    def test_manager_cannot_use_future_results(self):
        mid=self.model();self.db.add_shadow(mid)
        base=self.candles[-1]['ts']
        self.db.publish_market(self.candles,'DEMO_SINTETICO')
        self.db.db.execute('UPDATE shadow_accounts SET closed=2,observed_bars=20,equity=101 WHERE model_id=?',(mid,))
        self.db.db.execute('INSERT INTO shadow_observations VALUES(?,?,?)',(mid,base,101.))
        # Muestra legada: la nueva versión no fabrica snapshots retrospectivos.
        self.db.db.execute('INSERT INTO manager_samples(model_id,created_ms,start_ts,due_ts,venue,start_equity,features) VALUES(?,?,?,?,?,?,?)',(mid,utc_ms(),base,base+12*BAR_MS,'shadow',101.,'[1]'))
        manager=PortfolioManager(self.db)
        r=manager.evaluate()
        self.assertEqual(r['samples'],0)
        trial=self.db.db.execute('SELECT * FROM manager_samples').fetchone()
        self.assertEqual(trial['due_ts'],base+12*BAR_MS)
        self.assertEqual(manager._resolve_samples(base+11*BAR_MS),0)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM manager_samples WHERE resolved_ms IS NOT NULL').fetchone()['n'],0)
        for i in range(1,13):self.db.db.execute('INSERT INTO shadow_observations VALUES(?,?,?)',(mid,base+i*BAR_MS,101.+.9*i/12))
        self.assertEqual(manager._resolve_samples(base+12*BAR_MS),1)
        self.assertGreater(self.db.db.execute('SELECT learned_reward r FROM manager_samples').fetchone()['r'],0)

    def test_queue_member_limit_20(self):
        models=[self.model() for _ in range(23)]
        for mid in models:self.db.enqueue(mid,'ENTER_TOP','PRUEBA')
        self.db.apply_manager(100,100,100)
        self.assertEqual(len(self.db.active()),20)
        self.assertEqual(self.db.db.execute("SELECT COUNT(*) n FROM manager_requests WHERE state='skipped'").fetchone()['n'],3)

    def test_manager_learns_to_replace_even_without_losses_requirement(self):
        mids=[self.model() for _ in range(20)]
        for mid in mids:
            self.assertTrue(self.db.promote(mid))
        self.db.db.execute("UPDATE models SET observed_bars=15,equity=98,peak=100 WHERE status='active'")
        candidate=self.model()
        self.db.add_shadow(candidate)
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=24,closed=4,equity=105,peak=105 WHERE model_id=?',(candidate,))
        self.db.publish_market(self.candles,'DEMO_SINTETICO')
        mgr=PortfolioManager(self.db)
        weights=np.zeros(len(FEATURES));weights[4]=2.0
        mgr._fit=lambda: (weights,np.eye(len(FEATURES)),40,'MODELO_APRENDIDO')
        mgr._sample=lambda *a,**kw:None
        # Este caso prueba relevo estadístico, no la barrera anti-clones.
        with patch('correlation_v502.CorrelationEngine.against',
                   return_value=dict(max_similarity=None,mean_similarity=None,
                                     most_similar=None,source=None,observations=0,
                                     comparable=0,compared=20)):
            mgr.evaluate()
        requests=self.db.db.execute("SELECT action FROM manager_requests WHERE state='pending' ORDER BY id").fetchall()
        self.assertEqual([r['action'] for r in requests],['REPLACE_TOP'])
        self.db.set_meta('last_processed_candle',self.candles[-1]['ts'])
        self.db.apply_manager(100,100,345)
        self.assertEqual(len(self.db.active()),20)
        self.assertEqual(self.db.model(candidate)['status'],'active')
        self.assertAlmostEqual(self.db.total_equity(),5000)

    def test_legacy_trade_imported_into_permanent_ledger(self):
        self.db.close()
        oldcfg=replace(self.cfg,history_bars=2000,train_bars=1000)
        old=OldStorage(oldcfg)
        data=DemoMarket(oldcfg).latest_candles()
        rid,_=old.round_start(321,data)
        policy=Policy(oldcfg.input_dim,oldcfg.hidden,np.random.default_rng(12))
        met=dict(pnl=1.,drawdown=.1,trades=8,score=1.)
        mid=old.add_model(rid,4,None,policy,met,met,True,np.ones(12),data[-1]['ts'])
        old.promote(mid)
        m=old.model(mid);acc=old.account(m);old.attach_account(mid,acc)
        acc.open('LONG',100,100,11);acc.close('LONG',110,110,12,'TEST_ANTERIOR')
        old.persist_account(m,acc,110,110,12,1)
        trade_net=old.db.execute('SELECT SUM(net) n FROM trades').fetchone()['n']
        old.close()
        self.db=StorageV5(self.cfg)
        self.assertAlmostEqual(self.db.total_equity(),5000+trade_net)
        led=self.db.db.execute('SELECT * FROM portfolio_events').fetchone()
        self.assertIsNotNone(led)
        self.assertEqual(led['event'],'TOP_TRADE_IMPORTADO_V4')
        self.assertAlmostEqual(led['balance_after'],5000+trade_net)

    def test_dataset_old_2000_migration_no_loss(self):
        # Base 4.1 antigua compatible con tamaño 2000 y estructura anterior.
        self.db.close()
        oldcfg=replace(self.cfg,history_bars=2000,train_bars=1000)
        old=OldStorage(oldcfg)
        candles=DemoMarket(oldcfg).latest_candles()
        oldrid,_=old.round_start(321,candles)
        p=Policy(oldcfg.input_dim,oldcfg.hidden,np.random.default_rng(17))
        met=dict(pnl=1.,drawdown=.1,trades=10,score=1.)
        old_id=old.add_model(oldrid,5,None,p,met,met,True,np.ones(10),candles[-1]['ts'])
        old.promote(old_id)
        old.close()
        self.db=StorageV5(self.cfg)
        self.assertEqual(self.db.model(old_id)['status'],'active')
        self.assertEqual(self.db.overview()['global_equity'],5000.)
        self.assertIn('REPLAY_2000_VELAS',self.db.trade_equity(old_id,'oos')['replay_source'])


class BinancePagination(unittest.TestCase):
    def test_4000_closed_without_duplicates(self):
        cfg=replace(Config(mode='demo'),mode='binance')
        feed=BinanceMarket(cfg)
        now=1_850_000_000_000
        from unittest.mock import patch as mockpatch
        fake=[];start=now-4200*BAR_MS
        for i in range(4200):
            t=start+i*BAR_MS
            fake.append([t,'63000','63100','62900','63050','30',t+BAR_MS-1])
        seen=[]
        def get(path,params):
            self.assertLessEqual(params['limit'],1500)
            until=params.get('endTime',now)
            matching=[r for r in fake if r[0]<=until]
            seen.append(params)
            return matching[-params['limit']:]
        feed.get=get
        with mockpatch('market.time.time',return_value=now/1000):
            rows=feed.latest_candles()
        self.assertEqual(len(rows),4000)
        self.assertTrue(len(seen)>=3)
        self.assertEqual(len({r['ts'] for r in rows}),4000)
        self.assertTrue(all(b['ts']-a['ts']==BAR_MS for a,b in zip(rows,rows[1:])))

if __name__=='__main__':unittest.main()
