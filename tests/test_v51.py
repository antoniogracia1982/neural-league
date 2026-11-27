"""Pruebas V5.1: cache causal, archivo reversible, rotación, correlación incremental y libro mayor."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from config import Config
from neural import Policy,rollout,precompute_market_observations,market_observation
from market import BAR_MS
from storage_v5 import StorageV5
from correlation_v502 import CorrelationEngine


class TestsV51(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.patcher=patch('config.DATA',Path(self.tmp.name));self.patcher.start()
        self.cfg=replace(Config(mode='demo'),history_bars=160,train_bars=80,
                         candidates_per_round=1,train_episodes=1,ppo_epochs=1)
        self.db=StorageV5(self.cfg)
        self.bars=[];price=100.
        for i in range(160):
            nxt=price*(1+0.001*np.sin(i/3));ts=1000000+i*BAR_MS
            self.bars.append(dict(ts=ts,open=price,high=max(price,nxt)*1.001,
                                  low=min(price,nxt)*.999,close=nxt,volume=100+i))
            price=nxt
        self.rid,_=self.db.round_start(5,self.bars)
        self.met=dict(pnl=0.8,drawdown=.01,trades=12,score=0.8)

    def tearDown(self):
        self.db.close();self.patcher.stop();self.tmp.cleanup()

    def model(self,accepted=True,history=None):
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(15))
        return self.db.add_model(self.rid,5,None,p,self.met,self.met,accepted,
                                 np.sin(np.arange(70)/7),self.bars[-1]['ts'],
                                 oos_history=history)

    def test_cache_does_not_use_future_and_matches_rollout(self):
        cache=precompute_market_observations(self.bars,self.cfg.window)
        self.assertEqual(cache.shape,(160,80))
        changed=[dict(x) for x in self.bars]
        changed[-1]['close']*=1.25
        changed_cache=precompute_market_observations(changed,self.cfg.window)
        np.testing.assert_array_equal(cache[:-1],changed_cache[:-1])
        policy=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(888))
        a=rollout(policy,self.bars,self.cfg,train=False)
        b=rollout(policy,self.bars,self.cfg,train=False,market_cache=cache)
        self.assertEqual(a[0]['trades'],b[0]['trades'])
        self.assertAlmostEqual(a[0]['pnl'],b[0]['pnl'],places=9)
        np.testing.assert_allclose(a[2],b[2],rtol=0,atol=1e-11)

    def test_archive_inspector_rejected_weights_and_historical(self):
        trade=dict(side='LONG',entry_ts=1,exit_ts=2,entry=100.,exit=105.,qty=.15,
                   notional=15.,entry_fee=.01,entry_penalty=.01,exit_fee=.01,
                   exit_penalty=.01,gross=.8,net=.8,reason='TEST',
                   equity_after_close=100.8,realized_equity=100.8)
        mid=self.model(accepted=False,history=[trade])
        original=self.db.model(mid)['weights']
        before=self.db.total_equity()
        result=self.db.compact_archive(10,10,10)
        self.assertEqual(result['trades'],1)
        self.assertEqual(result['models'],1)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM archive.model_records').fetchone()['n'],1)
        self.assertEqual(self.db.model(mid)['weights'],b'')
        self.assertEqual(self.db.archived_weights(mid)[0],original)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM historical_trades').fetchone()['n'],0)
        curve=self.db.trade_equity(mid,'oos')
        self.assertEqual(curve['closed'],1)
        self.assertAlmostEqual(curve['total_net'],.8)
        self.assertEqual(curve['replay_source'],'ARCHIVO_SQLITE_ZLIB')
        self.assertEqual(before,self.db.total_equity())
        self.db.close();self.db=StorageV5(self.cfg)
        self.assertEqual(self.db.trade_equity(mid,'oos')['closed'],1)
        self.assertEqual(before,self.db.total_equity())

    def test_archive_old_dataset_can_replay(self):
        first=self.model(accepted=False)
        for i in range(2):
            shifted=[dict(x,ts=x['ts']+(i+1)*BAR_MS) for x in self.bars]
            self.db.round_start(7+i,shifted)
        self.db.compact_archive(2,2,10)
        row=self.db.db.execute('SELECT closed_candles FROM datasets ORDER BY id LIMIT 1').fetchone()
        self.assertEqual(row['closed_candles'],b'')
        self.assertEqual(len(self.db.archived_dataset(1))>0,True)
        self.assertIsNotNone(self.db.ensure_historical_trades(first,'train'))

    def test_rotation_old_models_not_displaced_by_new(self):
        ids=[self.model() for _ in range(11)]
        self.db.sync_candidate_pool()
        t=self.bars[-1]['ts']
        batch=self.db.candidate_batch(t,4)
        self.assertEqual([m['id'] for m in batch],ids[:4])
        for m in batch:self.db.candidate_review(m['id'],t,.4,decision='EN_SEGUIMIENTO')
        following=self.db.candidate_batch(t,4)
        self.assertEqual([m['id'] for m in following],ids[4:8])
        self.assertEqual(self.db.promising_page(5,0)['total'],11)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) n FROM candidate_reviews').fetchone()['n'],4)
        self.assertEqual(self.db.candidate_batch(t+BAR_MS,4)[0]['id'],ids[4])

    def test_corr_updates_only_new_candle_and_is_auditable(self):
        a=self.model();b=self.model()
        self.db.promote(a);self.db.promote(b)
        t=self.bars[-1]['ts']
        for i in range(31):
            ts=t+i*BAR_MS
            x=np.sin(i/4)
            for mid,scale in ((a,1.),(b,1.)):
                self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',
                                   (mid,ts,100+scale*x))
            self.db.update_paper_correlations(ts)
            self.db.update_paper_correlations(ts) # no duplicados
        r=self.db.db.execute('SELECT * FROM paper_corr_cache').fetchone()
        self.assertEqual(r['n'],30)
        self.assertEqual(r['last_ts'],t+30*BAR_MS)
        corr=CorrelationEngine(self.db).pair(a,b)
        self.assertEqual(corr['source'],'PAPER')
        self.assertAlmostEqual(corr['pearson'],1.,places=6)
        self.assertAlmostEqual(self.db.total_equity(),self.cfg.global_capital)

    def test_no_replacement_without_new_candle_permission(self):
        from manager import PortfolioManager,FEATURES
        active=[self.model() for _ in range(20)]
        for mid in active:
            self.db.promote(mid)
        self.db.db.execute("UPDATE models SET observed_bars=15,equity=98,peak=100 WHERE status='active'")
        candidate=self.model();self.db.add_shadow(candidate)
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=24,closed=4,equity=105,peak=105 WHERE model_id=?',(candidate,))
        self.db.publish_market(self.bars,'DEMO_SINTETICO')
        mgr=PortfolioManager(self.db)
        weights=np.zeros(len(FEATURES));weights[4]=2.
        mgr._fit=lambda:(weights,np.eye(len(FEATURES)),40,'MODELO_APRENDIDO')
        mgr._sample=lambda *args,**kwargs:None
        neutral=dict(max_similarity=None,mean_similarity=None,most_similar=None,
                     source=None,observations=0,comparable=0,compared=20)
        with patch('correlation_v502.CorrelationEngine.against',return_value=neutral):
            mgr.evaluate(allow_replacements=False)
            self.assertEqual(self.db.db.execute("SELECT COUNT(*) n FROM manager_requests WHERE action='REPLACE_TOP'").fetchone()['n'],0)
            mgr.evaluate(allow_replacements=True)
        self.assertEqual(self.db.db.execute("SELECT COUNT(*) n FROM manager_requests WHERE action='REPLACE_TOP'").fetchone()['n'],1)

    def test_archived_export_has_no_duplicates(self):
        t=dict(side='SHORT',entry_ts=1,exit_ts=2,entry=100.,exit=98.,qty=.15,
               notional=15.,entry_fee=.01,entry_penalty=.01,exit_fee=.01,
               exit_penalty=.01,gross=.8,net=.8,reason='TEST',
               equity_after_close=100.8,realized_equity=100.8)
        mid=self.model(False,[t])
        self.db.compact_archive(10,10,5)
        exported=list(self.db.iter_all_historical_trades())
        self.assertEqual(len(exported),1)
        self.assertEqual(exported[0]['model_id'],mid)

    def test_membership_uses_current_tenure(self):
        a=self.model();self.db.promote(a)
        self.db.db.execute('UPDATE models SET observed_bars=18 WHERE id=?',(a,))
        self.db.demote(a,100,100,self.bars[-1]['ts'])
        self.db.promote(a)
        self.assertEqual(self.db.db.execute('SELECT entry_bars FROM top_memberships WHERE model_id=?',
                                            (a,)).fetchone()['entry_bars'],18)
        self.assertAlmostEqual(self.db.total_equity(),5000)

if __name__=='__main__':unittest.main()
