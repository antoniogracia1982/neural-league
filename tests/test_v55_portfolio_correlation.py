"""Regresiones V5.5: ventanas firmadas, nueve segmentos por timestamp y cartera marginal."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient

from config import Config
from market import DemoMarket, BAR_MS
from neural import Policy
from storage_v5 import StorageV5
from correlation_v502 import CorrelationEngine
from manager import PortfolioManager
from app import app


class V55PortfolioCorrelation(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.patch=patch('config.DATA',Path(self.tmp.name));self.patch.start()
        self.cfg=replace(Config(mode='demo'),correlation_recent_bars=288,
                         correlation_structural_bars=2000,
                         correlation_min_recent=30,
                         correlation_min_structural=100,
                         correlation_min_robust=100,
                         portfolio_min_common_bars=24,
                         portfolio_min_coverage=.80)
        self.db=StorageV5(self.cfg)
        self.bars=DemoMarket(self.cfg).latest_candles()
        self.rid,_=self.db.round_start(991,self.bars)
        self.db.publish_market(self.bars,'TEST')
        self.base=int(self.bars[-1]['ts'])
        self.db.set_meta('last_processed_candle',self.base)

    def tearDown(self):
        self.db.close();self.patch.stop();self.tmp.cleanup()

    def make_model(self, curve=None, round_id=None):
        policy=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(71))
        stats=dict(pnl=2.,drawdown=.01,trades=20,score=2.)
        if curve is None:curve=np.linspace(.001,.002,2000)
        return self.db.add_model(round_id or self.rid,77,None,policy,stats,stats,True,
                                 np.asarray(curve,dtype=float),self.base)

    def test_paper_uses_independent_288_and_2000_signed_windows(self):
        a=self.make_model();b=self.make_model()
        self.db.promote(a);self.db.promote(b)
        rng=np.random.default_rng(123)
        x=rng.normal(0,.02,2000)
        y=x.copy();y[:1712]=-x[:1712]
        eq_a=eq_b=100.
        first=self.base-2000*BAR_MS
        self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(a,first,eq_a))
        self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(b,first,eq_b))
        for i in range(2000):
            eq_a+=float(x[i]);eq_b+=float(y[i])
            ts=first+(i+1)*BAR_MS
            self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(a,ts,eq_a))
            self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(b,ts,eq_b))
        pair=CorrelationEngine(self.db).pair(a,b)
        self.assertEqual(pair['source'],'PAPER')
        self.assertAlmostEqual(pair['recent']['pearson'],1.,places=5)
        self.assertLess(pair['structural']['pearson'],.5)
        self.assertEqual(pair['recent']['observations'],288)
        self.assertEqual(pair['structural']['observations'],2000)

    def test_signed_anticorrelation_and_loss_overlap_are_preserved(self):
        a=self.make_model();b=self.make_model()
        self.db.promote(a);self.db.promote(b)
        rng=np.random.default_rng(44);x=rng.normal(0,.02,80);y=-x
        ea=eb=100.;first=self.base-80*BAR_MS
        for i in range(80):
            ea+=float(x[i]);eb+=float(y[i]);ts=first+(i+1)*BAR_MS
            self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(a,ts,ea))
            self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(b,ts,eb))
        pair=CorrelationEngine(self.db).pair(a,b)
        self.assertAlmostEqual(pair['pearson'],-1.,places=5)
        self.assertEqual(pair['similarity'],0.)
        self.assertGreaterEqual(pair['loss_overlap'],0.)
        self.assertLessEqual(pair['loss_overlap'],1.)

    def test_robustness_nine_segments_are_aligned_by_market_timestamp(self):
        a=self.make_model();b=self.make_model()
        rng=np.random.default_rng(5)
        x=rng.normal(.001,.01,18000)
        y=x+rng.normal(0,.00001,18000)
        segments=[]
        for i in range(9):
            start=(self.base-(200000*BAR_MS)+(i*2500*BAR_MS)) if i<8 else (self.base-2000*BAR_MS)
            segments.append(dict(index=i+1,start_ts=start,end_ts=start+1999*BAR_MS,
                                 bars=2000,pnl=float(np.sum(x[i*2000:(i+1)*2000])),
                                 drawdown=.01,trades=20,kind='OOS_RECIENTE' if i==8 else 'HISTORICO_ALEATORIO'))
        metrics=dict(pnl=float(x.sum()),drawdown=.02,trades=180,score=float(x.sum()))
        curve=self.cfg.strategy_capital+np.cumsum(x)
        self.db.save_robustness(a,[self.bars[0],self.bars[-1]],1,metrics,metrics,True,segments,curve)
        curve_b=self.cfg.strategy_capital+np.cumsum(y)
        self.db.save_robustness(b,[self.bars[0],self.bars[-1]],1,metrics,metrics,True,segments,curve_b)
        self.db.promote(a);self.db.promote(b)
        first=self.base-2000*BAR_MS
        ea=eb=100.
        self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(a,first-BAR_MS,ea))
        self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(b,first-BAR_MS,eb))
        for i in range(2000):
            ea+=float(x[-2000+i]);eb+=float(y[-2000+i]);ts=first+i*BAR_MS
            self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(a,ts,ea))
            self.db.db.execute('INSERT INTO observations VALUES(?,?,?)',(b,ts,eb))
        engine=CorrelationEngine(self.db)
        pair=engine.pair(a,b)
        self.assertEqual(pair['source'],'PAPER')
        self.assertIsNotNone(pair['robustness'])
        self.assertEqual(pair['robustness']['observations'],18000)
        self.assertGreater(pair['robustness']['pearson'],.999)
        self.assertEqual(pair['recent']['observations'],288)
        self.assertEqual(pair['structural']['observations'],2000)
        saved=self.db.db.execute('SELECT COUNT(*) n FROM robustness_segments WHERE model_id=? AND returns_blob IS NOT NULL',(a,)).fetchone()['n']
        self.assertEqual(saved,9)

    def test_portfolio_swap_compares_same_timestamp_returns_and_audits(self):
        loser=self.make_model();other=self.make_model();candidate=self.make_model()
        self.db.promote(loser);self.db.promote(other);self.db.add_shadow(candidate)
        self.db.db.execute('UPDATE shadow_accounts SET observed_bars=40,closed=5,equity=104 WHERE model_id=?',(candidate,))
        ids=[loser,other]
        first=self.base
        self.db.db.execute('UPDATE top_memberships SET entry_bar=? WHERE model_id IN (?,?)',(first,loser,other))
        self.db.db.execute('UPDATE shadow_memberships SET entry_bar=? WHERE model_id=?',(first,candidate))
        eqs={loser:100.,other:100.,candidate:100.}
        maps={loser:{},other:{}}
        for i in range(40):
            ts=first+(i+1)*BAR_MS
            inc={loser:-.10,other:.02,candidate:.10}
            for mid in (loser,other,candidate):
                eqs[mid]+=inc[mid]
                table='observations' if mid in ids else 'shadow_observations'
                self.db.db.execute(f'INSERT INTO {table} VALUES(?,?,?)',(mid,ts,eqs[mid]))
                if mid in ids:maps[mid][ts]=inc[mid]
        self.db.db.execute('INSERT INTO global_equity(candle_ts,equity,active,positions,realized_balance,open_pnl) VALUES(?,?,?,?,?,?)',
                           (first,5000.,2,0,5000.,0.))
        active_sum={};coverage={}
        for series in maps.values():
            for ts,value in series.items():
                active_sum[ts]=active_sum.get(ts,0.)+value
                coverage[ts]=coverage.get(ts,0)+1
        manager=PortfolioManager(self.db)
        manager.corr=CorrelationEngine(self.db)
        result=manager._portfolio_swap_metrics(loser,candidate,maps,active_sum,coverage)
        self.assertTrue(result['available'])
        self.assertGreater(result['delta_net'],0.)
        manager._record_portfolio_decision(self.base,loser,candidate,.5,.2,.1,
            manager._candidate_evidence(candidate),result,manager.corr.against(candidate,[other]),
            'TEST','TEST_MARGINAL')
        row=self.db.db.execute('SELECT * FROM manager_portfolio_decisions').fetchone()
        self.assertEqual(row['incumbent_id'],loser)
        self.assertEqual(row['candidate_id'],candidate)
        self.assertGreater(row['portfolio_delta_net'],0.)

    def test_v55_schema_migrations_are_idempotent(self):
        cols={r['name'] for r in self.db.db.execute('PRAGMA table_info(robustness_segments)')}
        top_cols={r['name'] for r in self.db.db.execute('PRAGMA table_info(top_memberships)')}
        self.assertIn('returns_blob',cols)
        self.assertIn('entry_bar',top_cols)
        self.assertIsNotNone(self.db.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='manager_portfolio_decisions'").fetchone())
        self.db.close()
        self.db=StorageV5(self.cfg)
        cols2={r['name'] for r in self.db.db.execute('PRAGMA table_info(robustness_segments)')}
        top_cols2={r['name'] for r in self.db.db.execute('PRAGMA table_info(top_memberships)')}
        self.assertIn('returns_blob',cols2)
        self.assertIn('entry_bar',top_cols2)

    def test_api_config_and_portfolio_decisions_pagination(self):
        client=TestClient(app)
        config=client.get('/api/config',params={'mode':'demo'})
        self.assertEqual(config.status_code,200)
        self.assertEqual(config.json()['version'],'1.0.0')
        self.assertEqual(config.json()['correlation_recent_bars'],288)
        a=self.make_model();b=self.make_model()
        manager=PortfolioManager(self.db);manager.corr=CorrelationEngine(self.db)
        manager._record_portfolio_decision(self.base,a,b,.4,.2,.1,
            manager._candidate_evidence(b),{},manager.corr.against(b,[a]),
            'TEST','PAGINACION')
        page=client.get('/api/list/manager_portfolio_decisions',params={'mode':'demo','limit':25,'offset':0})
        self.assertEqual(page.status_code,200,page.text[:500])
        self.assertEqual(page.json()['total'],1)
        export=client.get('/api/export/manager_portfolio_decisions',params={'mode':'demo'})
        self.assertEqual(export.status_code,200)
        self.assertIn(b'candidate_id',export.content)

    def test_correlation_api_returns_top_shadow_and_exposure(self):
        a=self.make_model();b=self.make_model()
        self.db.promote(a);self.db.add_shadow(b)
        client=TestClient(app)
        response=client.get('/api/correlation',params={'mode':'demo'})
        self.assertEqual(response.status_code,200,response.text[:500])
        payload=response.json()
        self.assertEqual(len(payload['top']['ids']),1)
        self.assertEqual(len(payload['shadow']['ids']),1)
        self.assertIn('directional_imbalance',payload['portfolio'])
        self.assertEqual(payload['top']['windows']['recent_bars'],288)


if __name__=='__main__':unittest.main()
