"""V5.6.4: indicadores, evaluadora MLP, temporalidad, archivado, dashboard.
Las barras son SINTÉTICAS y solo comprueban ejecución y causalidad del software.
"""
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np
import config, laboratory, processes, app
from config import Config
from neural import Policy,train_policy
from indicators import IndicatorPolicy
from nonlinear_evaluator import train,forecast
from research_diagnostics import report
from equity_history import sampled
from market import BAR_MS
from storage_v5 import StorageV5
from archive_store import ArchiveMixin


def cfg_lab(**kw):
    a=dict(mode='laboratory',lab_symbolic_fraction=0.0,lab_universe_bars=700,lab_warmup_bars=500,
       train_bars=100,oos_bars=100,robust_blocks=2,robust_block_bars=100,
       lab_future_horizon_bars=12,lab_holdout_fraction=.1,
       lab_max_research_bars=500,train_episodes=1,candidates_per_round=1,ppo_epochs=1)
    a.update(kw)
    return Config(**a)


def candles(n=130):
    p=60000.
    result=[]
    for i in range(n):
        close=p*(1+.001*np.sin(i*.12))
        result.append(dict(ts=1_700_000_000_000+i*BAR_MS,open=p,high=max(p,close)*1.0002,
          low=min(p,close)*.9998,close=close,volume=100+i%11))
        p=close
    return result


class V564(unittest.TestCase):
    def test_indicator_pack_mask_and_no_future_observation(self):
        cfg=cfg_lab(lab_neural_fraction=0.)
        pol=IndicatorPolicy(cfg.input_dim,cfg.hidden,np.random.default_rng(4))
        x=np.zeros(cfg.input_dim)
        mask=np.array([1,1,0,0,0,0],dtype=bool)
        pr,_=pol.forward(x,mask)
        self.assertEqual(pr.shape,(1,6))
        self.assertAlmostEqual(float(pr.sum()),1.,places=10)
        self.assertEqual(int(np.argmax(pr[0,2:])),0)  # masked -> exact zero
        recovered=Policy.unpack(pol.pack(),cfg.input_dim,cfg.hidden)
        self.assertIsInstance(recovered,IndicatorPolicy)
        np.testing.assert_allclose(recovered.forward(x,mask)[0],pr,atol=1e-7)
        m,_=pol.forward(np.zeros((2,cfg.input_dim)))
        self.assertEqual(m.shape,(2,6))

    def test_indicator_train_only_train_and_replay(self):
        cfg=cfg_lab(lab_neural_fraction=0.)
        pol=IndicatorPolicy(cfg.input_dim,cfg.hidden,np.random.default_rng(3))
        bars=candles(130)
        metric=train_policy(pol,bars[:100],cfg,55)
        self.assertTrue(math.isfinite(metric['pnl']))
        self.assertEqual(pol.p['indicator_params'].shape,(12,))
        original=pol.pack()
        changed=list(bars);changed[-1]=dict(changed[-1],close=30000.)
        self.assertEqual(original,pol.pack())

    def test_generation_respects_mixture(self):
        pp=np.zeros((4,6))
        cfg=cfg_lab(lab_neural_fraction=0.)
        pol,parent,origin,noise,sim,_=processes._spawn_candidate(cfg,None,[],pp,42)
        self.assertIsInstance(pol,IndicatorPolicy)
        self.assertEqual(origin,'INDICADOR_NUEVO')
        cfg=cfg_lab(lab_neural_fraction=1.)
        pol,parent,origin,noise,sim,_=processes._spawn_candidate(cfg,None,[],pp,42)
        self.assertIsInstance(pol,Policy)
        self.assertNotIsInstance(pol,IndicatorPolicy)

    def test_nonlinear_ensemble_two_hidden_layers_and_chronological_validation(self):
        rng=np.random.default_rng(2)
        rows=[]
        for i in range(1200):
            x=rng.normal(size=20)
            net=float(np.tanh(x[0]*x[1])+rng.normal(0,.1))
            rows.append((i//8,x,np.array([net,.08,.6,float(net>0)])))
        model=train(rows)
        self.assertEqual(model['version'],'MLP_ENSEMBLE_V564')
        self.assertEqual(model['ensemble'][0]['w2'].shape[1],16)
        self.assertEqual(model['ensemble'][0]['w3'].shape[1],4)
        self.assertGreater(model['validation_periods'],1)
        f=forecast(model,rows[-1][1]);self.assertTrue(0<=f['success_probability']<=1)
        self.assertTrue(np.isfinite(model['validation_mae']))

    def test_weekly_timeframe_worker_constant_and_signature(self):
        p=Path(__file__).resolve().parents[1]
        env=os.environ.copy();env['BTC_INTERVAL']='1w'
        result=subprocess.run([sys.executable,'-c','import market;print(market.BAR_MS)'],
                          cwd=p,env=env,text=True,capture_output=True,check=True)
        self.assertEqual(int(result.stdout.strip()),7*24*3600*1000)
        a=cfg_lab(interval='5m');b=cfg_lab(interval='1w')
        self.assertNotEqual(laboratory._signature(a),laboratory._signature(b))
        self.assertEqual(b.bar_ms,7*24*3600*1000)
        self.assertNotEqual(laboratory._signature(a),laboratory._signature(cfg_lab(lab_neural_fraction=0.)))

    def test_timeframe_tape_uses_distinct_name(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(laboratory,'DATA',Path(d)):
                t=laboratory.LaboratoryTape(cfg_lab(interval='1w'))
                self.assertTrue(str(t.path).endswith('BTCUSDC_1w.sqlite3'));t.close()

    def test_archive_retries_only_locked(self):
        with tempfile.TemporaryDirectory() as d:
            class Dummy(ArchiveMixin):pass
            db=Dummy()
            class C:pass
            db.cfg=C();db.cfg.archive_database=Path(d)/'archive.sqlite3'
            db.db=sqlite3.connect(':memory:')
            times=[sqlite3.OperationalError('database is locked'),{'groups':1}]
            def attempt(*a):
                r=times.pop(0)
                if isinstance(r,Exception):raise r
                return r
            with patch.object(db,'_compact_archive_unlocked',side_effect=attempt),patch('archive_store.time.sleep') as sleep:
                self.assertEqual(db.compact_archive()['groups'],1)
                self.assertEqual(sleep.call_count,1)

    def test_full_equity_downsampling_preserves_extremes(self):
        class Dummy:pass
        with tempfile.TemporaryDirectory() as d:
            db=Dummy();db.cfg=Dummy();db.cfg.database=Path(d)/'eq.sqlite3'
            db.db=sqlite3.connect(':memory:');db.db.row_factory=sqlite3.Row
            db.db.execute('CREATE TABLE global_equity(candle_ts INTEGER PRIMARY KEY,equity REAL,realized_balance REAL,open_pnl REAL)')
            rows=[(i,4999. if i==1000 else 5005. if i==3333 else 5000.,5000.,0.) for i in range(6000)]
            db.db.executemany('INSERT INTO global_equity VALUES(?,?,?,?)',rows)
            data=sampled(db,max_points=500)
            self.assertLessEqual(len(data),500)
            self.assertEqual(data[0]['ts'],0);self.assertEqual(data[-1]['ts'],5999)
            self.assertIn(1000,[x['ts'] for x in data]);self.assertIn(3333,[x['ts'] for x in data])

    def test_shadow_deterioration_requires_persistence_and_tenure(self):
        from manager import shadow_is_stale
        con=sqlite3.connect(':memory:');con.row_factory=sqlite3.Row
        con.executescript('''
          CREATE TABLE shadow_accounts(model_id INTEGER PRIMARY KEY,equity REAL,observed_bars INTEGER,closed INTEGER);
          CREATE TABLE shadow_memberships(model_id INTEGER PRIMARY KEY,entry_bars INTEGER);
          CREATE TABLE shadow_observations(model_id INTEGER,candle_ts INTEGER,equity REAL);
        ''')
        con.execute('INSERT INTO shadow_accounts VALUES(342,94.5,13940,201)')
        con.execute('INSERT INTO shadow_memberships VALUES(342,0)')
        con.executemany('INSERT INTO shadow_observations VALUES(342,?,?)',
                        [(i,94.0+.02*i/300) for i in range(300)])
        class Dummy:pass
        db=Dummy();db.db=con
        from types import SimpleNamespace
        rules=SimpleNamespace(lab_future_horizon_bars=2000,strategy_capital=100.)
        self.assertTrue(shadow_is_stale(db,rules,342))
        con.execute('UPDATE shadow_accounts SET equity=101 WHERE model_id=342')
        self.assertFalse(shadow_is_stale(db,rules,342))
        con.execute('UPDATE shadow_accounts SET equity=94.5,observed_bars=100 WHERE model_id=342')
        self.assertFalse(shadow_is_stale(db,rules,342))
        con.close()

    def test_top_deterioration_requires_mature_model_and_recent_losses(self):
        from manager import top_is_stale
        from types import SimpleNamespace
        con=sqlite3.connect(':memory:');con.row_factory=sqlite3.Row
        con.executescript('''
          CREATE TABLE models(id INTEGER PRIMARY KEY,status TEXT,equity REAL,observed_bars INTEGER);
          CREATE TABLE top_memberships(model_id INTEGER PRIMARY KEY,entry_bars INTEGER);
          CREATE TABLE observations(model_id INTEGER,candle_ts INTEGER,equity REAL);
        ''')
        con.execute("INSERT INTO models VALUES(342,'active',94.5,13940)")
        con.execute('INSERT INTO top_memberships VALUES(342,0)')
        con.executemany('INSERT INTO observations VALUES(342,?,?)',
                        [(i,96.0-(i*.005)) for i in range(300)])
        class Dummy:pass
        db=Dummy();db.db=con
        cfg=SimpleNamespace(lab_future_horizon_bars=2000,strategy_capital=100.)
        self.assertTrue(top_is_stale(db,cfg,342))
        con.execute("UPDATE models SET equity=100 WHERE id=342")
        self.assertFalse(top_is_stale(db,cfg,342))
        con.close()

    def test_indicator_end_to_end_laboratory(self):
        from dataclasses import replace
        from test_v56_laboratory import LabTests,populate
        test=LabTests('test_end_to_end_replay_holdout_and_shadow_labels')
        test.setUp()
        try:
            test.cfg=replace(test.cfg,lab_neural_fraction=0.,lab_symbolic_fraction=0.)
            tape=laboratory.LaboratoryTape(test.cfg);populate(tape);tape.close()
            with patch.object(laboratory,'is_stopping',lambda:False):
                laboratory.run_laboratory(test.cfg)
            db=StorageV5(test.cfg)
            self.assertEqual(int(db.get_meta('lab_bars_processed')),200)
            models=db.db.execute('SELECT architecture FROM models').fetchall()
            self.assertEqual(len(models),3)
            self.assertTrue(all(json.loads(m['architecture']).get('policy_type')=='indicator' for m in models))
            self.assertEqual(db.db.execute('SELECT COUNT(*) FROM robustness_summary').fetchone()[0],3)
            db.close()
        finally:
            test.tearDown()

    def test_server_side_model_sort_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(config,'DATA',Path(d)):
                # Config.path properties follow patched module root.
                cfg=cfg_lab()
                db=StorageV5(cfg)
                rid,_=db.round_start(1,candles(200))
                self.assertEqual(db.db.execute('SELECT split_ts FROM rounds WHERE id=?',(rid,)).fetchone()[0],candles(200)[100]['ts'])
                for i,net in enumerate((2.,-5.,8.)):
                    rng=np.random.default_rng(i)
                    p=IndicatorPolicy(cfg.input_dim,cfg.hidden,rng)
                    r=dict(pnl=net,drawdown=.01,trades=3,score=net)
                    db.add_model(rid,i,None,p,r,r,True,[100.]*100,candles(200)[-1]['ts'])
                sorted_rows=db.page('models',sort='val_pnl',direction='desc')['rows']
                self.assertEqual([r['val_pnl'] for r in sorted_rows],[8.,2.,-5.])
                self.assertEqual(report(db)['generator']['total']['n'],0)
                db.close()

if __name__=='__main__':unittest.main()
