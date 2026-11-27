"""Selector direccional: mismos SQLite, máscara común y persistencia."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi import HTTPException
import app
import counterfactual as cf
from config import Config
from market import BAR_MS
from neural import Policy, rollout, train_policy, validation
from processes import execute_model
from simulator import Account
from storage_v5 import StorageV5


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = patch('config.DATA', Path(self.tmp.name))
        self.patch.start()
        self.cfg = replace(Config(mode='demo'), history_bars=80, train_bars=40,
                           train_episodes=1, ppo_epochs=1, manager_horizon_bars=2)
        self.bars = [dict(ts=1800000000000+i*BAR_MS, open=100., high=101., low=99.,
                          close=100.+i*.05, volume=100.) for i in range(82)]

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def policy(self, forbidden, allowed):
        p = Policy(self.cfg.input_dim, self.cfg.hidden, np.random.default_rng(12))
        for v in p.p.values(): v.fill(0)
        p.p['bp'][forbidden] = 20.
        p.p['bp'][allowed] = 10.
        return p

    def model(self, db, rid, forbidden, allowed):
        met = dict(pnl=1.,drawdown=.01,trades=8,score=1.)
        return db.add_model(rid,1,None,self.policy(forbidden,allowed),met,met,True,np.arange(40),self.bars[79]['ts'])

    def test_account_masks_direct_open_and_close(self):
        for direction,allowed,forbidden in [('long','LONG','SHORT'),('short','SHORT','LONG')]:
            a=Account(100,15,.0004,.2,direction=direction)
            self.assertFalse(a.open(forbidden,100,100,0))
            a.action(2 if forbidden=='SHORT' else 1,100,100,0)
            self.assertFalse(a.positions)
            self.assertTrue(a.open(allowed,100,100,0))
            self.assertTrue(a.mask()[3 if allowed=='LONG' else 4])
            self.assertTrue(a.liquidate(100,100,1,'TEST')<100)
        a=Account(100,15,.0004,.2)
        self.assertEqual(a.mask(),[True,True,True,False,False,False])

    def test_train_and_oos_masks_and_trades(self):
        for direction,allowed,forbidden in [('long',1,2),('short',2,1)]:
            cfg=replace(self.cfg,direction=direction)
            p=self.policy(forbidden,allowed)
            for training in [True,False]:
                sink=[]
                _,records,_,_=rollout(p,self.bars[:80],cfg,train=training,trade_sink=sink)
                self.assertTrue(records)
                self.assertTrue(all(not r[1][forbidden] and r[2]!=forbidden for r in records))
                self.assertTrue(sink)
                self.assertTrue(all(t['side']==direction.upper() for t in sink))
            train=[];oos=[]
            train_policy(p,self.bars[:40],cfg,5,trade_sink=train)
            validation(p,self.bars[:80],cfg,trade_sink=oos)
            self.assertTrue(all(t['side']==direction.upper() for t in train+oos))

    def test_paper_and_counterfactual_branches(self):
        for direction,allowed,forbidden in [('long',1,2),('short',2,1)]:
            # Each subtest gets a fresh database with the SAME filenames.
            with tempfile.TemporaryDirectory() as d, patch('config.DATA',Path(d)):
                db=StorageV5(replace(self.cfg,direction=direction))
                try:
                    rid,_=db.round_start(1,self.bars[:80]);bar=self.bars[79]['ts']
                    top=self.model(db,rid,forbidden,allowed);sh=self.model(db,rid,forbidden,allowed)
                    db.promote(top);db.add_shadow(sh)
                    q=dict(bid=100.,ask=100.,ts=bar+BAR_MS)
                    self.assertTrue(execute_model(db,db.model(top),self.bars[:80],q,bar,'top'))
                    self.assertTrue(execute_model(db,db.model(sh),self.bars[:80],q,bar,'shadow'))
                    for acc in [db.account(db.model(top)),db.shadow_account(db.model(sh))]:
                        self.assertEqual([p.side for p in acc.positions],[direction.upper()])
                        self.assertEqual(cf.unpack(cf.pack(acc)).direction,direction)
                    cf.start_swap(db,db.model(top),db.model(sh),bar,100.,100.,'[]',0.)
                    for i in (1,2):
                        cf.advance(db,dict(bid=100.,ask=100.),bar+i*BAR_MS,self.bars[:80+i])
                    r=db.db.execute("SELECT * FROM counterfactuals WHERE kind='swap'").fetchone()
                    self.assertEqual(r['state'],'resolved')
                    for key in ['keep_state','replace_state']:
                        account=cf.unpack(r[key]);self.assertEqual(account.direction,direction)
                        self.assertTrue(all(p.side==direction.upper() for p in account.positions))
                    self.assertEqual(db.db.execute('SELECT COUNT(*) FROM trades').fetchone()[0],0)
                finally: db.close()

    def test_config_persists_and_same_database_names(self):
        with patch.object(app,'motor_alive',return_value=False):
            self.assertEqual(app.config_api('demo')['direction'],'both')
            app.direction_api(app.DirectionRequest(mode='demo',direction='short'))
            self.assertEqual(app.config_api('demo')['direction'],'short')
            db=StorageV5(self.cfg)
            try:
                self.assertEqual(db.cfg.direction,'short')
                self.assertEqual(db.cfg.database.name,'neural_demo.sqlite3')
                self.assertEqual(db.cfg.archive_database.name,'archive_demo.sqlite3')
                rid,_=db.round_start(1,self.bars[:80]);mid=self.model(db,rid,1,2)
                self.assertEqual(json.loads(db.model(mid)['architecture'])['direction'],'short')
            finally:db.close()
            self.assertTrue(app.config_api('demo')['direction_locked'])
            with self.assertRaises(HTTPException):app.direction_api(app.DirectionRequest(mode='demo',direction='long'))
        with patch.object(app,'motor_alive',return_value=True):
            with self.assertRaises(HTTPException):app.direction_api(app.DirectionRequest(mode='demo',direction='short'))

    def test_legacy_both_without_metadata(self):
        db=StorageV5(self.cfg)
        try:
            db.round_start(1,self.bars[:80]);db.db.execute("DELETE FROM meta WHERE k='direction'")
        finally:db.close()
        db=StorageV5(replace(self.cfg,direction='long'))
        try:
            self.assertEqual(db.cfg.direction,'both')
            with self.assertRaises(ValueError):db.set_direction('long')
            self.assertEqual(cf.unpack(cf.pack(Account(100,15,.0004,.2)).replace(',"direction":"both"','')).direction,'both')
        finally:db.close()
