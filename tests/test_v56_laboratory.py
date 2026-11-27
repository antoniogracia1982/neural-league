"""V5.6: controles anti-lookahead y replay del motor lab con histórico local sintético.

NO consulta Binance durante estos tests. Sus velas NO son evidencia financiera.
"""
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import config,laboratory,processes,app
from config import Config
from market import BAR_MS
from storage_v5 import StorageV5
from neural import Policy
import evaluator,diversity


def cfg_lab():
    return Config(mode='laboratory',lab_universe_bars=700,lab_warmup_bars=500,
       train_bars=100,oos_bars=100,robust_blocks=2,robust_block_bars=100,
       lab_future_horizon_bars=12,lab_holdout_fraction=.1,lab_bars_per_tick=50,
       lab_tick_seconds=0,lab_research_every_bars=50,lab_manager_every_bars=10,
       lab_max_research_bars=500,train_episodes=1,candidates_per_round=1,ppo_epochs=1)


def populate(tape):
    base=(int(time.time()*1000)//BAR_MS-800)*BAR_MS
    data=[];px=60000.
    for i in range(700):
        close=px*(1+.0009*math.sin(i*.08)+.0002*math.cos(i*.017))
        data.append((base+i*BAR_MS,px,max(px,close)*1.0001,
                     min(px,close)*.9999,close,100+i%31));px=close
    tape.db.executemany('INSERT INTO klines VALUES(?,?,?,?,?,?)',data)
    for k,v in [('requested_bars',700),('anchor_ts',data[-1][0]),
                ('symbol','BTCUSDC'),('interval','5m')]:tape.set_meta(k,v)
    return data


class LabTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory()
        self.data=Path(self.folder.name)
        self.patches=[patch.object(m,attr,self.data) for m,attr in
             [(config,'DATA'),(laboratory,'DATA'),(processes,'DATA'),
              (processes,'LOGS'),(app,'DATA')]]
        for p in self.patches:p.start()
        self.cfg=cfg_lab()

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.folder.cleanup()

    def test_data_visibility_guards_and_persistence(self):
        tape=laboratory.LaboratoryTape(self.cfg)
        rows=populate(tape)
        self.assertEqual(tape.download(),700)
        current=rows[499][0]
        self.assertEqual(tape.visible_window(current,100)[-1]['ts'],current)
        self.assertEqual(len(tape.visible_universe(current,500)),500)
        self.assertNotIn(rows[500][0],[x['ts'] for x in tape.visible_universe(current,600)])
        with self.assertRaisesRegex(ValueError,'FUTURO'):
            tape.between(current,current+BAR_MS,asof_ts=current)
        self.assertEqual(len(tape.between(current-5*BAR_MS,current,asof_ts=current)),6)
        self.assertEqual(tape.next_batch(current,1)[0]['ts'],current+BAR_MS)
        tape.close()
        again=laboratory.LaboratoryTape(self.cfg)
        self.assertEqual(again.count(),700);again.close()

    def test_evaluator_only_learns_matured_labels(self):
        db=StorageV5(self.cfg)
        tape=laboratory.LaboratoryTape(self.cfg)
        bars=populate(tape)
        current=bars[499][0]
        sample=[dict(ts=r[0],open=r[1],high=r[2],low=r[3],close=r[4],volume=r[5]) for r in bars[300:500]]
        rid,_=db.round_start(11,sample)
        rng=np.random.default_rng(11)
        policy=Policy(self.cfg.input_dim,self.cfg.hidden,rng)
        score=dict(pnl=-1.,drawdown=.03,trades=3,score=-1.)
        mid=db.add_model(rid,11,None,policy,score,score,False,np.zeros(100),current)
        vector=[0.]*len(evaluator.FEATURE_NAMES)
        predictor=evaluator.fit(db,asof_ts=current)
        chosen,forecast,reason=evaluator.register(db,mid,current,vector,predictor,'NUEVA',0.,rng)
        self.assertFalse(predictor['trained'])
        self.assertIsNone(forecast['net'])
        self.assertEqual(evaluator.resolve_due(db,tape,current+11*BAR_MS),0)
        self.assertEqual(db.db.execute('SELECT resolution FROM evaluator_predictions').fetchone()['resolution'],'PENDIENTE')
        self.assertEqual(evaluator.resolve_due(db,tape,current+12*BAR_MS),1)
        r=db.db.execute('SELECT * FROM evaluator_predictions').fetchone()
        self.assertEqual(r['resolution'],'RESUELTA')
        self.assertEqual(r['due_ts'],current+12*BAR_MS)
        self.assertTrue(np.isfinite(r['actual_net']))
        self.assertTrue(r['selected']==int(chosen))
        self.assertTrue('EXPLORACION' in reason)
        db.close();tape.close()

    def test_legacy_variant_selects_by_old_gate_without_learning_label(self):
        db=StorageV5(self.cfg)
        rid,_=db.round_start(1,[dict(ts=i*BAR_MS,open=1.,high=1.,low=1.,close=1.,volume=1.)
                                  for i in range(200)])
        p=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(3))
        score=dict(pnl=-.2,drawdown=.03,trades=2,score=-.2)
        mid=db.add_model(rid,3,None,p,score,score,False,np.zeros(100),200*BAR_MS)
        model=evaluator.fit(db,asof_ts=200*BAR_MS)
        selected,_,reason=evaluator.register(db,mid,200*BAR_MS,[0.]*len(evaluator.FEATURE_NAMES),
            model,'NUEVA',0.,np.random.default_rng(4),legacy_approved=True,selected_override=True)
        self.assertTrue(selected)
        self.assertEqual(reason,'BASELINE_OOS_ROBUSTEZ_V55')
        self.assertEqual(db.model(mid)['status'],'qualified')
        db.close()

    def test_genetic_behavior_and_only_one_parent(self):
        rng=np.random.default_rng(123)
        pol=Policy(self.cfg.input_dim,self.cfg.hidden,rng)
        sample=[dict(ts=i*BAR_MS,open=60000.,high=60010.,low=59990.,close=60000.,volume=100.) for i in range(100)]
        probe=diversity.common_probes(sample,self.cfg)
        p=diversity.fingerprint(pol,probe)
        self.assertAlmostEqual(diversity.similarity(p,p),1.)
        parent=dict(id=2,score=4,weights=pol.pack(),signature=p)
        for _ in range(50):
            child,parent_id,origin,noise,sim=diversity.spawn(self.cfg,rng,[parent],probe)
            self.assertEqual(child.dim,self.cfg.input_dim)
            self.assertIn(origin,diversity.ORIGINS)
            self.assertTrue(parent_id is None or parent_id==2)
            self.assertGreaterEqual(sim,0)

    def test_end_to_end_replay_holdout_and_shadow_labels(self):
        tape=laboratory.LaboratoryTape(self.cfg)
        populate(tape);tape.close()
        with patch.object(laboratory,'is_stopping',lambda:False):
            laboratory.run_laboratory(self.cfg)
        db=StorageV5(self.cfg)
        self.assertEqual(int(db.get_meta('lab_bars_processed')),200)
        self.assertEqual(db.db.execute('SELECT COUNT(*) FROM rounds').fetchone()[0],3)
        self.assertEqual(db.db.execute('SELECT COUNT(*) FROM evaluator_predictions').fetchone()[0],3)
        self.assertGreaterEqual(db.db.execute("SELECT COUNT(*) FROM evaluator_predictions WHERE resolution='RESUELTA'").fetchone()[0],1)
        self.assertEqual(db.db.execute('SELECT COUNT(*) FROM lineage_v56').fetchone()[0],3)
        self.assertEqual(db.db.execute('SELECT COUNT(*) FROM robustness_summary').fetchone()[0],3)
        self.assertTrue(db.db.execute('SELECT 1 FROM global_equity LIMIT 1').fetchone())
        db.close()


if __name__=='__main__':unittest.main()
