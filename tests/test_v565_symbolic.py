"""V5.6.5 — pruebas de generación simbólica, causalidad, exportación y replay.
Los precios usados aquí son SINTÉTICOS, exclusivamente para ingeniería.
"""
import io
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import app
import config
import laboratory
import processes
from config import Config
from neural import Policy,train_policy,precompute_market_observations,market_observation,rollout
from optimization import POLICIES
from symbolic import (SymbolicPolicy,validate,mutate_tree,crossover,formula_text,
                      evaluate_tree,market_features,node_size,MAX_NODES,MAX_DEPTH)
from test_v564_features import candles,cfg_lab
from test_v56_laboratory import LabTests,populate
from storage_v5 import StorageV5
from model_export import build_model_bundle


class TestSymbolic(unittest.TestCase):
    def test_three_family_percentages_and_boundary_validation(self):
        c=cfg_lab(lab_neural_fraction=.50,lab_symbolic_fraction=.30)
        self.assertAlmostEqual(1-c.lab_neural_fraction-c.lab_symbolic_fraction,.20)
        with self.assertRaisesRegex(ValueError,'fracciones'):
            cfg_lab(lab_neural_fraction=.8,lab_symbolic_fraction=.4)
        with self.assertRaises(ValueError):
            cfg_lab(lab_neural_fraction=-.01,lab_symbolic_fraction=0)

    def test_creation_is_expression_not_predefined_indicator(self):
        cfg=cfg_lab(lab_neural_fraction=0.,lab_symbolic_fraction=1.)
        for seed in range(30):
            pol,_,origin,_,_,_=processes._spawn_candidate(cfg,None,[],np.zeros((48,6)),seed)
            self.assertIsInstance(pol,SymbolicPolicy)
            self.assertEqual(origin,'SIMBOLICO_NUEVO')
            validate(pol.tree)
            self.assertLessEqual(node_size(pol.tree),MAX_NODES)
            self.assertTrue(any(ch in formula_text(pol.tree) for ch in ('+','-','*','÷','min(','max(')))

    def test_pack_unpacked_masked_and_batch_equivalence(self):
        c=cfg_lab(lab_neural_fraction=0.,lab_symbolic_fraction=1.)
        p=SymbolicPolicy(c.input_dim,c.hidden,np.random.default_rng(42))
        bars=candles(100)
        samples=precompute_market_observations(bars,c.window)
        x=np.concatenate([samples,np.zeros((100,5))],axis=1)
        mask=np.array([1,1,0,0,0,0],bool)
        pr,_=p.forward(x,mask)
        self.assertEqual(pr.shape,(100,6))
        self.assertTrue(np.isfinite(pr).all())
        self.assertTrue(np.all(pr[:,2:]==0))
        np.testing.assert_allclose(pr.sum(axis=1),1,atol=1e-12)
        p2=Policy.unpack(p.pack(),c.input_dim,c.hidden)
        self.assertIsInstance(p2,SymbolicPolicy)
        np.testing.assert_allclose(pr,p2.forward(x,mask)[0],rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(pr[:1],p.forward(x[0],mask)[0],atol=1e-12)
        with self.assertRaises(ValueError):p.forward(x,np.zeros(6,bool))

    def test_causal_observation_ignores_unrevealed_candles(self):
        c=cfg_lab(lab_neural_fraction=0.,lab_symbolic_fraction=1.)
        p=SymbolicPolicy(c.input_dim,c.hidden,np.random.default_rng(3))
        bars=candles(75)
        x1=np.r_[market_observation(bars,50,c.window),np.zeros(5)]
        changed=[dict(x) for x in bars]
        for b in changed[51:]:b['close']*=1.5;b['volume']*=200
        x2=np.r_[market_observation(changed,50,c.window),np.zeros(5)]
        np.testing.assert_array_equal(x1,x2)
        np.testing.assert_array_equal(p.forward(x1)[0],p.forward(x2)[0])

    def test_random_expressions_stable_on_bad_inputs(self):
        c=cfg_lab(lab_symbolic_fraction=1.,lab_neural_fraction=0.)
        for seed in range(40):
            p=SymbolicPolicy(c.input_dim,c.hidden,np.random.default_rng(seed))
            x=np.full((4,c.input_dim),np.nan)
            x[0]=1e12;x[1]=-1e12;x[2]=np.inf;x[3]=-np.inf
            with np.errstate(all='ignore'):
                out,v=p.forward(x)
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(np.isfinite(v).all())

    def test_rejects_injection_unsupported_unbounded_and_constant(self):
        for tree in (
            ['__import__','os'],['exec',['feature',2]],
            ['const',1.],['feature',2],
            ['add',['feature',2],['feature',2]],
            ['add',['feature',2],['const',float('nan')]],
            ['add',['feature',2],['feature',1000]],
        ):
            c=cfg_lab(lab_symbolic_fraction=1.,lab_neural_fraction=0.)
            with self.assertRaises(ValueError):SymbolicPolicy(c.input_dim,c.hidden,tree=tree)
        c=cfg_lab(lab_symbolic_fraction=1.,lab_neural_fraction=0.)
        p=SymbolicPolicy(c.input_dim,c.hidden,np.random.default_rng(2))
        buff=io.BytesIO()
        np.savez_compressed(buff,symbolic_tree=np.frombuffer(b'["exec",0]',np.uint8),
                            symbolic_controls=np.zeros(3,np.float32))
        with self.assertRaises(ValueError):Policy.unpack(buff.getvalue(),c.input_dim,c.hidden)

    def test_genetic_crossovers_mutations_are_valid(self):
        rng=np.random.default_rng(86)
        c=cfg_lab(lab_symbolic_fraction=1.,lab_neural_fraction=0.)
        first=SymbolicPolicy(c.input_dim,c.hidden,rng)
        other=SymbolicPolicy(c.input_dim,c.hidden,rng)
        for _ in range(100):
            tree=crossover(first.tree,other.tree,rng)
            tree=mutate_tree(tree,rng)
            sym=SymbolicPolicy(c.input_dim,c.hidden,tree=tree)
            self.assertLessEqual(node_size(sym.tree),MAX_NODES)
            first=sym

    def test_train_uses_only_train_and_matches_frozen_replay(self):
        c=cfg_lab(lab_symbolic_fraction=1.,lab_neural_fraction=0.)
        bars=candles(140)
        p=SymbolicPolicy(c.input_dim,c.hidden,np.random.default_rng(4))
        result=train_policy(p,bars[:c.train_bars],c,511)
        saved=p.pack()
        q=Policy.unpack(saved,c.input_dim,c.hidden)
        check,_,_,_=rollout(q,bars[:c.train_bars],c,511,train=False,start_idx=c.window-1,collect_transitions=False)
        self.assertAlmostEqual(result['pnl'],check['pnl'],places=5)
        self.assertEqual(saved,p.pack())
        changed=[dict(x) for x in bars]
        for r in changed[100:]:r['high']=r['high']*1.5
        p2=SymbolicPolicy(c.input_dim,c.hidden,np.random.default_rng(4))
        result2=train_policy(p2,changed[:c.train_bars],c,511)
        self.assertEqual(p.pack(),p2.pack())
        self.assertEqual(result,result2)

    def test_symbolic_lab_e2e_prediction_and_lineage(self):
        lab=LabTests('test_end_to_end_replay_holdout_and_shadow_labels');lab.setUp()
        try:
            lab.cfg=replace(lab.cfg,lab_neural_fraction=0.,lab_symbolic_fraction=1.)
            tape=laboratory.LaboratoryTape(lab.cfg);populate(tape);tape.close()
            with patch.object(laboratory,'is_stopping',lambda:False):
                laboratory.run_laboratory(lab.cfg)
            db=StorageV5(lab.cfg)
            models=db.db.execute('SELECT id,architecture FROM models').fetchall()
            self.assertEqual(len(models),3)
            self.assertTrue(all(json.loads(m['architecture']).get('policy_type')=='symbolic' for m in models))
            self.assertEqual(db.db.execute('SELECT COUNT(*) FROM evaluator_predictions').fetchone()[0],3)
            self.assertGreaterEqual(db.db.execute('SELECT COUNT(*) FROM robustness_segments').fetchone()[0],3*3)
            pol=Policy.unpack(db.weights_for(db.model(models[0]['id'])),lab.cfg.input_dim,lab.cfg.hidden)
            self.assertIsInstance(pol,SymbolicPolicy)
            # También debe ser inspectable por API y exportable de forma auditada.
            with patch.object(app,'store',lambda mode:StorageV5(lab.cfg)):
                detail=app.model_detail(models[0]['id'],'laboratory')
            self.assertTrue(detail['symbolic_formula'])
            bundle=build_model_bundle(db,models[0]['id'],Path(__file__).resolve().parents[1])
            import zipfile
            with zipfile.ZipFile(io.BytesIO(bundle)) as z:
                self.assertIn('formula_simbolica.txt',z.namelist())
                self.assertIn('codigo_referencia/symbolic.py',z.namelist())
            db.close()
        finally:lab.tearDown()

    def test_resume_old_signature_unmodified_when_zero_symbolic(self):
        cfg=cfg_lab(lab_neural_fraction=.7,lab_symbolic_fraction=0.)
        with tempfile.TemporaryDirectory() as d:
            with patch.object(laboratory,'DATA',Path(d)),patch.object(config,'DATA',Path(d)):
                db=StorageV5(cfg)
                tape=laboratory.LaboratoryTape(cfg)
                from test_v56_laboratory import populate
                populate(tape)
                original=json.loads(laboratory._signature(cfg));original.pop('lab_symbolic_fraction')
                db.set_meta('lab_signature',json.dumps(original,sort_keys=True))
                laboratory._initialize_cursor(db,tape)
                db.close();tape.close()
