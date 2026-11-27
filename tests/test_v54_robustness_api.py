"""Regresión: inspector de robustez debe responder 200 y entregar la curva.

Antes, el endpoint inyectaba model_id dos veces y devolvía HTTP 500
para todos los modelos con datos de robustez.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from config import Config
from neural import Policy
from market import BAR_MS
from storage_v5 import StorageV5
from app import app


class RobustnessAPI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.patcher=patch('config.DATA',Path(self.tmp.name))
        self.patcher.start()
        self.db=StorageV5(Config(mode='demo'))
        self.client=TestClient(app)
        self.bars=[dict(ts=1_700_000_000_000+i*BAR_MS,
                       open=100.,high=100.1,low=99.9,
                       close=100.,volume=10.) for i in range(4000)]
        rid,_=self.db.round_start(17,self.bars)
        policy=Policy(self.db.cfg.input_dim,self.db.cfg.hidden,np.random.default_rng(3))
        stats=dict(pnl=1.,drawdown=.01,trades=10,score=.3)
        self.mid=self.db.add_model(rid,111,None,policy,stats,stats,True,
                                   np.full(2000,.0005),self.bars[-1]['ts'],
                                   oos_recent_val=stats)
        self.stats=stats

    def tearDown(self):
        self.db.close()
        self.patcher.stop()
        self.tmp.cleanup()

    def test_model_without_robustness_shows_explanation_not_500(self):
        response=self.client.get(f'/api/models/{self.mid}/robustness',params={'mode':'demo'})
        self.assertEqual(response.status_code,200)
        data=response.json()
        self.assertEqual(data['model_id'],self.mid)
        self.assertFalse(data['available'])
        self.assertTrue(data['message'])

    def test_saved_robustness_graph_and_csv_return_success(self):
        segments=[dict(index=i+1,start_ts=self.bars[0]['ts']+i*2000*BAR_MS,
                      end_ts=self.bars[0]['ts']+(i+1)*2000*BAR_MS-1,
                      kind='OOS_RECIENTE' if i==8 else 'HISTORICO_ALEATORIO',
                      bars=2000,pnl=1/9,drawdown=.01,trades=10)
                  for i in range(9)]
        curve=100+np.linspace(0,1,18000)
        self.db.save_robustness(self.mid,[self.bars[0],self.bars[-1]],
                                17,self.stats,self.stats,True,segments,curve)
        response=self.client.get(f'/api/models/{self.mid}/robustness',params={'mode':'demo'})
        self.assertEqual(response.status_code,200,response.text[:300])
        data=response.json()
        self.assertEqual(data['model_id'],self.mid)
        self.assertTrue(data['available'])
        self.assertEqual(len(data['tests']),9)
        self.assertGreater(len(data['points']),2)
        self.assertLessEqual(len(data['points']),1001)
        self.assertAlmostEqual(data['points'][-1]['equity'],101,places=3)
        self.assertEqual(data['points'][0]['bar_index'],1)
        self.assertEqual(data['points'][-1]['bar_index'],18000)
        csv_response=self.client.get(f'/api/models/{self.mid}/robustness.csv',params={'mode':'demo'})
        self.assertEqual(csv_response.status_code,200)
        self.assertIn('indice_vela_virtual',csv_response.text)
        self.assertIn('18000,',csv_response.text)

    def test_unknown_model_404(self):
        response=self.client.get('/api/models/999/robustness',params={'mode':'demo'})
        self.assertEqual(response.status_code,404)


if __name__=='__main__':unittest.main()
