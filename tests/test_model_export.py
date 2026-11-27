"""Descarga del modelo original: activo, descartado/archivado, integridad y API."""
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from config import Config, ROOT
from market import BAR_MS
from neural import Policy
from model_export import build_model_bundle
from storage_v5 import StorageV5


class ExportNeuralModelTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.patch=patch('config.DATA',Path(self.temp.name))
        self.patch.start()
        self.cfg=replace(Config(mode='demo'),history_bars=160,train_bars=80)
        self.db=StorageV5(self.cfg)
        bars=[]
        for i in range(160):
            v=100.+i*.03
            bars.append(dict(ts=1_000_000+i*BAR_MS,open=v,high=v+1,
                             low=v-1,close=v+.2,volume=100+i))
        self.rid,_=self.db.round_start(77,bars)
        self.metric=dict(pnl=1.2,drawdown=.02,trades=12,score=1.2)
        self.policy=Policy(self.cfg.input_dim,self.cfg.hidden,np.random.default_rng(22))
        self.mid=self.db.add_model(self.rid,77,None,self.policy,self.metric,
                     self.metric,False,np.ones(30),bars[-1]['ts'],
                     oos_history=[dict(side='LONG',entry_ts=1,exit_ts=2,
                       entry=100.,exit=101.,qty=.15,notional=15.,entry_fee=.005,
                       entry_penalty=.005,exit_fee=.005,exit_penalty=.005,
                       gross=.16,net=.14,reason='TEST',
                       equity_after_close=100.14,realized_equity=100.14)])
        self.original=bytes(self.db.model(self.mid)['weights'])

    def tearDown(self):
        self.db.close();self.patch.stop();self.temp.cleanup()

    def _assert_bundle(self, zipped, expected_weights):
        with zipfile.ZipFile(io.BytesIO(zipped)) as z:
            self.assertIsNone(z.testzip())
            names=set(z.namelist())
            self.assertTrue({'pesos_originales.npz','modelo.json',
                     'MANIFIESTO_SHA256.json','LEEME_ANALISIS.txt',
                     'codigo_referencia/neural.py','datos_originales_velas.json.zlib',
                     'trades_oos.json','curva_oos.float32.zlib'} <= names)
            self.assertEqual(z.read('pesos_originales.npz'),expected_weights)
            doc=json.loads(z.read('modelo.json'))
            self.assertEqual(doc['id'],self.mid)
            self.assertEqual(doc['architecture']['window'],self.cfg.window)
            self.assertEqual(doc['export']['input_dim'],self.cfg.input_dim)
            self.assertEqual(doc['export']['action_count'],6)
            self.assertEqual(doc['export']['historical_dataset']['candle_count'],160)
            self.assertEqual(doc['export']['trades_historicos']['oos']['count'],1)
            self.assertNotIn('weights',doc)
            self.assertEqual(doc['sha256'],hashlib.sha256(expected_weights).hexdigest())
            with np.load(io.BytesIO(z.read('pesos_originales.npz')),allow_pickle=False) as f:
                self.assertEqual(f['wp'].shape,(self.cfg.hidden,6))
            manifest=json.loads(z.read('MANIFIESTO_SHA256.json'))
            for name, digest in manifest['files_sha256'].items():
                self.assertEqual(digest,hashlib.sha256(z.read(name)).hexdigest())
            self.assertEqual(len(json.loads(__import__('zlib').decompress(
                z.read('datos_originales_velas.json.zlib')))),160)

    def test_live_weights_export_readonly(self):
        before=self.db.total_equity()
        n_trades=self.db.db.execute('SELECT COUNT(*) FROM trades').fetchone()[0]
        exported=build_model_bundle(self.db,self.mid,ROOT)
        self._assert_bundle(exported,self.original)
        self.assertEqual(self.db.total_equity(),before)
        self.assertEqual(self.db.db.execute('SELECT COUNT(*) FROM trades').fetchone()[0],n_trades)

    def test_export_after_compressed_archive(self):
        self.db.compact_archive(48,48,48)
        self.assertEqual(self.db.model(self.mid)['weights'],b'')
        self._assert_bundle(build_model_bundle(self.db,self.mid,ROOT),self.original)
        self.db.close();self.db=StorageV5(self.cfg)
        self._assert_bundle(build_model_bundle(self.db,self.mid,ROOT),self.original)

    def test_detects_wrong_sha256_without_altering_data(self):
        self.db.db.execute('UPDATE models SET sha256=? WHERE id=?',('0'*64,self.mid))
        with self.assertRaisesRegex(RuntimeError,'SHA256'):
            build_model_bundle(self.db,self.mid,ROOT)

    def test_missing_model(self):
        with self.assertRaises(KeyError):
            build_model_bundle(self.db,self.mid+100,ROOT)

    def test_api_download_including_archived_and_404(self):
        self.db.compact_archive(48,48,48)
        import app as dashboard
        with patch.object(dashboard,'store',lambda mode:StorageV5(self.cfg)):
            with TestClient(dashboard.app) as client:
                response=client.get(f'/api/models/{self.mid}/download?mode=demo')
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(response.headers['content-type'],'application/zip')
                self.assertIn(f'modelo_{self.mid}_demo.zip',response.headers['content-disposition'])
                self._assert_bundle(response.content,self.original)
                self.assertEqual(client.get('/api/models/999999/download?mode=demo').status_code,404)

if __name__=='__main__':
    unittest.main()
