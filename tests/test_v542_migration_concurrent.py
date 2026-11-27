"""Regresión: varios procesos no deben crear simultáneamente columnas SQLite."""
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import Config
from storage_v5 import StorageV5


class SchemaConcurrencyTests(unittest.TestCase):
    def test_migration_is_idempotent_and_preserves_global_equity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with sqlite3.connect(path/'neural_demo.sqlite3') as conn:
                conn.execute('''CREATE TABLE global_equity(
                    candle_ts INTEGER PRIMARY KEY, equity REAL,
                    active INTEGER, positions INTEGER, open_pnl REAL)''')
                conn.execute('INSERT INTO global_equity VALUES(?,?,?,?,?)',
                             (300000, 5009.25, 20, 5, -0.75))
            with patch('config.DATA', path):
                for _ in range(3):
                    db = StorageV5(Config(mode='demo'))
                    try:
                        fields = {r['name'] for r in db.db.execute('PRAGMA table_info(global_equity)')}
                        self.assertTrue({'open_pnl', 'realized_balance'} <= fields)
                        value = db.db.execute('SELECT equity,open_pnl FROM global_equity').fetchone()
                        self.assertEqual((value['equity'], value['open_pnl']), (5009.25, -0.75))
                    finally:
                        db.close()

    def test_simultaneous_startups_on_old_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with sqlite3.connect(path/'neural_demo.sqlite3') as conn:
                conn.execute('''CREATE TABLE global_equity(
                    candle_ts INTEGER PRIMARY KEY, equity REAL,
                    active INTEGER, positions INTEGER)''')
                conn.execute('INSERT INTO global_equity VALUES(?,?,?,?)', (300000, 5012.0, 8, 3))
            script = '''import sys
from pathlib import Path
import config
config.DATA=Path(sys.argv[1])
from config import Config
from storage_v5 import StorageV5
db=StorageV5(Config(mode="demo"))
db.close()
'''
            cwd = str(Path(__file__).resolve().parents[1])
            children = [subprocess.Popen(
                [sys.executable, '-c', script, str(path)], cwd=cwd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ) for _ in range(6)]
            for child in children:
                out, err = child.communicate(timeout=30)
                self.assertEqual(child.returncode, 0, out + err)
            with sqlite3.connect(path/'neural_demo.sqlite3') as conn:
                fields = {r[1] for r in conn.execute('PRAGMA table_info(global_equity)')}
                self.assertTrue({'open_pnl', 'realized_balance'} <= fields)
                self.assertEqual(conn.execute('SELECT equity FROM global_equity').fetchone()[0], 5012.0)
                self.assertEqual(conn.execute('PRAGMA integrity_check').fetchone()[0], 'ok')

    def test_config_endpoint_after_migration(self):
        from fastapi.testclient import TestClient
        from app import app
        with tempfile.TemporaryDirectory() as folder:
            with patch('config.DATA', Path(folder)):
                with TestClient(app) as client:
                    for _ in range(2):
                        response = client.get('/api/config?mode=demo')
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(response.json()['universe_bars'], 200000)


if __name__ == '__main__':
    unittest.main()
