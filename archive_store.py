"""Archivo histórico SQLite separado con cargas comprimidas zlib.

Los identificadores y métricas siguen en la base operativa (FK e inspección).
El archivo es parte inseparable del sistema: se debe respaldar conjuntamente.
No elimina trades TOP, SHADOW, decisiones ni libro mayor financiero.
"""
import hashlib
import json
import zlib
import sqlite3
import time
from storage import json_d,utc_ms
from archive_lock import archive_lock


class ArchiveMixin:
    def attach_archive(self):
        self.db.execute('ATTACH DATABASE ? AS archive',(str(self.cfg.archive_database),))
        # WAL independiente en el archivo adjunto para no bloquear lectores HTTP.
        self.db.execute('PRAGMA archive.journal_mode=WAL')
        self.db.execute('PRAGMA busy_timeout=60000')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS archive.hist_batches (
            model_id INTEGER NOT NULL, stage TEXT NOT NULL, n INTEGER NOT NULL,
            sha256 TEXT NOT NULL, payload BLOB NOT NULL,
            archived_ms INTEGER NOT NULL, PRIMARY KEY(model_id,stage));
        CREATE TABLE IF NOT EXISTS archive.model_records (
            model_id INTEGER PRIMARY KEY,sha256 TEXT NOT NULL,payload BLOB NOT NULL,
            archived_ms INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS archive.artifacts (
            model_id INTEGER PRIMARY KEY,sha256 TEXT NOT NULL,payload BLOB NOT NULL,
            archived_ms INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS archive.market_bars (
            ts INTEGER PRIMARY KEY,open REAL NOT NULL,high REAL NOT NULL,
            low REAL NOT NULL,close REAL NOT NULL,volume REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS archive.datasets (
            dataset_id INTEGER PRIMARY KEY,sha256 TEXT NOT NULL,payload BLOB NOT NULL,
            archived_ms INTEGER NOT NULL);
        ''')

    def _archived_history(self,mid,stage):
        row=self.db.execute('SELECT * FROM archive.hist_batches WHERE model_id=? AND stage=?',
                            (mid,stage)).fetchone()
        if row is None:return None
        data=zlib.decompress(row['payload'])
        if hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise RuntimeError('SHA256 incorrecto en lote histórico archivado')
        records=json.loads(data)
        if len(records)!=row['n']:raise RuntimeError('Número de trades históricos incorrecto')
        return records

    def archived_dataset(self,dataset_id):
        row=self.db.execute('SELECT * FROM archive.datasets WHERE dataset_id=?',(dataset_id,)).fetchone()
        if row is None:raise RuntimeError('Dataset archivado no encontrado; restaura archive_*.sqlite3')
        if hashlib.sha256(row['payload']).hexdigest()!=row['sha256']:
            raise RuntimeError('SHA256 incorrecto en dataset histórico')
        return row['payload']

    def archived_weights(self,mid):
        row=self.db.execute('SELECT * FROM archive.artifacts WHERE model_id=?',(mid,)).fetchone()
        if row is None:raise RuntimeError('Pesos archivados no encontrados; restaura archive_*.sqlite3')
        raw=zlib.decompress(row['payload'])
        if hashlib.sha256(raw).hexdigest()!=row['sha256']:
            raise RuntimeError('SHA256 incorrecto en pesos archivados')
        doc=json.loads(raw)
        return bytes.fromhex(doc['weights']),bytes.fromhex(doc['valid_curve']) if doc['valid_curve'] else None

    def weights_for(self,model):
        if model['weights']:return model['weights']
        return self.archived_weights(model['id'])[0]

    def compact_archive(self,max_groups=48,max_artifacts=48,max_datasets=10):
        with archive_lock(self.cfg.archive_database.with_suffix('.lock')):
            for attempt in range(5):
                try:
                    return self._compact_archive_unlocked(max_groups,max_artifacts,max_datasets)
                except sqlite3.OperationalError as exc:
                    if 'locked' not in str(exc).lower() and 'busy' not in str(exc).lower():
                        raise
                    if getattr(self.db,'atomic_depth',0):raise
                    self.db.rollback()
                    if attempt==4:raise
                    time.sleep(.2*(attempt+1))

    def _compact_archive_unlocked(self,max_groups=48,max_artifacts=48,max_datasets=10):
        """Migración gradual, verificable e idempotente; llamar SOLO desde Research.

        Primero inserta en archivo (dentro de la transacción), después libera
        la copia principal. No toca posiciones, trades TOP o equity global.
        """
        archived=dict(groups=0,trades=0,models=0,datasets=0)
        groups=self.db.execute('''SELECT model_id,stage FROM historical_trades
            GROUP BY model_id,stage ORDER BY model_id LIMIT ?''',(int(max_groups),)).fetchall()
        for key in groups:
            mid,stage=key['model_id'],key['stage']
            rows=[dict(r) for r in self.db.execute('''SELECT * FROM historical_trades
                WHERE model_id=? AND stage=? ORDER BY trade_no''',(mid,stage))]
            raw=json_d(rows).encode('utf-8');payload=zlib.compress(raw,6)
            with self.db:
                self.db.execute('''INSERT INTO archive.hist_batches
                    (model_id,stage,n,sha256,payload,archived_ms) VALUES(?,?,?,?,?,?)
                    ON CONFLICT(model_id,stage) DO NOTHING''',
                    (mid,stage,len(rows),hashlib.sha256(raw).hexdigest(),payload,utc_ms()))
            # El archivo se confirma ANTES de eliminar la copia de origen.
            # Un crash entre ambos pasos deja un duplicado recuperable, no pérdida.
            verified=self._archived_history(mid,stage)
            if len(verified)!=len(rows) or verified!=rows:
                raise RuntimeError('El lote histórico archivado no coincide con su origen')
            with self.db:
                self.db.execute('DELETE FROM historical_trades WHERE model_id=? AND stage=?',(mid,stage))
            archived['groups']+=1;archived['trades']+=len(rows)
        # Sólo descartadas: ninguna red activa queda sin pesos en la base operativa.
        rows=self.db.execute('''SELECT * FROM models
             WHERE status='rejected' AND length(weights)>0
             ORDER BY id LIMIT ?''',(int(max_artifacts),)).fetchall()
        for row in rows:
            raw=json_d({'weights':bytes(row['weights']).hex(),
                        'valid_curve':bytes(row['valid_curve']).hex() if row['valid_curve'] else None}).encode()
            record=json_d({k:row[k] for k in row.keys() if k not in ('weights','valid_curve')}).encode('utf8')
            with self.db:
                self.db.execute('''INSERT OR IGNORE INTO archive.model_records
                    (model_id,sha256,payload,archived_ms) VALUES(?,?,?,?)''',
                    (row['id'],hashlib.sha256(record).hexdigest(),zlib.compress(record,6),utc_ms()))
                self.db.execute('''INSERT OR IGNORE INTO archive.artifacts
                    (model_id,sha256,payload,archived_ms) VALUES(?,?,?,?)''',
                    (row['id'],hashlib.sha256(raw).hexdigest(),zlib.compress(raw,6),utc_ms()))
            wr,cr=self.archived_weights(row['id'])
            if wr!=bytes(row['weights']) or cr!=(bytes(row['valid_curve']) if row['valid_curve'] else None):
                raise RuntimeError('Los pesos archivados no coinciden con los originales')
            saved=self.db.execute('SELECT * FROM archive.model_records WHERE model_id=?',
                                  (row['id'],)).fetchone()
            decoded=zlib.decompress(saved['payload'])
            if hashlib.sha256(decoded).hexdigest()!=saved['sha256'] or decoded!=record:
                raise RuntimeError('Registro completo del modelo no coincide con el original')
            with self.db:
                self.db.execute('UPDATE models SET weights=?,valid_curve=NULL WHERE id=?',(b'',row['id']))
            archived['models']+=1
        # Mantener los dos datasets más recientes en la base operativa para
        # recuperaciones/reproducciones inmediatas; archivar ventanas anteriores.
        rows=self.db.execute('''SELECT id,closed_candles FROM datasets
             WHERE length(closed_candles)>0 AND id NOT IN
                  (SELECT id FROM datasets ORDER BY id DESC LIMIT 2)
             ORDER BY id LIMIT ?''',(int(max_datasets),)).fetchall()
        for row in rows:
            blob=bytes(row['closed_candles'])
            with self.db:
                self.db.execute('''INSERT OR IGNORE INTO archive.datasets
                   (dataset_id,sha256,payload,archived_ms) VALUES(?,?,?,?)''',
                   (row['id'],hashlib.sha256(blob).hexdigest(),blob,utc_ms()))
            if self.archived_dataset(row['id'])!=blob:
                raise RuntimeError('Dataset archivado distinto del original')
            with self.db:
                self.db.execute('UPDATE datasets SET closed_candles=? WHERE id=?',(b'',row['id']))
            archived['datasets']+=1
        return archived

    def iter_all_historical_trades(self):
        """Exporta filas históricas originales estén donde estén, sin duplicarlas."""
        for batch in self.db.execute('SELECT model_id,stage FROM archive.hist_batches ORDER BY model_id,stage'):
            yield from self._archived_history(batch['model_id'],batch['stage'])
        for row in self.db.execute('''SELECT h.* FROM historical_trades h
            LEFT JOIN archive.hist_batches a ON a.model_id=h.model_id AND a.stage=h.stage
            WHERE a.model_id IS NULL ORDER BY h.model_id,h.stage,h.trade_no'''):
            yield dict(row)
