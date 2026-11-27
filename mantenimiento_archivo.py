"""Mantenimiento OFFLINE de la V5.1: archivado verificable y VACUUM opcional.

Solo usar con servidor y motor completamente detenidos. No toca el libro mayor
TOP ni el número de estrategias; se recomienda respaldo conjunto automático.
"""
import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from config import Config,DATA
from runtime import status,alive
from storage_v5 import StorageV5


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('binance','demo'),default='binance')
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--vacuum',action='store_true')
    p.add_argument('--max-rounds',type=int,default=100000)
    args=p.parse_args()
    if args.batch<1:raise ValueError('Batch debe ser positivo')
    pid=status().get('pid')
    if pid and alive(pid):
        sys.exit('ERROR: motor todavía activo. Detenlo antes del mantenimiento.')
    cfg=replace(Config(),mode=args.mode)
    db=StorageV5(cfg)
    try:
        # Backup previo y obligatorio de AMBOS esquemas de SQLite.
        backup_dir=DATA/'backups';backup_dir.mkdir(exist_ok=True)
        name=f'PRE_ARCHIVO_{args.mode}_{int(time.time())}.zip'
        backup=backup_dir/name
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for schema in ('main','archive'):
                path=Path(tmp)/f'{schema}_{args.mode}.sqlite3'
                with sqlite3.connect(str(path)) as dst:db.db.backup(dst,name=schema)
                paths.append(path)
            with zipfile.ZipFile(backup,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
                for path in paths:z.write(path,arcname=path.name)
                z.writestr('LEER.txt','Backup previo al mantenimiento de Neural League 5.1. Restaurar ambas bases juntas.')
        print(f'BACKUP COMPLETO: {backup}',flush=True)
        totals=dict(trades=0,models=0,datasets=0,groups=0)
        for k in range(args.max_rounds):
            r=db.compact_archive(args.batch,args.batch,args.batch)
            for key in totals:totals[key]+=r[key]
            if (k+1)%10==0 or not any(r.values()):print(f'Ronda {k+1}: {r}',flush=True)
            if not any(r.values()):break
        print('Archivado finalizado:',totals,flush=True)
        if args.vacuum:
            print('Compactando la base operativa (VACUUM main); no interrumpir.',flush=True)
            db.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            db.db.execute('VACUUM main')
            db.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            print('VACUUM completado.',flush=True)
        print('Equity global preservada:',db.total_equity(),flush=True)
    finally:db.close()

if __name__=='__main__':main()
