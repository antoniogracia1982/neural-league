"""Restore *only* the V5.6.1 laboratory datasets from a user-owned ZIP.

No dependencies. The application MUST be stopped before this operation.
Does not restore stale PID/worker/control files or the machine-specific .venv.
"""
from __future__ import annotations
import argparse
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

REQUIRED = (
    'data/neural_laboratory.sqlite3',
    'data/archive_laboratory.sqlite3',
    'data/laboratory_tape_BTCUSDC_5m.sqlite3',
    'data/laboratory_settings.json',
)


def restore(archive:Path,root:Path,replace:bool=False)->list[str]:
    root=root.resolve()
    data=root/'data';data.mkdir(parents=True,exist_ok=True)
    results=[]
    with ZipFile(archive) as z:
        originals={}
        for name in REQUIRED:
            matches=[item for item in z.infolist() if not item.is_dir()
                     and (item.filename==name or item.filename.endswith('/'+name))]
            if len(matches)!=1:
                raise ValueError(f'Se esperaba un único {name}, encontrados {len(matches)}')
            originals[name]=matches[0]
        for name,item in originals.items():
            dest=data/Path(name).name
            if dest.exists() and not replace:
                results.append(f'CONSERVADO: {dest.name} (ya existe)')
                continue
            fd,temp=tempfile.mkstemp(prefix='.'+dest.name+'.',suffix='.new',dir=str(data))
            try:
                with os.fdopen(fd,'wb') as out,z.open(item) as inp:
                    shutil.copyfileobj(inp,out,2*1024*1024)
                if dest.exists():
                    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
                    backup=dest.with_name(dest.name+'.backup_'+stamp)
                    dest.replace(backup)
                    results.append(f'RESPALDO: {backup.name}')
                os.replace(temp,dest)
                results.append(f'RESTAURADO: {dest.name} ({item.file_size:,} bytes)')
            finally:
                Path(temp).unlink(missing_ok=True)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_v561',type=Path,help='ZIP original V5.6.1 que contiene data/ y logs/')
    parser.add_argument('--reemplazar',action='store_true',help='Guardar copia y sustituir estado actual')
    args=parser.parse_args()
    if not args.zip_v561.is_file():parser.error('No existe el ZIP suministrado')
    print('IMPORTANTE: ejecuta esto con Neural League COMPLETAMENTE DETENIDO.\n')
    for line in restore(args.zip_v561,Path(__file__).resolve().parent,args.reemplazar):
        print(line)
    print('\nListo. Ejecuta iniciar_windows.bat y continúa BINANCE LABORATORIO.')

if __name__=='__main__': main()
