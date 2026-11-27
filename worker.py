"""Supervisor V5: 3 procesos aislados para mercado, investigación y gestora IA.
Protección Windows: comprobación de PID con API nativa en runtime.py.
"""
import argparse
import os
# Redes pequeñas PPO: impedir que BLAS abra hilos excesivos por proceso.
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import subprocess
import sys
import time
import traceback
from pathlib import Path
from config import Config,DATA
from runtime import status,save_telemetry,control,command,read_json
from storage_v5 import StorageV5,utc_ms
from processes import paper_loop,research_loop,manager_loop
from laboratory import run_laboratory


def locked_main():
    lock=DATA/'worker.lock'
    h=open(lock,'a+b');h.seek(0);h.write(b'0');h.flush();h.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(h.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except (OSError,IOError):
        print('YA HAY UN MOTOR ABIERTO: se rechaza arranque duplicado',flush=True)
        return 2
    cfg=Config();db=StorageV5(cfg)
    cfg=db.cfg
    db.set_direction(cfg.direction)
    os.environ['BTC_DIRECTION']=cfg.direction
    children={}
    def snapshot(stage,detail,running=True):
        statuses={}
        for name,p in children.items():
            child=read_json(DATA/f'{name}_{cfg.mode}.json')
            child['process_alive']=p.poll() is None
            statuses[name]=child
        ss=dict(pid=os.getpid(),mode=cfg.mode,running=running,stage=stage,detail=detail,
                heartbeat_ms=utc_ms(),children=statuses,
                kill_switch=db.get_meta('kill_switch','0')=='1')
        save_telemetry(DATA/'worker.json',ss)
    try:
        if db.get_meta('kill_switch','0')=='1':
            raise RuntimeError('KILL SWITCH PERSISTENTE: cuenta detenida; restaurar solo tras auditoría manual')
        db.set_meta('paper_ready_v52','0')
        snapshot('INICIO','Preparando procesos')
        for role in (('laboratory',) if cfg.mode=='laboratory' else ('paper','research','manager')):
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--role',role],
              cwd=Path(__file__).resolve().parent,env=os.environ.copy(),
              stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=sys.stderr)
            children[role]=p
            print(f'Proceso {role} PID={p.pid} iniciado',flush=True)
        while not control().get('stop'):
            fallen=[name for name,p in children.items() if p.poll() is not None]
            if fallen and cfg.mode=='laboratory' and fallen==['laboratory'] and children['laboratory'].returncode==0:
                lab_state=read_json(DATA/'laboratory_laboratory.json')
                if lab_state.get('stage')=='FINALIZADO':
                    snapshot('FINALIZADO',lab_state.get('detail','Reproducción cronológica terminada'),False)
                    return 0
            if fallen:
                details=', '.join(f'{name} (salida={children[name].returncode})' for name in fallen)
                raise RuntimeError('Proceso crítico terminado: '+details+'; revisar logs/worker_console.log')
            child=read_json(DATA/f'research_{cfg.mode}.json')
            paper=read_json(DATA/f'paper_{cfg.mode}.json')
            manager=read_json(DATA/f'manager_{cfg.mode}.json')
            lab=read_json(DATA/f'laboratory_{cfg.mode}.json')
            if cfg.mode=='laboratory':
                snapshot(lab.get('stage','ARRANCANDO'),lab.get('detail','preparando laboratorio'))
            else:
                snapshot(paper.get('stage','ARRANCANDO'),
                         f'MERCADO: {paper.get("detail","esperando")} | PPO: {child.get("detail","esperando")} | GESTORA: {manager.get("detail","esperando")}')
            time.sleep(1)
        print('Parada solicitada. Cerrando procesos.',flush=True)
        return 0
    except Exception:
        print(traceback.format_exc(),flush=True)
        snapshot('ERROR','Fallo en proceso; revisar logs',False)
        return 1
    finally:
        command(stop=True)
        for p in children.values():
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:p.kill()
        if db.get_meta('kill_switch','0')=='1':
            snapshot('KILL_SWITCH','Protección de equity global activada',False)
        elif cfg.mode=='laboratory' and read_json(DATA/'laboratory_laboratory.json').get('stage')=='FINALIZADO':
            snapshot('FINALIZADO','Experimento histórico completado; modelos y resultados guardados',False)
        elif control().get('stop') and not any(p.returncode not in (None,0) for p in children.values()):
            snapshot('DETENIDO','Motor detenido',False)
        db.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['paper','research','manager','laboratory'])
    args=parser.parse_args()
    if args.role:
        cfg=Config()
        {'paper':paper_loop,'research':research_loop,'manager':manager_loop,'laboratory':run_laboratory}[args.role](cfg)
    else:
        sys.exit(locked_main())

if __name__=='__main__':main()
