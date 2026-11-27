"""A/B en DOS motores completamente independientes sobre la MISMA cinta Binance.

Ejemplo (solo con cinta histórica descargada y motor detenido):
 python comparar_laboratorios.py --output comparacion_2026

Variante LEGACY: padres TOP8, 35 % mutación, OOS/robustez eliminatorios.
Variante LEARNED: padres diversos y selección por evaluadora prospectiva.
El resto del motor de simulación V5.6 es compartido para comparación justa.
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
import numpy as np
from config import Config,ROOT,DATA

PARAMETERS=('lab_universe_bars','lab_warmup_bars','train_bars','oos_bars',
 'robust_blocks','robust_block_bars','lab_bars_per_tick','lab_tick_seconds',
 'lab_research_every_bars','lab_manager_every_bars','lab_future_horizon_bars',
 'lab_explore_rate','lab_max_research_bars','lab_holdout_fraction')


def _summary(folder,variant,initial_capital):
    dbpath=folder/'data'/'neural_laboratory.sqlite3'
    with sqlite3.connect(str(dbpath)) as conn:
        conn.row_factory=sqlite3.Row
        eq=conn.execute('SELECT candle_ts,equity FROM global_equity ORDER BY candle_ts').fetchall()
        if not eq:raise RuntimeError(f'{variant}: el laboratorio no produjo equity')
        a=np.asarray([float(r['equity']) for r in eq]);w=np.maximum.accumulate(np.concatenate(([initial_capital],a)))
        all_values=np.concatenate(([initial_capital],a))
        last=conn.execute("SELECT v AS value FROM meta WHERE k='lab_bars_processed'").fetchone()
        models=conn.execute('SELECT COUNT(*) FROM models').fetchone()[0]
        approved=conn.execute('SELECT COUNT(*) FROM evaluator_predictions WHERE selected=1').fetchone()[0]
        learned=conn.execute("SELECT COUNT(*) FROM evaluator_predictions WHERE resolution='RESUELTA'").fetchone()[0]
        trades=conn.execute('SELECT COUNT(*) FROM trades').fetchone()[0]
        result=dict(variant=variant,bars=int(last['value']) if last else 0,
          models=models,admissions_eligible=approved,labels_resolved=learned,
          top_closes=trades,final_equity=float(a[-1]),net_pnl=float(a[-1]-initial_capital),
          max_drawdown=float(np.max((w-all_values)/np.maximum(w,1e-12))))
        ho=conn.execute("SELECT v AS value FROM meta WHERE k='lab_holdout_start_ts'").fetchone()
        if ho:
            threshold=int(ho['value'])
            e=conn.execute('SELECT equity FROM global_equity WHERE candle_ts>=? ORDER BY candle_ts',(threshold,)).fetchall()
            prior=conn.execute('SELECT equity FROM global_equity WHERE candle_ts<? ORDER BY candle_ts DESC LIMIT 1',(threshold,)).fetchone()
            base=float(prior['equity']) if prior else initial_capital
            if e:
                b=np.array([base]+[float(r['equity']) for r in e]);pk=np.maximum.accumulate(b)
                result['holdout']=dict(net_pnl=float(b[-1]-b[0]),max_drawdown=float(np.max((pk-b)/np.maximum(pk,1e-12))),bars=len(e))
        return result


def compare(tape,settings,output,fast=True):
    tape=Path(tape).resolve();output=Path(output).resolve()
    if not tape.is_file():raise FileNotFoundError(tape)
    with sqlite3.connect(str(tape)) as source:
        size=int(source.execute('SELECT COUNT(*) FROM klines').fetchone()[0])
        complete=source.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()
        if size!=int(settings['lab_universe_bars']) or not complete or complete[0]!='1':
            raise RuntimeError('La cinta debe estar completa y corresponder al tamaño del experimento')
    if output.exists():raise FileExistsError('El resultado A/B nunca se sobrescribe: '+str(output))
    output.mkdir(parents=True)
    results={}
    # Evitar recursión si --output está dentro del propio proyecto.
    try:excluded_top=output.relative_to(ROOT).parts[0]
    except ValueError:excluded_top=None
    base_ignore=shutil.ignore_patterns('data','logs','.env','.venv','__pycache__','.pytest_cache','*.zip')
    def ignore(src,names):
        ignored=base_ignore(src,names)
        if excluded_top is not None and Path(src).resolve()==ROOT:
            ignored.add(excluded_top)
        return ignored
    for variant in ('legacy','learned'):
        dest=output/variant
        shutil.copytree(ROOT,dest,ignore=ignore)
        (dest/'data').mkdir();(dest/'logs').mkdir()
        cfg=dict(settings)
        if fast:
            cfg['lab_tick_seconds']=0
            cfg['lab_bars_per_tick']=min(10000,max(1000,int(cfg['lab_bars_per_tick'])))
        (dest/'data'/'laboratory_settings.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        with sqlite3.connect(str(tape)) as original,sqlite3.connect(str(dest/'data'/f'laboratory_tape_BTCUSDC_{cfg.get("interval","5m")}.sqlite3')) as copied:
            original.backup(copied)
        env=os.environ.copy();env['BTC_MODE']='laboratory';env['BTC_LAB_VARIANT']=variant
        env['BTC_DIRECTION']=Config(mode='laboratory').direction
        env['BTC_INTERVAL']=cfg.get('interval','5m')
        with (dest/'logs'/'comparacion_console.log').open('w',encoding='utf-8') as log:
            proc=subprocess.run([sys.executable,'worker.py','--role','laboratory'],
                                cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'{variant}: fallo de motor ({proc.returncode}); revisa {dest}/logs/comparacion_console.log')
        results[variant]=_summary(dest,variant,Config(mode='laboratory').global_capital)
        (dest/'RESULTADO.json').write_text(json.dumps(results[variant],indent=2),encoding='utf-8')
    report=dict(tape=str(tape),bars_on_tape=size,
        note='Comparación secuencial de dos carteras independientes en mismo OHLCV; '
             'baseline implementada en el motor V5.6, no ejecutable original V5.5. '
             'No son rentabilidades de trading real; evita reajustar usando el holdout.',
        settings=settings,results=results,
        holdout_difference_net_usdc=(results['learned'].get('holdout',{}).get('net_pnl',0)-
                                     results['legacy'].get('holdout',{}).get('net_pnl',0)))
    (output/'COMPARACION_AB.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tape',type=Path,default=None)
    p.add_argument('--settings',type=Path,default=DATA/'laboratory_settings.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--no-fast',action='store_true')
    args=p.parse_args()
    if args.tape is None:
        opts=json.loads(args.settings.read_text(encoding='utf8')) if args.settings.exists() else {}
        args.tape=DATA/f'laboratory_tape_BTCUSDC_{opts.get("interval","5m")}.sqlite3'
    if args.settings.is_file():settings=json.loads(args.settings.read_text(encoding='utf-8'))
    else:
        c=Config(mode='laboratory')
        settings={k:getattr(c,k) for k in PARAMETERS}
    result=compare(args.tape,settings,args.output,fast=not args.no_fast)
    print(json.dumps(result['results'],indent=2,ensure_ascii=False))
    print('Informe:',args.output.resolve()/'COMPARACION_AB.json')


if __name__=='__main__':main()
