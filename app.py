"""API V5: lectura local, paginación SQL, auditoría y controles PAPER.
Solo escucha 127.0.0.1. No hay endpoints de órdenes reales.
"""
import csv
import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
import json
import hashlib
import threading
import time
from dataclasses import replace
from pathlib import Path
from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import FileResponse,StreamingResponse,HTMLResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask
from config import Config,DATA,LOGS,ROOT
from runtime import status,command,alive
from storage_v5 import StorageV5
from correlation_v502 import CorrelationEngine
from archive_lock import archive_lock
from model_export import build_model_bundle
from laboratory import LaboratoryTape
import evaluator
import research_diagnostics
from equity_history import sampled as sampled_equity
from runtime import save_json

app=FastAPI(title='BTC/USDC Neural League V1.0.0',version='1.0.0',docs_url='/api/docs')
# Revisión del formulario de Laboratorio. El hash de archivos fuerza recarga
# cuando el navegador conserva JavaScript de una instalación anterior.
UI_REVISION='1.0.0'
UI_JS=ROOT/'static/dashboard.js'
UI_CSS=ROOT/'static/style.css'
UI_BUILD=hashlib.sha256(UI_JS.read_bytes()).hexdigest()[:16]
INSTALL_ID=hashlib.sha256(str(ROOT.resolve()).encode('utf8')).hexdigest()[:12]
NO_STORE={'Cache-Control':'no-store, no-cache, max-age=0, must-revalidate',
          'Pragma':'no-cache','Expires':'0'}

class StartRequest(BaseModel):mode:str='binance'
class DirectionRequest(BaseModel):
    mode:str='binance'
    direction:str

class LaboratorySettings(BaseModel):
    interval:str='5m'
    lab_neural_fraction:float=.70
    lab_symbolic_fraction:float=.15
    lab_universe_bars:int=1000000
    lab_warmup_bars:int=30000
    train_bars:int=2000
    oos_bars:int=2000
    robust_blocks:int=8
    robust_block_bars:int=2000
    lab_bars_per_tick:int=1000
    lab_tick_seconds:float=60
    lab_research_every_bars:int=1000
    lab_manager_every_bars:int=12
    lab_future_horizon_bars:int=2000
    lab_explore_rate:float=.20
    lab_max_research_bars:int=200000
    lab_holdout_fraction:float=.15

# Serializa cambios de dirección y arranques, incluso antes del primer latido.
_direction_lock=threading.RLock()
_started_process=None

def laboratory_tape_file():
    from config import DATA
    values=DATA/'laboratory_settings.json'
    interval=json.loads(values.read_text(encoding='utf8')).get('interval','5m') if values.exists() else '5m'
    return DATA/f'laboratory_tape_BTCUSDC_{interval}.sqlite3'

def motor_alive():
    return bool(proc_status()['process_alive'] or
                (_started_process is not None and _started_process.poll() is None))


def store(mode):
    if mode not in ('binance','demo','laboratory'):raise HTTPException(400,'Modo inválido')
    return StorageV5(replace(Config(),mode=mode))


def proc_status():
    s=status();s['process_alive']=alive(s.get('pid'))
    s['age_seconds']=round(max(0,(time.time()*1000-s.get('heartbeat_ms',0))/1000),1)
    s['responding']=bool(s['process_alive'] and s['age_seconds']<12)
    return s

@app.get('/')
def home():
    # HTML y JS siempre identificados con hash real del artefacto instalado.
    # Aunque se reinstale con el mismo número de versión, cambia su URL.
    html=(ROOT/'static/index.html').read_text(encoding='utf8')
    html=html.replace('/static/dashboard.js?v=1.0.0',f'/static/dashboard.js?build={UI_BUILD}')
    html=html.replace('/static/style.css?v=1.0.0',f'/static/style.css?build={hashlib.sha256(UI_CSS.read_bytes()).hexdigest()[:16]}')
    return HTMLResponse(html,headers=NO_STORE)

@app.get('/api/ui-version')
def ui_version():
    return {'version':'1.0.0','ui_revision':UI_REVISION,'build':UI_BUILD,
            'installation_id':INSTALL_ID,
            'required_laboratory_fields':['interval','lab_neural_fraction',
               'lab_symbolic_fraction','lab_universe_bars']}

@app.get('/static/{path:path}')
def static(path:str):
    f=(ROOT/'static'/path).resolve()
    if not f.is_relative_to(ROOT/'static') or not f.is_file():raise HTTPException(404)
    return FileResponse(f,headers=NO_STORE)

@app.get('/api/status')
def status_api():return proc_status()

@app.get('/api/last-error')
def last_error(mode:str='laboratory'):
    """Último error legible de los procesos locales (sin acceso a rutas arbitrarias)."""
    if mode not in ('binance','demo','laboratory'):
        raise HTTPException(400,'Modo inválido')
    roles=('laboratory','research') if mode=='laboratory' else ('paper','research','manager')
    errors=[]
    for role in roles:
        filepath=LOGS/f'{role}_{mode}.jsonl'
        if not filepath.is_file():continue
        # Capar lectura: logs pueden ser grandes tras muchas rondas.
        with filepath.open('rb') as fh:
            fh.seek(0,os.SEEK_END)
            fh.seek(max(0,fh.tell()-131072))
            content=fh.read().decode('utf8','replace')
        for line in content.splitlines():
            try:row=json.loads(line)
            except (ValueError,TypeError):continue
            if row.get('level')=='ERROR':
                errors.append((int(row.get('ts') or 0),role,str(row.get('message') or '')))
    if errors:
        ts,role,message=max(errors,key=lambda item:item[0])
        return {'mode':mode,'source':role,'ts':ts,'error':message[-7000:]}
    return {'mode':mode,'source':None,'error':'Sin errores registrados para esta modalidad.'}


@app.get('/api/config')
def config_api(mode:str='binance'):
    db=store(mode)
    try:
        c=db.cfg
        direction_locked=db.direction_locked() or motor_alive()
    finally:db.close()
    return dict(version='1.0.0',mode=c.mode,symbol=c.symbol,direction=c.direction,direction_locked=direction_locked,universe_bars=(c.lab_universe_bars if mode=='laboratory' else 200000),random_historical_blocks=c.robust_blocks,robustness_block_bars=c.robust_block_bars,history_bars=c.history_bars,
                train_bars=c.train_bars,oos_bars=c.oos_bars,
                round_seconds=c.round_seconds,manager_seconds=c.manager_seconds,
                candidates_per_round=c.candidates_per_round,model='PPO + gestora contrafactual',counterfactual_horizon_bars=c.manager_horizon_bars,
                max_active=c.max_active,max_shadow=c.max_shadow,strategy_capital=c.strategy_capital,
                entry_usdc=c.entry_usdc,global_capital=c.global_capital,global_floor=c.global_floor,
                max_dd=c.max_dd,taker=c.taker,max_corr=c.max_corr,simulated_only=True,
                candidate_rotation=c.candidate_rotation,archive_database=c.archive_database.name,
                correlation_recent_bars=c.correlation_recent_bars,
                correlation_structural_bars=c.correlation_structural_bars,
                correlation_min_recent=c.correlation_min_recent,
                correlation_min_structural=c.correlation_min_structural,
                correlation_min_robust=c.correlation_min_robust,
                portfolio_min_common_bars=c.portfolio_min_common_bars,
                portfolio_min_coverage=c.portfolio_min_coverage,
                lab_bars_per_tick=c.lab_bars_per_tick,lab_tick_seconds=c.lab_tick_seconds,
                lab_future_horizon_bars=c.lab_future_horizon_bars,
                ppo_workers=min(4,max(1,int(os.environ.get('BTC_PPO_WORKERS','1')))),
                policy_cache_models=int(os.environ.get('BTC_POLICY_CACHE_MODELS','256')),
                cf_account_cache=int(os.environ.get('BTC_CF_ACCOUNT_CACHE','1024')),
                sqlite_cache_kb=int(os.environ.get('BTC_SQLITE_CACHE_KB','8192')),
                performance_profiler=os.environ.get('BTC_PROFILE_ENABLED','0'),
                eval_overlap_weights_experimental=os.environ.get('BTC_EVAL_OVERLAP_WEIGHTING','0'),
                manager_priority=['rentabilidad_neta_esperada','evidencia_estadistica','supervivencia','aportacion_marginal_cartera','diversificacion'])

@app.get('/api/laboratory/config')
def laboratory_settings():
    c=store('laboratory')
    try:
        cfg=c.cfg
        cols=LaboratorySettings.model_fields
        values={key:getattr(cfg,key) for key in cols}
        locked=bool(motor_alive() or c.db.execute('SELECT 1 FROM rounds LIMIT 1').fetchone())
        tape=laboratory_tape_file()
        if tape.exists():
            with sqlite3.connect(str(tape)) as conn:
                exists=conn.execute("SELECT name FROM sqlite_master WHERE name='klines'").fetchone()
                if exists and conn.execute('SELECT 1 FROM klines LIMIT 1').fetchone():locked=True
        return dict(**values,locked=locked)
    finally:c.close()

@app.post('/api/laboratory/config')
def laboratory_settings_save(req:LaboratorySettings):
    if motor_alive():raise HTTPException(409,'Detén todos los procesos para configurar')
    cfg=DATA/'laboratory_settings.json'
    old=cfg.read_bytes() if cfg.exists() else None
    # No modificar un universo parcial o una liga ya existente.
    db=store('laboratory')
    try:
        if db.db.execute('SELECT 1 FROM rounds LIMIT 1').fetchone():
            raise HTTPException(409,'El laboratorio ya tiene rondas; reinícialo para otra configuración científica')
    finally:db.close()
    for tape in DATA.glob('laboratory_tape_BTCUSDC_*.sqlite3'):
        with sqlite3.connect(str(tape)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='klines'").fetchone() and conn.execute('SELECT 1 FROM klines LIMIT 1').fetchone():
                raise HTTPException(409,'Histórico descargado: debes continuar con su configuración original')
    try:
        save_json(cfg,req.model_dump())
        candidate=store('laboratory')
        candidate.close()
    except Exception as exc:
        if old is None:cfg.unlink(missing_ok=True)
        else:cfg.write_bytes(old)
        raise HTTPException(400,str(exc))
    return dict(ok=True,message='Configuración de BINANCE LABORATORIO guardada; sin activar exchange')

class LaboratoryResetRequest(BaseModel):
    confirmation:str

@app.post('/api/laboratory/reset')
def reset_laboratory(req:LaboratoryResetRequest):
    if req.confirmation!='BORRAR_LABORATORIO':
        raise HTTPException(400,'Debes confirmar BORRAR_LABORATORIO para eliminar los datos locales')
    if motor_alive():raise HTTPException(409,'Debes detener el motor antes de reiniciar')
    # No se borran NUNCA DEMO ni BINANCE REAL. Solo bases aisladas de LAB.
    import shutil
    for base in ('neural_laboratory.sqlite3','archive_laboratory.sqlite3'):
        for suffix in ('','-wal','-shm'):
            (DATA/(base+suffix)).unlink(missing_ok=True)
    for tape in DATA.glob('laboratory_tape_BTCUSDC_*.sqlite3*'):
        tape.unlink(missing_ok=True)
    # Configuración permanece para poder editarla sin volver a introducir todo.
    return dict(ok=True,message='Datos del laboratorio eliminados. Configuración editable. Las otras modalidades permanecen intactas.')

@app.get('/api/laboratory/status')
def laboratory_status():
    db=store('laboratory')
    try:
        tape=laboratory_tape_file()
        available=0
        if tape.exists():
            with sqlite3.connect(str(tape)) as conn:
                if conn.execute("SELECT name FROM sqlite_master WHERE name='klines'").fetchone():
                    available=int(conn.execute('SELECT COUNT(*) FROM klines').fetchone()[0])
        processed=int(db.get_meta('lab_bars_processed','0'))
        holdout=int(db.get_meta('lab_holdout_start_ts','0'))
        holdout_result=None
        if holdout:
            rr=db.db.execute('''SELECT candle_ts,equity FROM global_equity
                      WHERE candle_ts>=? ORDER BY candle_ts''',(holdout,)).fetchall()
            if rr:
                import numpy as np
                eq=np.asarray([r['equity'] for r in rr],dtype=float)
                initial=db.db.execute('SELECT equity FROM global_equity WHERE candle_ts<? ORDER BY candle_ts DESC LIMIT 1',(holdout,)).fetchone()
                initial=float(initial['equity']) if initial else db.cfg.global_capital
                full=np.concatenate(([initial],eq))
                peak=np.maximum.accumulate(full)
                holdout_result=dict(bars=len(rr),net_usdc=float(eq[-1]-initial),
                                    drawdown=float(np.max((peak-full)/np.maximum(peak,1e-8))),
                                    equity_end=float(eq[-1]))
        return dict(interval=db.cfg.interval,neural_fraction=db.cfg.lab_neural_fraction,symbolic_fraction=db.cfg.lab_symbolic_fraction,parametric_fraction=max(0.0,1.-db.cfg.lab_neural_fraction-db.cfg.lab_symbolic_fraction),universe_requested=db.cfg.lab_universe_bars,downloaded=available,
                    virtual_ts=int(db.get_meta('lab_cursor_ts','0')),bars_processed=processed,
                    total_replay=max(0,available-db.cfg.lab_warmup_bars),
                    evaluator=evaluator.overview(db),
                    diagnostics=evaluator.diagnostics(db),holdout=holdout_result,
                    holdout_start_ts=int(db.get_meta('lab_holdout_start_ts','0')),
                    families=db.db.execute('SELECT COUNT(DISTINCT parent_id) FROM lineage_v56 WHERE parent_id IS NOT NULL').fetchone()[0],
                    top=len(db.active()),shadow=len(db.shadow_models()))
    finally:db.close()

@app.get('/api/laboratory/diagnostics')
def laboratory_diagnostics():
    db=store('laboratory')
    try:return research_diagnostics.report(db)
    finally:db.close()

@app.get('/api/laboratory/predictions')
def laboratory_predictions(limit:int=Query(50,ge=1,le=500),offset:int=Query(0,ge=0)):
    db=store('laboratory')
    try:
        total=db.db.execute('SELECT COUNT(*) FROM evaluator_predictions').fetchone()[0]
        rows=db.db.execute('''SELECT model_id,decision_ts,due_ts,selected,selection_reason,origin,
              ancestor_similarity,legacy_approved,forecast_json,actual_net,actual_dd,actual_stability,
              actual_success,actual_trades,resolution,predictor_version
              FROM evaluator_predictions ORDER BY model_id DESC LIMIT ? OFFSET ?''',(limit,offset)).fetchall()
        data=[]
        for r in rows:
            d=dict(r);d['forecast']=json.loads(d.pop('forecast_json'));data.append(d)
        return dict(total=total,rows=data,limit=limit,offset=offset)
    finally:db.close()

@app.post('/api/config/direction')
def direction_api(req:DirectionRequest):
    with _direction_lock:
        if motor_alive():raise HTTPException(409,'Detén el motor antes de cambiar la dirección.')
        db=store(req.mode)
        try:
            try:db.set_direction(req.direction)
            except ValueError as exc:raise HTTPException(409,str(exc))
            return dict(ok=True,direction=db.cfg.direction,message='Dirección guardada en la liga actual.')
        finally:db.close()

@app.post('/api/start')
def start_api(req:StartRequest):
    with _direction_lock:
        return _start(req)

def _start(req:StartRequest):
    global _started_process
    if req.mode not in ('binance','demo','laboratory'):raise HTTPException(400,'Modo inválido')
    if motor_alive():raise HTTPException(409,'El motor ya está en marcha')
    db=store(req.mode)
    try:
        if db.get_meta('kill_switch','0')=='1':
            raise HTTPException(423,'Kill switch activado. No se rearma automáticamente.')
        direction=db.cfg.direction
        db.set_direction(direction)
    finally:db.close()
    command(stop=False,train_now=False)
    out=(LOGS/'worker_console.log').open('a',encoding='utf8')
    opts={}
    if os.name=='nt':
        opts['creationflags']=(getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)|
                               getattr(subprocess,'DETACHED_PROCESS',0))
    else:opts['start_new_session']=True
    env=os.environ.copy();env['BTC_MODE']=req.mode;env['BTC_DIRECTION']=direction
    env['BTC_INTERVAL']=(json.loads((DATA/'laboratory_settings.json').read_text(encoding='utf8')).get('interval','5m') if req.mode=='laboratory' and (DATA/'laboratory_settings.json').exists() else '5m')
    try:
        p=subprocess.Popen([sys.executable,str(ROOT/'worker.py')],cwd=str(ROOT),env=env,
               stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
               close_fds=True,**opts)
    finally:out.close()
    _started_process=p
    threading.Thread(target=p.wait,daemon=True).start()
    return dict(ok=True,pid=p.pid,message=('Laboratorio cronológico solicitado' if req.mode=='laboratory' else 'Motor solicitado; consulta los 3 procesos'))

@app.post('/api/stop')
def stop_api():
    command(stop=True)
    return dict(ok=True,message='Parada solicitada')

@app.post('/api/train-now')
def new_round():
    if not proc_status()['process_alive']:raise HTTPException(409,'Motor apagado')
    if proc_status().get('mode')=='laboratory':raise HTTPException(409,'La investigación del laboratorio se programa por velas virtuales')
    command(train_now=True)
    return dict(ok=True,message='Nueva ronda PPO solicitada')

@app.get('/api/snapshot')
def snapshot(mode:str='binance'):
    db=store(mode)
    try:
        d=db.overview()
        d['worker']=proc_status()
        if mode=='laboratory':
            d['evaluator']=evaluator.overview(db)
            d['virtual_ts']=int(db.get_meta('lab_cursor_ts','0'))
        d['equity_series']=sampled_equity(db)
        d['quotes']=[dict(r) for r in db.db.execute('''SELECT ts,bid,ask FROM quotes
                  ORDER BY ts DESC LIMIT 180''')][::-1]
        d['top']=[dict(r) for r in db.db.execute('''SELECT id,status,val_pnl,equity,
                  observed_bars,paper_closed,activated_ms FROM models WHERE status='active'
                  ORDER BY observed_bars DESC, id DESC LIMIT 20''')]
        return d
    finally:db.close()

@app.get('/api/list/{table}')
def list_api(table:str,mode:str='binance',limit:int=Query(25,ge=1,le=100),
             offset:int=Query(0,ge=0),status_filter:str='all',search:str='',model_id:int|None=None,
             sort:str='id',direction:str='desc'):
    db=store(mode)
    try:
        try:return db.page(table,limit,offset,status=status_filter,search=search,model_id=model_id,sort=sort,direction=direction)
        except ValueError:raise HTTPException(400,'Listado no permitido')
    finally:db.close()


@app.get('/api/correlation')
def correlations(mode:str='binance',limit:int=Query(25,ge=1,le=100),
                 offset:int=Query(0,ge=0)):
    db=store(mode)
    try:
        top=list(db.active())
        shadow=list(db.shadow_models())
        top_ids=[m['id'] for m in top]
        shadow_ids=[m['id'] for m in shadow]
        corr=CorrelationEngine(db)
        top_matrix=corr.matrix(top_ids)
        # La matriz SHADOW se limita a las ventanas PAPER/OOS 288/2000 para
        # no calcular 3.160 pares × 18.000 observaciones en cada carga UI.
        # El análisis de robustez completo permanece activo en TOP/candidatas/gestora.
        shadow_matrix=corr.matrix(shadow_ids,include_robust=False)
        pairs=[]
        for matrix in (top_matrix,shadow_matrix):
            cells=matrix['cells']
            for i in range(len(cells)):
                for j in range(i+1,len(cells)):
                    cell=cells[i][j]
                    if cell is not None:pairs.append(cell)
        recent_values=[x['recent']['pearson'] for x in pairs if x.get('recent')]
        structural_values=[x['structural']['pearson'] for x in pairs if x.get('structural')]
        robust_values=[x['robustness']['pearson'] for x in pairs if x.get('robustness')]
        exposure=corr.portfolio_exposure()
        portfolio=dict(exposure)
        portfolio.update(
            pairs=len(pairs),
            high_corr_090=sum(v>=.90 for v in recent_values),
            high_corr_095=sum(v>=.95 for v in recent_values),
            negative_pairs=sum(v<0 for v in recent_values),
            mean_recent_pearson=(sum(recent_values)/len(recent_values) if recent_values else None),
            mean_structural_pearson=(sum(structural_values)/len(structural_values) if structural_values else None),
            mean_robustness_pearson=(sum(robust_values)/len(robust_values) if robust_values else None),
            mean_loss_overlap=(sum(x.get('loss_overlap',0.) for x in pairs)/len(pairs) if pairs else None))
        total=int(db.db.execute("SELECT COUNT(*) n FROM models WHERE status IN ('qualified','shadow','retired')").fetchone()['n'])
        rows=db.db.execute("""SELECT id,status,val_pnl,val_trades FROM models
              WHERE status IN ('qualified','shadow','retired') ORDER BY id DESC LIMIT ? OFFSET ?""",
              (limit,offset)).fetchall()
        candidates=[]
        for m in rows:
            summary=corr.against(m['id'],top_ids)
            candidates.append(dict(m)|summary)
        return dict(top=top_matrix,shadow=shadow_matrix,portfolio=portfolio,
                    candidates=candidates,total=total,limit=limit,offset=offset,
                    duplicate_limit=db.cfg.max_corr,
                    manager_feature='Pearson firmado 288/2000 + robustez 9 segmentos + solapamiento de pérdidas + exposición',
                    active=len(top_ids),shadow_count=len(shadow_ids))
    finally:db.close()

@app.get('/api/correlation/model/{mid}')
def model_correlation(mid:int,mode:str='binance'):
    db=store(mode)
    try:
        if db.model(mid) is None:raise HTTPException(404,'Modelo no encontrado')
        ids=[m['id'] for m in db.active() if m['id']!=mid]
        engine=CorrelationEngine(db)
        pairs=[]
        for other in ids:
            result=engine.pair(mid,other)
            if result:pairs.append(dict(reference_id=other,**result))
        pairs.sort(key=lambda r:r.get('max_similarity',r.get('similarity',0.)),reverse=True)
        return dict(model_id=mid,summary=engine.against(mid,ids),pairs=pairs)
    finally:db.close()

@app.get('/api/models/{mid}/download')
def download_model(mid:int,mode:str='binance'):
    """Descarga el modelo exacto para inspección externa, sin alterar SQLite."""
    db=store(mode)
    try:
        try:content=build_model_bundle(db,mid,ROOT)
        except KeyError:raise HTTPException(404,'Modelo no encontrado')
        except RuntimeError as exc:raise HTTPException(409,str(exc))
    finally:db.close()
    filename=f'NeuralLeague_modelo_{mid}_{mode}.zip'
    return StreamingResponse(io.BytesIO(content),media_type='application/zip',
           headers={'Content-Disposition':f'attachment; filename="{filename}"',
                    'Cache-Control':'no-store'})

@app.get('/api/models/{mid}')
def model_detail(mid:int,mode:str='binance'):
    db=store(mode)
    try:
        m=db.model(mid)
        if not m:raise HTTPException(404,'Modelo no encontrado')
        data={k:m[k] for k in m.keys() if k not in ('weights','valid_curve')}
        arch=json.loads(m['architecture']);data['policy_type']=arch.get('policy_type','neural')
        if data['policy_type']=='symbolic':
            from symbolic import SymbolicPolicy,formula_text,node_size
            symbol=SymbolicPolicy.unpack(db.weights_for(m),int(arch['window'])*5+5,int(arch['hidden']))
            data['symbolic_formula']=formula_text(symbol.tree)
            data['symbolic_nodes']=node_size(symbol.tree)
        data['accounts']=db.model_accounts(mid)
        data['positions_top']=[dict(r) for r in db.db.execute('SELECT * FROM positions WHERE model_id=?',(mid,))]
        data['positions_shadow']=[dict(r) for r in db.db.execute('SELECT * FROM shadow_positions WHERE model_id=?',(mid,))]
        data['membership']=[dict(r) for r in db.db.execute('''SELECT * FROM membership_events
                                 WHERE model_id=? ORDER BY id DESC LIMIT 40''',(mid,))]
        return data
    finally:db.close()

@app.get('/api/models/{mid}/robustness')
def model_robustness(mid:int,mode:str='binance'):
    db=store(mode)
    try:
        if db.model(mid) is None:raise HTTPException(404,'Modelo no encontrado')
        data=db.robustness_detail(mid)
        if data is None:
            return dict(model_id=mid,available=False,
                message='Sin prueba adicional: modelo legado no aprobado por OOS o evaluación incompleta.')
        return dict(data,available=True)
    finally:db.close()

@app.get('/api/models/{mid}/robustness.csv')
def model_robustness_csv(mid:int,mode:str='binance'):
    from storage import unpack_curve
    db=store(mode)
    try:
        row=db.db.execute('SELECT stitched_curve FROM robustness_summary WHERE model_id=?',(mid,)).fetchone()
        if row is None:raise HTTPException(404,'No hay curva de robustez para este modelo')
        curve=unpack_curve(row['stitched_curve'])
        out=io.StringIO();w=csv.writer(out);w.writerow(('indice_vela_virtual','equity_virtual_usdc'))
        for i,value in enumerate(curve,1):w.writerow((i,float(value)))
        content=out.getvalue()
    finally:db.close()
    return StreamingResponse(iter([('\ufeff'+content).encode('utf-8')]),media_type='text/csv',
          headers={'Content-Disposition':f'attachment;filename=modelo_{mid}_robustez.csv'})

@app.get('/api/models/{mid}/equity-by-trade')
def model_trade_equity(mid:int,mode:str='binance',stage:str='oos',
                       limit:int=Query(25,ge=1,le=100),offset:int=Query(0,ge=0)):
    if stage not in ('train','oos','shadow','paper'):
        raise HTTPException(400,'Etapa inválida')
    db=store(mode)
    try:
        try:
            data=db.trade_equity(mid,stage)
            all_trades=data.pop('trades');pts=data['points']
            # Evitar enviar 10.000 puntos por actualización.
            if len(pts)>800:
                stride=max(1,len(pts)//799)
                data['points']=(pts[::stride]+[pts[-1]])[:800]
            data['trades']=all_trades[offset:offset+limit]
            data['total']=len(all_trades)
            data['offset']=offset;data['limit']=limit
            return data
        except KeyError:raise HTTPException(404,'Modelo no encontrado')
        except RuntimeError as exc:raise HTTPException(409,str(exc))
    finally:db.close()

@app.get('/api/models/{mid}/equity-by-trade.csv')
def trade_equity_csv(mid:int,mode:str='binance',stage:str='oos'):
    db=store(mode)
    try:
        d=db.trade_equity(mid,stage)
        cols=('trade_no','opened_ts','closed_ts','side','entry','exit','qty','notional',
              'gross','net','costs','equity','equity_marked','reason')
        out=io.StringIO();w=csv.writer(out);w.writerow(cols)
        for t in d['trades']:w.writerow([t.get(c) for c in cols])
        data=out.getvalue()
    except RuntimeError as exc:raise HTTPException(409,str(exc))
    finally:db.close()
    return StreamingResponse(iter([('\ufeff'+data).encode('utf-8')]),media_type='text/csv',
              headers={'Content-Disposition':f'attachment;filename=modelo_{mid}_{stage}.csv'})

@app.get('/api/export/{table}')
def export_csv(table:str,mode:str='binance'):
    allowed={'models','rounds','datasets','trades','shadow_trades','historical_trades','historical_replays',
             'positions','shadow_positions','executions','decisions','shadow_decisions','observations',
             'shadow_observations','global_equity','events','membership_events','portfolio_events',
             'manager_requests','manager_samples','manager_weights','manager_scores','selection_correlations',
             'candidate_pool','candidate_reviews','manager_portfolio_decisions','paper_corr_cache','oos_corr_cache','counterfactuals','counterfactual_weights','cf_horizon_results','cf_horizon_weights','robustness_summary','robustness_segments'}
    allowed.update({'evaluator_predictions','evaluator_models','lineage_v56'})
    if table not in allowed:raise HTTPException(400,'Tabla no exportable')
    def rows():
        db=store(mode)
        try:
            names=[r['name'] for r in db.db.execute(f'PRAGMA table_info({table})')
                   if r['name'] not in ('weights','valid_curve','observation','closed_candles','data','stitched_curve','returns_blob')]
            buff=io.StringIO();writer=csv.writer(buff);writer.writerow(names)
            yield ('\ufeff'+buff.getvalue()).encode('utf-8')
            records=(db.iter_all_historical_trades() if table=='historical_trades' else
                     db.db.execute(f'SELECT {",".join(names)} FROM {table}'))
            for r in records:
                buff=io.StringIO();csv.writer(buff).writerow([r[k] for k in names]);yield buff.getvalue().encode('utf-8')
        finally:db.close()
    return StreamingResponse(rows(),media_type='text/csv',
                 headers={'Content-Disposition':f'attachment;filename={table}_{mode}_v5.csv'})

@app.get('/api/backup')
def backup(mode:str='binance'):
    """COPIA INTEGRAL: ambos SQLite consistentes, no solo la base operativa.

    Se entregan en un mismo ZIP con manifiesto SHA256 y firma de riesgo.
    """
    if mode=='laboratory' and motor_alive():
        raise HTTPException(409,'Pausa laboratorio antes de descargar la copia íntegra')
    db=store(mode)
    tmp=Path(tempfile.mkdtemp(prefix='neural_v56_backup_'))
    try:
        # La migración entre bases y las dos instantáneas se serializan mediante
        # el mismo mutex inter-proceso; ningún lote puede quedar a medias.
        with archive_lock(db.cfg.archive_database.with_suffix('.lock')):
            for schema,filename in [('main',f'neural_{mode}.sqlite3'),
                                    ('archive',f'archive_{mode}.sqlite3')]:
                with sqlite3.connect(str(tmp/filename)) as dest:
                    db.db.backup(dest,name=schema)
        if mode=='laboratory':
            if motor_alive():raise HTTPException(409,'Pausa el laboratorio para una copia íntegra consistente')
            tape=laboratory_tape_file()
            if tape.exists():
                with sqlite3.connect(str(tape)) as source,sqlite3.connect(str(tmp/tape.name)) as dst:
                    source.backup(dst)
            settings=DATA/'laboratory_settings.json'
            if settings.exists():
                import shutil
                shutil.copy2(settings,tmp/settings.name)
        entries={}
        for f in sorted(tmp.glob('*.sqlite3')):
            entries[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        manifest=dict(version='1.0.0',mode=mode,created_ms=int(time.time()*1000),
                      files_sha256=entries,risk_signature=db.cfg.risk_signature,
                      warning='Restaurar las dos bases juntas; SHADOW y TOP no deben reiniciarse.')
        (tmp/'MANIFIESTO.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        out=tmp/f'NEURAL_LEAGUE_5_6_BACKUP_{mode}.zip'
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for f in sorted(tmp.iterdir()):
                if f!=out:z.write(f,arcname=f.name)
    except Exception:
        import shutil
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    finally:db.close()
    def clean():
        import shutil
        shutil.rmtree(tmp,ignore_errors=True)
    return FileResponse(out,filename=out.name,media_type='application/zip',
                        background=BackgroundTask(clean))

if __name__=='__main__':
    import uvicorn
    cfg=Config()
    if cfg.host not in ('127.0.0.1','localhost'):
        raise RuntimeError('Este dashboard solo se expone en localhost')
    uvicorn.run(app,host=cfg.host,port=cfg.port)
