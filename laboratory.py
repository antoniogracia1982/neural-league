"""BINANCE LABORATORIO: reproducción cronológica con reloj virtual.

Descarga datos de futuros USD-M (solo lectura) a una B.D. AISLADA que NO se
adjunta a SQLite de la liga. Investigación y predicciones solo reciben copias
truncadas al reloj virtual. Las etiquetas maduran después de su due_ts.

La velocidad virtual es independiente de la cadencia de investigación.
Sin órdenes de exchange. Las ejecuciones son estimaciones OHLCV, no fills reales.
"""
import json
import sqlite3
import time
from collections import deque
import numpy as np
from config import DATA,LOGS,Config
from market import BinanceMarket,MarketError,BAR_MS,quote_from_close
from runtime import command,control
from storage_v5 import StorageV5
from processes import (log,state,is_stopping,research_round,update_marks,
                       execute_model,model_action)
from manager import PortfolioManager
from neural import market_observation
from simulator import ACTIONS
import counterfactual as cf
import evaluator
from optimization import PROFILE, POLICIES


class LaboratoryTape:
    def __init__(self,cfg,filepath=None):
        self.cfg=cfg
        self.path=filepath or DATA/f'laboratory_tape_BTCUSDC_{cfg.interval}.sqlite3'
        self.db=sqlite3.connect(str(self.path),isolation_level=None,timeout=30)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA busy_timeout=60000')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS klines(
           ts INTEGER PRIMARY KEY,open REAL,high REAL,low REAL,close REAL,volume REAL);
           CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        ''')

    def close(self):self.db.close()

    def meta(self,key,default=None):
        r=self.db.execute('SELECT value FROM metadata WHERE key=?',(key,)).fetchone()
        return r['value'] if r else default

    def set_meta(self,key,value):
        self.db.execute('''INSERT INTO metadata(key,value) VALUES(?,?)
                   ON CONFLICT(key) DO UPDATE SET value=excluded.value''',(key,str(value)))

    def count(self):return int(self.db.execute('SELECT COUNT(*) n FROM klines').fetchone()['n'])

    def download(self,feed=None,on_progress=None):
        """Descarga hacia atrás desde la última vela CERRADA de la sesión inicial.
        Un reinicio usa el MISMO ancla, no agrega datos que antes eran futuro.
        """
        feed=feed or BinanceMarket(self.cfg)
        target=int(self.cfg.lab_universe_bars)
        existing=self.meta('requested_bars')
        if existing is not None and int(existing)!=target:
            raise RuntimeError('Tamaño del histórico distinto del laboratorio persistido: usa reinicio explícito')
        last_ts=self.meta('anchor_ts')
        if last_ts is None:
            now=int(time.time()*1000)
            # El ancla semanal de Binance comienza el lunes, no el jueves
            # que resulta de dividir milisegundos Unix entre 7 días.
            # Usar la apertura REAL de la última vela CERRADA del exchange.
            latest=feed.get('/fapi/v1/klines',{'symbol':self.cfg.symbol,
                                                'interval':self.cfg.interval,'limit':3})
            closed=[r for r in latest if int(r[6])<now-2000]
            if not closed:raise MarketError('Binance no devolvió una vela cerrada para anclar el laboratorio')
            last_ts=int(closed[-1][0])
            self.set_meta('requested_bars',target)
            self.set_meta('anchor_ts',last_ts)
            self.set_meta('symbol',self.cfg.symbol)
            self.set_meta('interval',self.cfg.interval)
        else:last_ts=int(last_ts)
        if self.meta('symbol')!=self.cfg.symbol or self.meta('interval')!=self.cfg.interval:
            raise RuntimeError('Ticker o temporalidad incompatible con el archivo histórico')
        rows=self.count()
        if rows>target:raise RuntimeError('El archivo tiene más velas que la configuración fijada')
        # La frontera temporal se fija por timestamp, no por la hora de una nueva ejecución.
        while rows<target:
            if control().get('stop'):raise InterruptedError('Descarga pausada por el usuario')
            oldest=self.db.execute('SELECT MIN(ts) v FROM klines').fetchone()['v']
            end_ms=int(oldest)-1 if oldest is not None else last_ts+BAR_MS-1
            limit=min(1500,target-rows)
            raw=feed.get('/fapi/v1/klines',{
                'symbol':self.cfg.symbol,'interval':self.cfg.interval,
                'limit':limit,'endTime':end_ms})
            if not raw:
                raise MarketError(f'Binance solo ha entregado {rows:,} velas de {target:,}. '
                                  'El símbolo no dispone de 1M si es demasiado reciente; '
                                  'reduce BTC_LAB_UNIVERSE_BARS en un laboratorio nuevo.')
            payload=[]
            for r in raw:
                ts=int(r[0])
                if ts<=last_ts and int(r[6]) < int(time.time()*1000)-2000:
                    payload.append((ts,*[float(r[i]) for i in (1,2,3,4,5)]))
            if not payload:raise MarketError('Binance devolvió velas incompletas o fuera del período')
            with self.db:
                self.db.executemany('''INSERT OR IGNORE INTO klines
                      (ts,open,high,low,close,volume) VALUES(?,?,?,?,?,?)''',payload)
            new_count=self.count()
            if new_count<=rows:raise MarketError('Paginación sin progreso: histórico incompleto')
            rows=new_count
            if on_progress:on_progress(rows,target)
            # Velas 1.500 por solicitud: moderar el peso de API pública de
            # futuros Binance. Nunca acelerar descargas para ganar throughput.
            if rows<target:time.sleep(.35)
        # Verificar continuidad INTEGRAL mediante streaming, sin cargar 1M dicts.
        prev=None;n=0
        for row in self.db.execute('SELECT ts FROM klines ORDER BY ts'):
            ts=int(row['ts']);n+=1
            if prev is not None and ts-prev!=BAR_MS:
                raise MarketError(f'Hueco en el histórico Binance entre {prev} y {ts}; no se rellena con datos inventados')
            prev=ts
        if n!=target or prev!=last_ts:
            raise MarketError(f'Histórico inválido: {n:,}/{target:,} velas o última vela inesperada')
        self.set_meta('complete','1')
        return n

    def _rows(self,query,params):return [dict(r) for r in self.db.execute(query,params)]

    def at_offset(self,index):
        r=self.db.execute('SELECT ts FROM klines ORDER BY ts LIMIT 1 OFFSET ?',(int(index),)).fetchone()
        if not r:raise IndexError(index)
        return int(r['ts'])

    def visible_window(self,asof_ts,n):
        rows=self._rows('''SELECT * FROM klines WHERE ts<=? ORDER BY ts DESC LIMIT ?''',
                        (int(asof_ts),int(n)))
        return rows[::-1]

    def visible_universe(self,asof_ts,max_bars):
        return self.visible_window(asof_ts,max_bars)

    def between(self,start_ts,end_ts,asof_ts):
        if end_ts>asof_ts:
            raise ValueError('ACCESO AL FUTURO BLOQUEADO: horizonte no vencido')
        return self._rows('''SELECT * FROM klines WHERE ts>=? AND ts<=? ORDER BY ts''',
                          (int(start_ts),int(end_ts)))

    def next_batch(self,after_ts,max_bars):
        # Exclusivo del controlador de replay: cada fila se publica SOLO al
        # alcanzar su instante. Nunca se entrega el lote entero a la IA.
        return self._rows('''SELECT * FROM klines WHERE ts>? ORDER BY ts LIMIT ?''',
                          (int(after_ts),int(max_bars)))


def wait_until_monotonic(deadline, should_stop=is_stopping, clock=time.monotonic, sleeper=time.sleep):
    """Wait until monotonic deadline, never passing a negative duration to sleep.

    The clock can cross the deadline between iterations (e.g., Windows scheduler,
    system load, NTP-independent monotonic jitter). Each sleep uses a single,
    already validated nonnegative remaining interval. Injectable for regression.
    """
    while not should_stop():
        remaining = float(deadline) - float(clock())
        if remaining <= 0.0:
            break
        sleeper(min(.25, remaining))


def _signature(cfg):
    keys=('lab_universe_bars','lab_warmup_bars','train_bars','oos_bars','robust_blocks',
          'robust_block_bars','lab_future_horizon_bars','lab_holdout_fraction','lab_variant','window','hidden','seed','direction',
          'interval','lab_neural_fraction','lab_symbolic_fraction')
    signature={key:getattr(cfg,key) for key in keys}
    # Experimentos existentes siguen compatibles con V5.6.2 cuando la opción
    # experimental está desactivada. Activarla requiere BD/experimento nuevo:
    # de lo contrario se mezclarían etiquetas de dos metodologías diferentes.
    import os
    if os.environ.get('BTC_EVAL_OVERLAP_WEIGHTING','0').lower() in ('1','true','yes'):
        signature['eval_overlap_weighting']='ON_V563'
    return json.dumps(signature,sort_keys=True)


def _initialize_cursor(db,tape):
    signature=_signature(db.cfg)
    old=db.get_meta('lab_signature')
    if old is not None and old!=signature:
        # Permitir restauraciones anteriores sin alterar la naturaleza de las
        # candidatas ni la temporalidad; rechazar toda migración que la cambie.
        try:
            historic=json.loads(old);current=json.loads(signature)
            old_style=('interval' not in historic and 'lab_neural_fraction' not in historic)
            comparable={k:v for k,v in current.items() if k in historic}
            same_old=(old_style and historic==comparable and db.cfg.interval=='5m'
                      and db.cfg.lab_neural_fraction==1.0)
        except (ValueError,TypeError):
            same_old=False;historic={};current={}
        # Los experimentos antiguos deben conservar 0% simbólico.
        old_564=('lab_symbolic_fraction' not in historic and
                 historic=={k:v for k,v in current.items() if k!='lab_symbolic_fraction'} and
                 db.cfg.lab_symbolic_fraction==0.0)
        if not (same_old or old_564):
            raise RuntimeError('La configuración científica del laboratorio ya está fijada: usa un experimento nuevo')
    if old is None:db.set_meta('lab_signature',signature)
    cursor=db.get_meta('lab_cursor_ts')
    if cursor is None:
        # Se empieza DESPUÉS de suficiente historia para todas las pruebas.
        index=db.cfg.lab_warmup_bars-1
        cursor=tape.at_offset(index)
        db.set_meta('lab_cursor_ts',cursor)
        db.set_meta('lab_bars_processed',0)
        db.set_meta('lab_next_research',0)
    return int(cursor)


def _quote(candle,cfg):
    bid,ask=quote_from_close(candle['close'],cfg.hist_spread_bps)
    return dict(bid=bid,ask=ask,ts=int(candle['ts']),source='BINANCE_HISTORICAL_REPLAY_ESTIMADO')


def execute_model_lab(db,m,previous_candles,q_open,q_close,ts,venue,market_cache):
    """Señal al CIERRE anterior; fill en APERTURA actual; MTM al CIERRE actual.

    No ejecuta en el mismo cierre ya observado: evita lookahead de fills.
    La comisión y el spread se aplican en el simulador económico existente.
    """
    table='decisions' if venue=='top' else 'shadow_decisions'
    if db.db.execute(f'SELECT 1 FROM {table} WHERE model_id=? AND candle_ts=?',(m['id'],ts)).fetchone():
        return False
    if venue=='top':
        acc=db.account(m);db.attach_account(m['id'],acc)
    else:
        acc=db.shadow_account(m)
        if acc is None or acc.stopped:return False
        db.attach_shadow(m['id'],acc)
    arch=json.loads(m['architecture']);win=int(arch['window'])
    pb,pa=quote_from_close(previous_candles[-1]['close'],db.cfg.hist_spread_bps)
    obs=np.concatenate((market_cache[win],acc.state(pb,pa)))
    a,probs=model_action(db,m,obs,acc.mask())
    mask=acc.mask()
    acc.action(a,q_open['bid'],q_open['ask'],ts)
    acc.mark(q_close['bid'],q_close['ask'],ts+BAR_MS-1)
    if venue=='top':
        eq=db.persist_account(m,acc,q_close['bid'],q_close['ask'],ts,1)
        db.decision(m['id'],ts,a,ACTIONS[a],q_open['bid'],q_open['ask'],eq,probs,mask,obs)
    else:
        eq=db.persist_shadow(m['id'],acc,q_close['bid'],q_close['ask'],ts,1)
        db.db.execute('''INSERT OR IGNORE INTO shadow_decisions
            (model_id,candle_ts,action,action_name,bid,ask,equity)
            VALUES(?,?,?,?,?,?,?)''',
            (m['id'],ts,a,ACTIONS[a],q_open['bid'],q_open['ask'],eq))
    cf.snapshot(db,m['id'],venue,ts,acc,q_close['bid'],q_close['ask'])
    return True


def _research(db,tape,cursor,latest):
    universe=tape.visible_universe(cursor,db.cfg.lab_max_research_bars)
    if len(universe)<db.cfg.history_bars+db.cfg.robust_blocks*db.cfg.robust_block_bars+db.cfg.window:
        raise RuntimeError('Laboratorio sin pasado suficiente para pruebas de robustez')
    if universe[-1]['ts']!=cursor or latest[-1]['ts']!=cursor:
        raise RuntimeError('Laboratorio: el reloj virtual no coincide con el prefijo visible')
    research_round(db,latest,universe=universe)


def run_laboratory(cfg):
    if cfg.mode!='laboratory':raise ValueError('El motor de laboratorio solo admite laboratory')
    db=StorageV5(cfg)
    tape=LaboratoryTape(cfg)
    cfg=db.cfg
    try:
        if db.get_meta('kill_switch','0')=='1':
            raise RuntimeError('Kill switch del laboratorio activo; requiere auditoría y reinicio')
        state(db,'laboratory','DESCARGA','Descargando histórico real Binance (sin operaciones de mercado)')
        def progress(n,total):
            state(db,'laboratory','DESCARGA',f'Descarga {n:,} / {total:,} velas',
                  downloaded=n,total=total)
        tape.download(on_progress=progress)
        cursor=_initialize_cursor(db,tape)
        holdout_ts=tape.at_offset(int(tape.count()*(1-cfg.lab_holdout_fraction)))
        db.set_meta('lab_holdout_start_ts',holdout_ts)
        if db.get_meta('paper_ready_v52','0')!='1':
            db.set_meta('paper_ready_v52','1')
        last_candles=tape.visible_window(cursor,cfg.history_bars)
        if len(last_candles)!=cfg.history_bars:
            raise RuntimeError('No existen velas TRAIN/OOS suficientes en la fecha inicial')
        recent=deque(last_candles,maxlen=cfg.history_bars)
        db.publish_market(last_candles,'BINANCE_LABORATORIO_REPLAY')
        db.set_meta('last_processed_candle',cursor)
        db.set_meta('last_complete_paper_bar',cursor)
        if int(db.get_meta('lab_next_research','0'))==0 and cursor<holdout_ts:
            log(db,'laboratory','INFO','INVESTIGACION','Ronda inicial sobre pasado visible')
            _research(db,tape,cursor,last_candles)
            db.set_meta('lab_next_research',cursor+cfg.lab_research_every_bars*BAR_MS)
            PortfolioManager(db).evaluate(allow_replacements=False)
        last_sleep=time.monotonic()
        while not is_stopping():
            batch=tape.next_batch(cursor,cfg.lab_bars_per_tick)
            if not batch:
                # Etiquetas que maduran durante holdout: resolver únicamente
                # al FINAL, sin volver a entrenar o decidir con este período.
                while evaluator.resolve_due(db,tape,cursor,max_items=512):pass
                db.db.execute("UPDATE evaluator_predictions SET resolution='CENSURADA_FIN_HISTORICO' WHERE resolution='PENDIENTE' AND due_ts>?",(int(cursor),))
                state(db,'laboratory','FINALIZADO','Histórico agotado: prueba prospectiva finalizada',
                      virtual_ts=cursor,bars=int(db.get_meta('lab_bars_processed','0')),
                      evaluator=evaluator.overview(db))
                db.event('SUCCESS','LABORATORIO','Histórico agotado; no se genera futuro artificial')
                break
            for candle in batch:
                if is_stopping():break
                ts=int(candle['ts'])
                if ts!=cursor+BAR_MS:
                    raise RuntimeError('Hueco en replay; no se inventan fills ni etiquetas')
                recent.append(candle)
                bars=list(recent)
                q=_quote(candle,cfg)
                obid,oask=quote_from_close(candle['open'],cfg.hist_spread_bps)
                qopen=dict(bid=obid,ask=oask,ts=ts,source='APERTURA_HISTORICA_ESTIMADA')
                # Una sola transacción ACID por barra económica. No mantiene
                # bloqueos durante PPO, investigación ni entrenamiento de IA.
                # Cursor y contabilidad se confirman juntos para reanudación.
                with PROFILE.span('replay.economia_sqlite'):
                    try:
                        with db.atomic():
                            db.record_quote(q)
                            db.apply_manager(qopen['bid'],qopen['ask'],ts)
                            previous=bars[:-1]
                            cache={}
                            active=list(db.active());shadow=list(db.shadow_models())
                            for m in active+shadow:
                                win=int(json.loads(m['architecture'])['window'])
                                if win not in cache:
                                    cache[win]=market_observation(previous,len(previous)-1,win)
                            with PROFILE.span('replay.top'):
                                for m in active:
                                    execute_model_lab(db,m,previous,qopen,q,ts,'top',cache)
                            with PROFILE.span('replay.shadow'):
                                for m in shadow:
                                    execute_model_lab(db,m,previous,qopen,q,ts,'shadow',cache)
                            with PROFILE.span('replay.contrafactuales'):
                                cf.advance(db,q,ts,bars,cache,opening_quote=qopen)
                            with PROFILE.span('replay.mark_to_market'):
                                update_marks(db,q)
                            cursor=ts
                            steps=int(db.get_meta('lab_bars_processed','0'))+1
                            db.set_meta('lab_bars_processed',steps)
                            db.set_meta('lab_cursor_ts',cursor)
                    except BaseException:
                        # La transacción fue revertida: no usar estados CFD
                        # en memoria que hayan progresado más que SQLite.
                        cf.invalidate_accounts(db)
                        raise
                if steps%cfg.lab_manager_every_bars==0 and ts<holdout_ts:
                    db.publish_market(bars,'BINANCE_LABORATORIO_REPLAY')
                    db.set_meta('last_complete_paper_bar',ts)
                    db.set_meta('last_processed_candle',ts)
                    db.update_paper_correlations(ts)
                    with PROFILE.span('replay.gestora'):
                        PortfolioManager(db).evaluate(allow_replacements=True)
                if int(db.get_meta('lab_next_research','0'))<=ts and ts<holdout_ts:
                    db.publish_market(bars,'BINANCE_LABORATORIO_REPLAY')
                    db.set_meta('last_complete_paper_bar',ts)
                    db.set_meta('last_processed_candle',ts)
                    # Se etiquetan solamente predicciones vencidas.
                    with PROFILE.span('replay.etiquetas'):
                        evaluator.resolve_due(db,tape,cursor)
                    with PROFILE.span('replay.investigacion'):
                        _research(db,tape,cursor,bars)
                    db.set_meta('lab_next_research',ts+cfg.lab_research_every_bars*BAR_MS)
                    with PROFILE.span('replay.gestora'):
                        PortfolioManager(db).evaluate(allow_replacements=True)
                if PROFILE.enabled and steps%max(1,int(__import__('os').environ.get('BTC_PROFILE_EVERY_BARS','250')))==0:
                    data=PROFILE.report()
                    data['policy_cache']={'hits':POLICIES.hits,'misses':POLICIES.misses,'loaded':len(POLICIES.items)}
                    log(db,'laboratory','INFO','PERFIL_RECURSOS',json.dumps(data,ensure_ascii=False))
                if steps%max(1,min(25,cfg.lab_bars_per_tick))==0:
                    state(db,'laboratory','REPLAY','Avanzando mercado cerrado, sin mirar adelante',
                          virtual_ts=cursor,bars=steps,total=tape.count(),
                          top=len(db.active()),shadow=len(db.shadow_models()),
                          phase='HOLDOUT_CONGELADO' if ts>=holdout_ts else 'APRENDIZAJE')
            if is_stopping():break
            # Mantener 1 tick de INVESTIGACIÓN por minuto real por defecto;
            # si el trabajo consume más tiempo, no dormir artificialmente.
            elapsed=time.monotonic()-last_sleep
            wait=max(0.,cfg.lab_tick_seconds-elapsed)
            deadline=time.monotonic()+wait
            wait_until_monotonic(deadline)
            last_sleep=time.monotonic()
        if is_stopping():state(db,'laboratory','DETENIDO','Laboratorio pausado; cursor guardado',virtual_ts=cursor)
    finally:
        db.set_meta('paper_ready_v52','0')
        tape.close();db.close()
