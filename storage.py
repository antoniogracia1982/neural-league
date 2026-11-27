"""SQLite W-A-L persistente; cada candidata, sus pesos, entradas, salidas y motivos."""
from contextlib import contextmanager
import hashlib
import json
import math
import sqlite3
import time
import zlib
import numpy as np
from simulator import Account,Position


def utc_ms(): return int(time.time()*1000)


def json_d(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'))


def unpack_curve(blob):
    return np.frombuffer(zlib.decompress(blob),dtype=np.float32).astype(float) if blob else np.asarray([])


def pack_curve(curve):
    return zlib.compress(np.asarray(curve,dtype=np.float32).tobytes())

class AtomicConnection(sqlite3.Connection):
    # Los callbacks antiguos usan `with self.db`; dentro de una operación
    # compuesta no deben confirmar la transacción antes de tiempo.
    atomic_depth = 0
    def __exit__(self, typ, val, tb):
        if self.atomic_depth:return False
        return super().__exit__(typ,val,tb)

class Storage:
    @contextmanager
    def atomic(self):
        if self.db.atomic_depth:
            yield
            return
        self.db.execute('BEGIN IMMEDIATE')
        self.db.atomic_depth=1
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        finally:self.db.atomic_depth=0

    def ensure_columns(self, table, definitions):
        """Migra columnas de forma segura ante varios procesos SQLite simultáneos.

        BEGIN IMMEDIATE serializa el PRAGMA y los ALTER TABLE. Comprobar las
        columnas sin esa transacción permite que dos procesos vean el mismo
        esquema antiguo y uno falle con 'duplicate column name'.
        """
        import re
        if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', table):
            raise ValueError('Nombre de tabla inválido')
        with self.atomic():
            cols = {row['name'] for row in self.db.execute(f'PRAGMA table_info("{table}")')}
            if not cols:
                raise RuntimeError(f'No existe la tabla requerida: {table}')
            for name, ddl in definitions.items():
                if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name):
                    raise ValueError('Nombre de columna inválido')
                if name not in cols:
                    self.db.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {ddl}')
                    cols.add(name)

    def __init__(self,cfg):
        self.cfg=cfg
        self.db=sqlite3.connect(str(cfg.database),timeout=30,isolation_level=None,check_same_thread=False,factory=AtomicConnection)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA busy_timeout=30000')
        self.db.execute('PRAGMA foreign_keys=ON')
        # Caché de páginas acotada (KiB); no se relaja la durabilidad de WAL.
        import os
        cache_kb=max(1024,min(131072,int(os.environ.get('BTC_SQLITE_CACHE_KB','8192'))))
        self.db.execute(f'PRAGMA cache_size=-{cache_kb}')
        self.setup()

    def setup(self):
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS datasets(
          id INTEGER PRIMARY KEY AUTOINCREMENT,sha256 TEXT NOT NULL UNIQUE,
          first_ts INTEGER,split_ts INTEGER,last_ts INTEGER,source TEXT,
          created_ms INTEGER,closed_candles BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS rounds(
          id INTEGER PRIMARY KEY AUTOINCREMENT,dataset_id INTEGER REFERENCES datasets(id),
          started_ms INTEGER,finished_ms INTEGER,
          seed INTEGER,first_ts INTEGER,split_ts INTEGER,last_ts INTEGER,
          reused INTEGER DEFAULT 0,created INTEGER DEFAULT 0,approved INTEGER DEFAULT 0,
          promoted INTEGER DEFAULT 0,status TEXT,error TEXT);
        CREATE TABLE IF NOT EXISTS models(
          id INTEGER PRIMARY KEY AUTOINCREMENT,round_id INTEGER NOT NULL REFERENCES rounds(id),
          created_ms INTEGER NOT NULL,parent_id INTEGER,seed INTEGER,weights BLOB NOT NULL,
          sha256 TEXT NOT NULL,architecture TEXT NOT NULL,status TEXT NOT NULL,
          train_pnl REAL,train_dd REAL,train_trades INTEGER,
          val_pnl REAL,val_dd REAL,val_trades INTEGER,val_score REAL,
          valid_curve BLOB,window_last_ts INTEGER,
          activated_ms INTEGER,observed_bars INTEGER NOT NULL DEFAULT 0,
          paper_closed INTEGER NOT NULL DEFAULT 0,equity REAL NOT NULL DEFAULT 100,
          cash REAL NOT NULL DEFAULT 100,peak REAL NOT NULL DEFAULT 100,
          realized REAL NOT NULL DEFAULT 0,reason TEXT DEFAULT '');
        CREATE INDEX IF NOT EXISTS idx_models_status ON models(status);
        CREATE TABLE IF NOT EXISTS positions(
          id INTEGER PRIMARY KEY AUTOINCREMENT,model_id INTEGER NOT NULL REFERENCES models(id),
          side TEXT NOT NULL,qty REAL,entry REAL,opened_ts INTEGER,
          notional REAL,entry_fee REAL,entry_penalty REAL);
        CREATE TABLE IF NOT EXISTS trades(
          id INTEGER PRIMARY KEY AUTOINCREMENT,model_id INTEGER NOT NULL REFERENCES models(id),
          position_id INTEGER,side TEXT,opened_ts INTEGER,closed_ts INTEGER,
          entry REAL,exit REAL,qty REAL,notional REAL,
          entry_fee REAL,entry_penalty REAL,exit_fee REAL,exit_penalty REAL,
          gross REAL,net REAL,reason TEXT);
        CREATE TABLE IF NOT EXISTS historical_trades(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          model_id INTEGER NOT NULL REFERENCES models(id),
          stage TEXT NOT NULL CHECK(stage IN ('train','oos')),
          trade_no INTEGER NOT NULL,side TEXT,opened_ts INTEGER,closed_ts INTEGER,
          entry REAL,exit REAL,qty REAL,notional REAL,
          entry_fee REAL,entry_penalty REAL,exit_fee REAL,exit_penalty REAL,
          gross REAL,net REAL,reason TEXT,
          equity_after_close REAL,realized_equity REAL,
          UNIQUE(model_id,stage,trade_no));
        CREATE INDEX IF NOT EXISTS idx_hist_trades_model
          ON historical_trades(model_id,stage,trade_no);
        CREATE TABLE IF NOT EXISTS historical_replays(
          model_id INTEGER NOT NULL REFERENCES models(id),
          stage TEXT NOT NULL CHECK(stage IN ('train','oos')),
          generated_ms INTEGER NOT NULL,final_pnl REAL,trade_count INTEGER,
          source TEXT NOT NULL,
          PRIMARY KEY(model_id,stage));
        CREATE TABLE IF NOT EXISTS decisions(
          id INTEGER PRIMARY KEY AUTOINCREMENT,model_id INTEGER NOT NULL REFERENCES models(id),
          candle_ts INTEGER NOT NULL,action INTEGER NOT NULL,action_name TEXT,
          bid REAL,ask REAL,equity REAL,probabilities TEXT,valid_actions TEXT,
          observation BLOB,UNIQUE(model_id,candle_ts));
        CREATE TABLE IF NOT EXISTS executions(
          id INTEGER PRIMARY KEY AUTOINCREMENT,model_id INTEGER,position_id INTEGER,
          ts INTEGER,event TEXT,side TEXT,price REAL,notional REAL,fee REAL,penalty REAL);
        CREATE TABLE IF NOT EXISTS observations(
          model_id INTEGER REFERENCES models(id),candle_ts INTEGER,equity REAL,
          PRIMARY KEY(model_id,candle_ts));
        CREATE TABLE IF NOT EXISTS global_equity(
          candle_ts INTEGER PRIMARY KEY,equity REAL,active INTEGER,positions INTEGER);
        CREATE TABLE IF NOT EXISTS quotes(ts INTEGER PRIMARY KEY,bid REAL,ask REAL,source TEXT);
        CREATE TABLE IF NOT EXISTS events(
          id INTEGER PRIMARY KEY AUTOINCREMENT,ts INTEGER,level TEXT,stage TEXT,message TEXT);
        ''')
        # Migraciones no destructivas, serializadas entre procesos concurrentes.
        self.ensure_columns('rounds', {'dataset_id':'INTEGER REFERENCES datasets(id)'})
        self.ensure_columns('trades', {'equity_after_close':'REAL'})
        old=self.get_meta('risk_signature')
        if old is None:
            self.set_meta('risk_signature',self.cfg.risk_signature)
            self.set_meta('kill_switch','0')
        elif old!=self.cfg.risk_signature:
            raise RuntimeError('Firma económica diferente de la BD. Conserva los parámetros o inicia otra BD.')
        # Una liga existente utiliza siempre su dirección original. Las BDs
        # anteriores al selector son ligas de ambas direcciones.
        from dataclasses import replace
        saved=self.get_meta('direction')
        if saved is None and self.direction_locked():saved='both'
        if saved is not None:self.cfg=replace(self.cfg,direction=saved)

    def direction_locked(self):
        return bool(self.db.execute('SELECT 1 FROM rounds LIMIT 1').fetchone() or
                    self.db.execute('SELECT 1 FROM models LIMIT 1').fetchone())

    def set_direction(self,direction):
        from dataclasses import replace
        cfg=replace(self.cfg,direction=direction)
        if self.direction_locked() and direction!=self.get_meta('direction','both'):
            raise ValueError('La liga ya tiene historial. Para cambiar la dirección inicia desde cero con las dos bases vacías.')
        self.set_meta('direction',direction)
        self.cfg=cfg

    def get_meta(self,k,default=None):
        row=self.db.execute('SELECT v FROM meta WHERE k=?',(k,)).fetchone()
        return row['v'] if row else default

    def set_meta(self,k,v):
        self.db.execute('INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v',(k,str(v)))

    def event(self,level,stage,message):
        self.db.execute('INSERT INTO events(ts,level,stage,message) VALUES(?,?,?,?)',
                        (utc_ms(),level,stage,str(message)[:1200]))

    def round_start(self,seed,candles):
        if self.get_meta('direction') is None:self.set_direction(self.cfg.direction)
        # Las 2000 velas exactas se archivan una sola vez por ventana, para
        # poder auditar/reproducir un entrenamiento incluso meses después.
        compact=json_d(candles).encode('utf-8')
        hashvalue=hashlib.sha256(compact).hexdigest()
        last=candles[-1]['ts']
        olddata=self.db.execute('SELECT id FROM datasets WHERE sha256=?',(hashvalue,)).fetchone()
        if olddata:
            dataset_id=olddata['id']
        else:
            cur=self.db.execute('''INSERT INTO datasets(sha256,first_ts,split_ts,last_ts,
                   source,created_ms,closed_candles) VALUES(?,?,?,?,?,?,?)''',
                   (hashvalue,candles[0]['ts'],candles[min(len(candles)-1, max(1, self.cfg.train_bars))]['ts'],last,
                    'BINANCE_PUBLIC' if self.cfg.mode=='binance' else 'DEMO_SINTETICO',
                    utc_ms(),zlib.compress(compact,level=6)))
            dataset_id=int(cur.lastrowid)
        prev=self.db.execute('SELECT last_ts FROM rounds WHERE status="done" ORDER BY id DESC LIMIT 1').fetchone()
        reused=int(prev is not None and prev['last_ts']==last)
        cur=self.db.execute('''INSERT INTO rounds(dataset_id,started_ms,seed,first_ts,split_ts,last_ts,reused,status)
               VALUES(?,?,?,?,?,?,?,?)''',
               (dataset_id,utc_ms(),int(seed),candles[0]['ts'],candles[min(len(candles)-1, max(1, self.cfg.train_bars))]['ts'],last,reused,'running'))
        return int(cur.lastrowid),reused

    def round_finish(self,round_id,created,approved,promoted,error=None):
        self.db.execute('''UPDATE rounds SET finished_ms=?,created=?,approved=?,promoted=?,status=?,error=? WHERE id=?''',
                        (utc_ms(),created,approved,promoted,'error' if error else 'done',str(error)[:2000] if error else None,round_id))

    def add_model(self,round_id,seed,parent,policy,train,val,accepted,curve,last_ts,train_history=None,oos_history=None,oos_recent_val=None):
        weights=policy.pack()
        fingerprint=hashlib.sha256(weights).hexdigest()
        cur=self.db.execute('''INSERT INTO models(
            round_id,created_ms,parent_id,seed,weights,sha256,architecture,status,
            train_pnl,train_dd,train_trades,val_pnl,val_dd,val_trades,val_score,
            valid_curve,window_last_ts,equity,cash,peak,reason)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (round_id,utc_ms(),parent,seed,weights,fingerprint,json_d({'window':self.cfg.window,'hidden':self.cfg.hidden,'direction':self.cfg.direction,'policy_type':getattr(policy,'family','neural')}),
             'qualified' if accepted else 'rejected',train['pnl'],train['drawdown'],train['trades'],
             val['pnl'],val['drawdown'],val['trades'],val['score'],pack_curve(curve),last_ts,
             self.cfg.strategy_capital,self.cfg.strategy_capital,self.cfg.strategy_capital,
             'OOS_APTO' if accepted else 'OOS_PNL_TRADES_O_DD_NO_APROBADO'))
        mid=int(cur.lastrowid)
        if train_history is not None:
            self.save_historical_trades(mid,'train',train_history,train['pnl'],source='CAPTURA_ORIGINAL')
        if oos_history is not None:
            self.save_historical_trades(mid,'oos',oos_history,(oos_recent_val or val)['pnl'],source='CAPTURA_ORIGINAL')
        return mid

    def save_historical_trades(self,mid,stage,trades,final_pnl,source='CAPTURA_ORIGINAL'):
        if stage not in ('train','oos'):
            raise ValueError('Etapa historica no permitida')
        # O se inserta todo el histórico o no se inserta nada.
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.execute('DELETE FROM historical_trades WHERE model_id=? AND stage=?',(mid,stage))
            payload=[]
            for n,t in enumerate(trades,1):
                payload.append((mid,stage,n,t['side'],t['entry_ts'],t['exit_ts'],
                                t['entry'],t['exit'],t['qty'],t['notional'],
                                t['entry_fee'],t['entry_penalty'],t['exit_fee'],t['exit_penalty'],
                                t['gross'],t['net'],t['reason'],t['equity_after_close'],
                                t['realized_equity']))
            self.db.executemany('''INSERT INTO historical_trades(model_id,stage,trade_no,
                side,opened_ts,closed_ts,entry,exit,qty,notional,
                entry_fee,entry_penalty,exit_fee,exit_penalty,gross,net,reason,
                equity_after_close,realized_equity) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',payload)
            self.db.execute('''INSERT INTO historical_replays
                (model_id,stage,generated_ms,final_pnl,trade_count,source)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(model_id,stage) DO UPDATE SET
                generated_ms=excluded.generated_ms,final_pnl=excluded.final_pnl,
                trade_count=excluded.trade_count,source=excluded.source''',
                (mid,stage,utc_ms(),float(final_pnl),len(trades),source))
            self.db.execute('COMMIT')
        except Exception:
            self.db.execute('ROLLBACK')
            raise

    def ensure_historical_trades(self,mid,stage):
        if stage not in ('train','oos'):
            raise ValueError('Etapa historica no permitida')
        existing=self.db.execute('SELECT * FROM historical_replays WHERE model_id=? AND stage=?',(mid,stage)).fetchone()
        if existing:return dict(existing)
        m=self.model(mid)
        if m is None:raise KeyError('Modelo no encontrado')
        dataset=self.db.execute('''SELECT d.closed_candles FROM rounds r
                JOIN datasets d ON d.id=r.dataset_id WHERE r.id=?''',(m['round_id'],)).fetchone()
        if not dataset:
            raise RuntimeError('La base antigua no contiene el dataset archivado para reproducir los cierres historicos')
        from dataclasses import replace
        from neural import Policy,rollout
        candles=json.loads(zlib.decompress(dataset['closed_candles']))
        if len(candles)!=2000:
            raise RuntimeError('El dataset archivado no contiene 2000 velas')
        arch=json.loads(m['architecture'])
        replay_cfg=replace(self.cfg,window=int(arch['window']),hidden=int(arch['hidden']),direction=arch.get('direction','both'))
        policy=Policy.unpack(m['weights'],replay_cfg.input_dim,replay_cfg.hidden)
        history=[]
        if stage=='train':
            result,_,_,_=rollout(policy,candles[:1000],replay_cfg,train=False,
                                 start_idx=replay_cfg.window-1,trade_sink=history)
        else:
            result,_,_,_=rollout(policy,candles,replay_cfg,train=False,trade_sink=history)
        self.save_historical_trades(mid,stage,history,result['pnl'],source='REPLAY_PESOS_DATASET_V4')
        return dict(self.db.execute('SELECT * FROM historical_replays WHERE model_id=? AND stage=?',
                                    (mid,stage)).fetchone())

    def trade_equity(self,mid,stage):
        # Serie por operación cerrada: capital inicial + PnL neto acumulado.
        # La equity MTM después del cierre se presenta por separado porque
        # incluye el PnL no realizado de las otras posiciones abiertas.
        m=self.model(mid)
        if m is None:raise KeyError('Modelo no encontrado')
        replay=None
        if stage in ('train','oos'):
            replay=self.ensure_historical_trades(mid,stage)
            rows=self.db.execute('''SELECT * FROM historical_trades
                   WHERE model_id=? AND stage=? ORDER BY trade_no ASC''',(mid,stage)).fetchall()
            expected_net=m['train_pnl'] if stage=='train' else m['val_pnl']
            expected_count=m['train_trades'] if stage=='train' else m['val_trades']
        elif stage=='paper':
            rows=self.db.execute('''SELECT * FROM trades WHERE model_id=?
                   ORDER BY closed_ts ASC,id ASC''',(mid,)).fetchall()
            expected_net=None
            expected_count=m['paper_closed']
        else:
            raise ValueError('Etapa no valida')
        capital=float(self.cfg.strategy_capital)
        total=0.
        points=[dict(trade_no=0,equity=capital,equity_marked=capital,net=0.,closed_ts=None)]
        trades=[]
        for n,r in enumerate(rows,1):
            t=dict(r)
            total+=float(t['net'])
            realized_equity=capital+total
            marked=t.get('equity_after_close')
            if stage!='paper':
                recorded=t['realized_equity']
                if recorded is not None and abs(recorded-realized_equity)>0.001:
                    raise RuntimeError('Inconsistencia en la curva realizada archivada')
            fees=sum(float(t[key] or 0) for key in ('entry_fee','entry_penalty','exit_fee','exit_penalty'))
            trades.append(dict(trade_no=n,opened_ts=t['opened_ts'],closed_ts=t['closed_ts'],
                               side=t['side'],entry=t['entry'],exit=t['exit'],
                               qty=t['qty'],notional=t['notional'],gross=t['gross'],
                               net=t['net'],costs=fees,reason=t['reason'],
                               equity=realized_equity,equity_marked=marked))
            points.append(dict(trade_no=n,equity=realized_equity,
                               equity_marked=marked,net=t['net'],closed_ts=t['closed_ts']))
        peak=capital
        trade_dd=0.
        for point in points:
            peak=max(peak,point['equity'])
            trade_dd=max(trade_dd,(peak-point['equity'])/max(peak,1.e-9))
        diff=None
        if expected_net is not None:
            diff=float(expected_net)-total
        return dict(model_id=mid,stage=stage,capital=capital,points=points,trades=trades,
                    closed=len(trades),total_net=total,final_equity=capital+total,
                    drawdown_realized=trade_dd,expected_pnl=expected_net,
                    expected_closed=expected_count,replay_source=replay['source'] if replay else 'PAPER_SQLITE',
                    pnl_difference=diff,has_marked=any(p['equity_marked'] is not None for p in points[1:]))

    def model(self,id):
        return self.db.execute('SELECT * FROM models WHERE id=?',(id,)).fetchone()

    def active(self):
        return self.db.execute('SELECT * FROM models WHERE status="active" ORDER BY id').fetchall()

    def qualified(self):
        return self.db.execute('SELECT * FROM models WHERE status="qualified" ORDER BY val_score DESC,id').fetchall()

    def parents(self,n=8):
        return self.db.execute('''SELECT id,weights,architecture FROM models
            WHERE status IN ('active','qualified','retired') AND val_pnl>0
            ORDER BY CASE WHEN activated_ms IS NOT NULL THEN 1 ELSE 0 END DESC,
                     (equity-100) DESC,val_score DESC LIMIT ?''',(n,)).fetchall()

    def rank(self,m):
        paper=m['equity']-self.cfg.strategy_capital
        age=min(m['observed_bars'],600)/288.
        activity=min(1.,m['paper_closed']/max(1,self.cfg.min_survival_trades))
        dd=(max(m['peak'],1.)-m['equity'])/max(m['peak'],1.)
        return float(m['val_score']+2.0*paper+1.5*math.log1p(age)*activity-10*dd)

    def promote(self,id):
        if len(self.active())>=self.cfg.max_active:return False
        m=self.model(id)
        if not m or m['status']!='qualified':return False
        self.db.execute('''UPDATE models SET status='active',activated_ms=?,reason='ADMITIDO_LIGA'
                          WHERE id=?''',(utc_ms(),id))
        return True

    def select_league(self):
        selected=[]
        actives=list(self.active())
        for m in self.qualified():
            if len(actives)>=self.cfg.max_active:
                weak=sorted([x for x in actives if x['observed_bars']>=self.cfg.min_survival_bars
                             and x['paper_closed']>=self.cfg.min_survival_trades
                             and x['equity']<self.cfg.strategy_capital-0.5
                             and self.open_count(x['id'])==0],key=self.rank)
                if not weak or self.rank(m)<self.rank(weak[0])+self.cfg.replace_margin:
                    continue
                loser=weak[0]
                self.db.execute("UPDATE models SET status='retired',reason='RELEVO_MEJOR_CANDIDATO' WHERE id=?",(loser['id'],))
                actives=[x for x in actives if x['id']!=loser['id']]
            # Misma ventana de mercado => correlación estimada sobre OOS.
            too_similar=False
            for a in actives:
                if a['window_last_ts']!=m['window_last_ts']: continue
                from neural import correlation
                corr=correlation(unpack_curve(m['valid_curve']),unpack_curve(a['valid_curve']))
                if abs(corr)>self.cfg.max_corr:
                    too_similar=True
                    break
            if too_similar:continue
            if self.promote(m['id']):
                selected.append(m['id'])
                actives=list(self.active())
        return selected

    def decision(self,mid,ts,act,action_name,bid,ask,eq,probs,mask,obs):
        with self.db:
            self.db.execute('''INSERT OR IGNORE INTO decisions(model_id,candle_ts,action,action_name,
              bid,ask,equity,probabilities,valid_actions,observation)
              VALUES(?,?,?,?,?,?,?,?,?,?)''',
              (mid,ts,act,action_name,bid,ask,eq,json_d([round(float(x),6) for x in probs]),
               json_d([bool(x) for x in mask]),zlib.compress(np.asarray(obs,dtype=np.float32).tobytes())))

    def open_count(self,id):
        return int(self.db.execute('SELECT COUNT(*) AS c FROM positions WHERE model_id=?',(id,)).fetchone()['c'])

    def account(self,m):
        acc=Account(self.cfg.strategy_capital,self.cfg.entry_usdc,self.cfg.taker,self.cfg.max_dd,
                    cash=float(m['cash']),peak=float(m['peak']),closed=int(m['paper_closed']),
                    realized=float(m['realized']),direction=self.cfg.direction)
        for row in self.db.execute('SELECT * FROM positions WHERE model_id=? ORDER BY id',(m['id'],)):
            acc.positions.append(Position(row['side'],row['qty'],row['entry'],row['opened_ts'],
                                          row['entry_fee'],row['entry_penalty'],row['notional'],row['id']))
        return acc

    def attach_account(self,mid,acc):
        def opening(p):
            with self.db:
                cur=self.db.execute('''INSERT INTO positions(model_id,side,qty,entry,opened_ts,notional,entry_fee,entry_penalty)
                      VALUES(?,?,?,?,?,?,?,?)''',(mid,p.side,p.qty,p.entry,p.opened_ts,
                                                  p.notional,p.entry_fee,p.entry_penalty))
                p.db_id=int(cur.lastrowid)
                self.db.execute('''INSERT INTO executions(model_id,position_id,ts,event,side,price,notional,fee,penalty)
                          VALUES(?,?,?,?,?,?,?,?,?)''',(mid,p.db_id,p.opened_ts,'OPEN',p.side,p.entry,
                                                         p.notional,p.entry_fee,p.entry_penalty))
        def closing(t):
            with self.db:
                self.db.execute('DELETE FROM positions WHERE id=?',(t['position_id'],))
                equity_after=acc.equity(acc.last_bid,acc.last_ask)
                self.db.execute('''INSERT INTO trades(model_id,position_id,side,opened_ts,closed_ts,entry,exit,qty,
                    notional,entry_fee,entry_penalty,exit_fee,exit_penalty,gross,net,reason,equity_after_close)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (mid,t['position_id'],t['side'],t['entry_ts'],t['exit_ts'],t['entry'],t['exit'],
                     t['qty'],t['notional'],t['entry_fee'],t['entry_penalty'],t['exit_fee'],
                     t['exit_penalty'],t['gross'],t['net'],t['reason'],equity_after))
                self.db.execute('''INSERT INTO executions(model_id,position_id,ts,event,side,price,notional,fee,penalty)
                          VALUES(?,?,?,?,?,?,?,?,?)''',(mid,t['position_id'],t['exit_ts'],'CLOSE',t['side'],
                                                         t['exit'],t['qty']*t['exit'],t['exit_fee'],t['exit_penalty']))
        acc.on_open=opening
        acc.on_trade=closing

    def persist_account(self,m,acc,bid,ask,ts,increment=1):
        eq=acc.equity(bid,ask)
        with self.db:
            self.db.execute('''UPDATE models SET cash=?,equity=?,peak=?,paper_closed=?,realized=?,
                 observed_bars=observed_bars+?,status=CASE WHEN ? THEN 'paused' ELSE status END,
                 reason=CASE WHEN ? THEN 'MAX_DRAWDOWN_20_PCT' ELSE reason END WHERE id=?''',
                 (acc.cash,eq,acc.peak,acc.closed,acc.realized,increment,int(acc.stopped),int(acc.stopped),m['id']))
            if increment:
                self.db.execute('INSERT OR IGNORE INTO observations(model_id,candle_ts,equity) VALUES(?,?,?)',
                                (m['id'],ts,eq))
        return eq

    def total_equity(self):
        row=self.db.execute('''SELECT COALESCE(SUM(equity-?),0) AS pnl FROM models
                                WHERE activated_ms IS NOT NULL''',(self.cfg.strategy_capital,)).fetchone()
        return self.cfg.global_capital+float(row['pnl'])

    def record_global(self,ts):
        eq=self.total_equity()
        active=len(self.active())
        positions=int(self.db.execute('SELECT COUNT(*) AS c FROM positions').fetchone()['c'])
        self.db.execute('INSERT OR REPLACE INTO global_equity VALUES(?,?,?,?)',(ts,eq,active,positions))
        if eq<=self.cfg.global_floor:
            self.set_meta('kill_switch','1')
        return eq

    def record_quote(self,q):
        self.db.execute('INSERT OR REPLACE INTO quotes VALUES(?,?,?,?)',
                        (q['ts'],q['bid'],q['ask'],q['source']))

    def finalize_all(self,bid,ask,ts,reason='GLOBAL_KILL_SWITCH'):
        # Todos los cierres se registran individualmente sin crear nuevas posiciones.
        for m in self.active():
            acc=self.account(m)
            self.attach_account(m['id'],acc)
            acc.liquidate(bid,ask,ts,reason)
            self.persist_account(m,acc,bid,ask,ts,0)
            self.db.execute('UPDATE models SET status="paused",reason=? WHERE id=?',(reason,m['id']))
        self.record_global(ts)
        self.set_meta('kill_switch','1')

    def recent(self,table,limit=100):
        allowed={'models':'id','rounds':'id','trades':'id','events':'id','quotes':'ts','datasets':'id'}
        if table not in allowed:raise ValueError('tabla no permitida')
        return [dict(r) for r in self.db.execute(f'SELECT * FROM {table} ORDER BY {allowed[table]} DESC LIMIT ?',
                                                (min(max(limit,1),1000),)).fetchall()]

    def overview(self):
        state={r['status']:r['n'] for r in self.db.execute('SELECT status,COUNT(*) n FROM models GROUP BY status')}
        alln=sum(state.values())
        eq=self.total_equity()
        q=self.db.execute('SELECT * FROM quotes ORDER BY ts DESC LIMIT 1').fetchone()
        rounds=self.db.execute('SELECT COUNT(*) n FROM rounds WHERE status="done"').fetchone()['n']
        closed=self.db.execute('SELECT COUNT(*) n FROM trades').fetchone()['n']
        datasets=self.db.execute('SELECT COUNT(*) n FROM datasets').fetchone()['n']
        openp=self.db.execute('SELECT COUNT(*) n FROM positions').fetchone()['n']
        return dict(mode=self.cfg.mode,global_equity=eq,global_pnl=eq-self.cfg.global_capital,
                    global_drawdown=max(0.,(self.cfg.global_capital-eq)/self.cfg.global_capital),
                    active=state.get('active',0),qualified=state.get('qualified',0),datasets=datasets,
                    rejected=state.get('rejected',0),paused=state.get('paused',0),
                    retired=state.get('retired',0),models=alln,rounds=rounds,closed=closed,
                    open_positions=openp,max_active=self.cfg.max_active,
                    kill_switch=self.get_meta('kill_switch','0')=='1',
                    last_quote=dict(q) if q else None)

    def close(self): self.db.close()
