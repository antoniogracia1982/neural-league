"""V5: libro mayor de cuenta único, PAPER SHADOW independiente y selección auditable.

Contabilidad:
  global_realizado = 5000 + SUM(trades.net) de TODAS las estrategias TOP históricas.
  global_equity = global_realizado + SUM(PnL MTM neto de costes de apertura/salida)
                  de las posiciones TOP ABIERTAS.
Ni retirar modelos ni borrar la lista de activos modifica el dinero ya ganado/perdido.
Los trades SHADOW nunca aparecen en `trades` y nunca cuentan para la cuenta global.
"""
import hashlib
import json
import math
import sqlite3
import zlib
import numpy as np
from dataclasses import replace
from storage import Storage, utc_ms, json_d
from archive_store import ArchiveMixin
from simulator import Account, Position
import counterfactual as cf


class StorageV5(ArchiveMixin,Storage):
    def setup(self):
        super().setup()
        # Si se había archivado antes, el archivo ES obligatorio. No crear
        # silenciosamente uno vacío: se perdería la capacidad de inspección.
        if not self.cfg.archive_database.exists():
            weights_missing=self.db.execute("SELECT 1 FROM models WHERE length(weights)=0 LIMIT 1").fetchone()
            dataset_missing=self.db.execute("SELECT 1 FROM datasets WHERE length(closed_candles)=0 LIMIT 1").fetchone()
            if weights_missing or dataset_missing:
                raise RuntimeError('FALTA ARCHIVO HISTÓRICO: restaura archive_*.sqlite3 junto a neural_*.sqlite3')
        self.attach_archive()
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS live_market (
          id INTEGER PRIMARY KEY CHECK(id=1),last_ts INTEGER NOT NULL,
          data BLOB NOT NULL,updated_ms INTEGER NOT NULL,source TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS shadow_accounts (
          model_id INTEGER PRIMARY KEY REFERENCES models(id),created_ms INTEGER,
          cash REAL NOT NULL,peak REAL NOT NULL,realized REAL NOT NULL DEFAULT 0,
          closed INTEGER NOT NULL DEFAULT 0,observed_bars INTEGER NOT NULL DEFAULT 0,
          equity REAL NOT NULL,stopped INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS shadow_positions (
          id INTEGER PRIMARY KEY,model_id INTEGER NOT NULL REFERENCES models(id),
          side TEXT,qty REAL,entry REAL,opened_ts INTEGER,notional REAL,
          entry_fee REAL,entry_penalty REAL);
        CREATE TABLE IF NOT EXISTS shadow_trades (
          id INTEGER PRIMARY KEY,model_id INTEGER NOT NULL REFERENCES models(id),
          position_id INTEGER,side TEXT,opened_ts INTEGER,closed_ts INTEGER,
          entry REAL,exit REAL,qty REAL,notional REAL,entry_fee REAL,entry_penalty REAL,
          exit_fee REAL,exit_penalty REAL,gross REAL,net REAL,reason TEXT,
          equity_after_close REAL);
        CREATE INDEX IF NOT EXISTS ix_shadow_trades_model ON shadow_trades(model_id,closed_ts);
        CREATE TABLE IF NOT EXISTS shadow_observations (
          model_id INTEGER,candle_ts INTEGER,equity REAL,
          PRIMARY KEY(model_id,candle_ts));
        CREATE TABLE IF NOT EXISTS shadow_decisions (
          id INTEGER PRIMARY KEY,model_id INTEGER,candle_ts INTEGER,action INTEGER,
          action_name TEXT,bid REAL,ask REAL,equity REAL,
          UNIQUE(model_id,candle_ts));
        CREATE TABLE IF NOT EXISTS membership_events (
          id INTEGER PRIMARY KEY,ts INTEGER NOT NULL,model_id INTEGER,
          event TEXT NOT NULL,reason TEXT,score REAL,selection_mode TEXT,
          top_equity_before REAL,top_equity_after REAL);
        CREATE TABLE IF NOT EXISTS portfolio_events (
          id INTEGER PRIMARY KEY,ts INTEGER NOT NULL,model_id INTEGER,
          trade_id INTEGER UNIQUE,event TEXT NOT NULL,delta_net REAL NOT NULL,
          balance_after REAL NOT NULL,detail TEXT);
        CREATE TABLE IF NOT EXISTS manager_requests (
          id INTEGER PRIMARY KEY,created_ms INTEGER,model_id INTEGER,
          action TEXT NOT NULL,reason TEXT,score REAL,selection_mode TEXT,
          state TEXT NOT NULL DEFAULT 'pending',applied_ms INTEGER,error TEXT);
        CREATE INDEX IF NOT EXISTS ix_mreq_state ON manager_requests(state,id);
        CREATE TABLE IF NOT EXISTS manager_samples (
          id INTEGER PRIMARY KEY,model_id INTEGER,created_ms INTEGER,
          start_ts INTEGER,due_ts INTEGER,venue TEXT,
          start_equity REAL,features TEXT,learned_reward REAL,
          resolved_ms INTEGER);
        CREATE INDEX IF NOT EXISTS ix_samples_due ON manager_samples(resolved_ms,due_ts);
        CREATE TABLE IF NOT EXISTS selection_correlations (
          id INTEGER PRIMARY KEY,created_ms INTEGER NOT NULL,
          model_id INTEGER NOT NULL,reference_id INTEGER,action TEXT NOT NULL,
          similarity REAL,pearson REAL,observations INTEGER,
          source TEXT,selection_mode TEXT);
        CREATE INDEX IF NOT EXISTS ix_selcorr_candidate ON selection_correlations(model_id,created_ms);
        CREATE TABLE IF NOT EXISTS manager_weights (
          id INTEGER PRIMARY KEY CHECK(id=1),updated_ms INTEGER,
          samples INTEGER,weights TEXT,model_version TEXT);
        ''')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS top_memberships (
            model_id INTEGER PRIMARY KEY,entry_bars INTEGER NOT NULL,entry_ms INTEGER NOT NULL,
            entry_bar INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS candidate_pool (
            model_id INTEGER PRIMARY KEY REFERENCES models(id),added_ms INTEGER NOT NULL,
            last_review_bar INTEGER NOT NULL DEFAULT 0,review_count INTEGER NOT NULL DEFAULT 0,
            last_prediction REAL,last_outcome TEXT);
        CREATE INDEX IF NOT EXISTS ix_candidate_rotation ON candidate_pool(last_review_bar,model_id);
        CREATE TABLE IF NOT EXISTS candidate_reviews (
            id INTEGER PRIMARY KEY,model_id INTEGER NOT NULL,bar_ts INTEGER NOT NULL,
            reviewed_ms INTEGER NOT NULL,score REAL,correlation REAL,decision TEXT,
            UNIQUE(model_id,bar_ts));
        CREATE INDEX IF NOT EXISTS ix_candidate_reviews_model ON candidate_reviews(model_id,id);
        CREATE TABLE IF NOT EXISTS paper_corr_cache (
            a INTEGER NOT NULL,b INTEGER NOT NULL,n INTEGER NOT NULL,
            sx REAL NOT NULL,sy REAL NOT NULL,sxx REAL NOT NULL,syy REAL NOT NULL,
            sxy REAL NOT NULL,last_ts INTEGER NOT NULL,
            PRIMARY KEY(a,b));
        CREATE TABLE IF NOT EXISTS oos_corr_cache (
            a INTEGER NOT NULL,b INTEGER NOT NULL,pearson REAL,similarity REAL,
            observations INTEGER NOT NULL,source TEXT NOT NULL,
            PRIMARY KEY(a,b));
        ''')
        # Evitar la carrera entre /api/config, PAPER y gestora durante el arranque.
        self.ensure_columns('global_equity', {
            'realized_balance': 'REAL',
            'open_pnl': 'REAL',
        })
        self.db.execute('CREATE INDEX IF NOT EXISTS ix_top_trades_net ON trades(closed_ts,model_id)')
        self.db.execute('CREATE INDEX IF NOT EXISTS ix_top_trades_model_time ON trades(model_id,closed_ts)')
        # Importar a la auditoría V5 los cierres TOP de V4.1 sin duplicarlos.
        ntrades=self.db.execute('SELECT COUNT(*) n FROM trades').fetchone()['n']
        nled=self.db.execute('SELECT COUNT(*) n FROM portfolio_events WHERE trade_id IS NOT NULL').fetchone()['n']
        if ntrades>nled:
            history=self.db.execute("""SELECT id,model_id,closed_ts,net,reason,
                    SUM(net) OVER(ORDER BY closed_ts,id) cumulative
                    FROM trades ORDER BY closed_ts,id""").fetchall()
            self.db.executemany("""INSERT OR IGNORE INTO portfolio_events
                  (ts,model_id,trade_id,event,delta_net,balance_after,detail)
                  VALUES(?,?,?,?,?,?,?)""",[(r['closed_ts'],r['model_id'],r['id'],
                    'TOP_TRADE_IMPORTADO_V4',r['net'],self.cfg.global_capital+r['cumulative'],r['reason'])
                    for r in history])

        # Resumen auditable de los ocho bloques aleatorios y OOS inmediato.
        # Las métricas val_* son el conjunto de nueve evaluaciones; valid_curve
        # conserva SOLO el OOS inmediato para correlaciones por timestamp.
        self.db.executescript('''CREATE TABLE IF NOT EXISTS robustness_summary (
            model_id INTEGER PRIMARY KEY REFERENCES models(id),
            universe_first_ts INTEGER NOT NULL,universe_last_ts INTEGER NOT NULL,
            round_seed INTEGER NOT NULL,segments INTEGER NOT NULL,total_bars INTEGER NOT NULL,
            combined_pnl REAL NOT NULL,combined_dd REAL NOT NULL,
            combined_trades INTEGER NOT NULL,recent_pnl REAL NOT NULL,
            recent_dd REAL NOT NULL,recent_trades INTEGER NOT NULL,
            approved INTEGER NOT NULL,stitched_curve BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS robustness_segments (
            model_id INTEGER NOT NULL REFERENCES models(id),segment_no INTEGER NOT NULL,
            kind TEXT NOT NULL,start_ts INTEGER NOT NULL,end_ts INTEGER NOT NULL,
            bars INTEGER NOT NULL,pnl REAL NOT NULL,drawdown REAL NOT NULL,
            trades INTEGER NOT NULL,returns_blob BLOB,
            PRIMARY KEY(model_id,segment_no));
            CREATE INDEX IF NOT EXISTS ix_robustness_pnl ON robustness_summary(approved,combined_pnl);
            CREATE TABLE IF NOT EXISTS manager_portfolio_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,bar_ts INTEGER NOT NULL,created_ms INTEGER NOT NULL,
            incumbent_id INTEGER,candidate_id INTEGER,expected_net REAL,expected_lcb REAL,
            uncertainty REAL,evidence_trades INTEGER,positive_segments INTEGER,
            survival_bars INTEGER,survival_closes INTEGER,
            portfolio_delta_net REAL,portfolio_dd_before REAL,portfolio_dd_after REAL,
            portfolio_dd_delta REAL,portfolio_vol_before REAL,portfolio_vol_after REAL,
            loss_overlap REAL,pearson_recent REAL,pearson_structural REAL,
            pearson_robustness REAL,directional_imbalance_before REAL,
            directional_imbalance_after REAL,decision TEXT NOT NULL,reason TEXT);
            CREATE INDEX IF NOT EXISTS ix_portfolio_decisions_bar ON manager_portfolio_decisions(bar_ts,id);
            CREATE INDEX IF NOT EXISTS ix_portfolio_decisions_candidate ON manager_portfolio_decisions(candidate_id,id);''')
        # Migraciones no destructivas: V5.5 conserva los segmentos V5.4 y añade
        # sus retornos comprimidos para correlacionar por fecha real.
        self.ensure_columns('robustness_segments', {'returns_blob': 'BLOB',
            'actual_bars': 'INTEGER'})
        self.ensure_columns('top_memberships', {'entry_bar': 'INTEGER NOT NULL DEFAULT 0'})
        cf.setup(self)
        self.db.execute('CREATE INDEX IF NOT EXISTS ix_mgr_samples_resolved ON manager_samples(resolution,id)')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS manager_scores(
          id INTEGER PRIMARY KEY,updated_ms INTEGER NOT NULL,bar_ts INTEGER NOT NULL,
          status TEXT,predicted_net REAL,uncertainty REAL,
          top_net REAL,shadow_net REAL,paper_recent REAL,
          smoothness REAL,effective_closes REAL,concentration REAL,
          bars REAL,similarity REAL,mode TEXT);
          CREATE INDEX IF NOT EXISTS ix_mgr_scores_time ON manager_scores(updated_ms);
          CREATE TABLE IF NOT EXISTS manager_replay_memory(
            slot INTEGER PRIMARY KEY,sample_id INTEGER NOT NULL UNIQUE,
            start_ts INTEGER,features TEXT NOT NULL,reward REAL NOT NULL);''')

        import evaluator
        evaluator.setup(self)

    def save_robustness(self,model_id,universe,seed,recent,aggregate,approved,segments,curve):
        from storage import pack_curve
        import numpy as np
        values=np.asarray(curve,dtype=np.float64)
        if len(segments)!=self.cfg.robust_blocks+1 or len(values)!=self.cfg.robust_blocks*self.cfg.robust_block_bars+self.cfg.oos_bars:
            raise ValueError('Número de segmentos/velas de robustez inconsistente')
        if not np.isfinite(values).all():raise ValueError('Curva de robustez no finita')
        # La curva virtual almacena equity acumulada de nueve cuentas reiniciadas.
        # Recuperar los incrementos por segmento y guardarlos comprimidos con
        # el timestamp de la primera vela de cada prueba. No se guardan índices
        # virtuales como si fueran timestamps de mercado.
        returns=np.diff(np.concatenate(([float(self.cfg.strategy_capital)],values)))
        if sum(int(x['bars']) for x in segments)!=len(returns):
            raise ValueError('La suma de barras de robustez no coincide con la curva')
        blobs=[];offset=0
        for x in segments:
            count=int(x['bars'])
            part=np.asarray(returns[offset:offset+count],dtype='<f4')
            if len(part)!=count or not np.isfinite(part).all():
                raise ValueError('Retornos de segmento incompletos o no finitos')
            blobs.append(zlib.compress(part.tobytes(),level=3))
            offset+=count
        with self.atomic():
            self.db.execute('''INSERT INTO robustness_summary
                 (model_id,universe_first_ts,universe_last_ts,round_seed,segments,total_bars,
                  combined_pnl,combined_dd,combined_trades,recent_pnl,recent_dd,
                  recent_trades,approved,stitched_curve)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',(
                int(model_id),int(universe[0]['ts']),int(universe[-1]['ts']),int(seed),
                len(segments),len(curve),float(aggregate['pnl']),
                float(aggregate['drawdown']),int(aggregate['trades']),
                float(recent['pnl']),float(recent['drawdown']),int(recent['trades']),
                int(approved),pack_curve(curve)))
            self.db.executemany('''INSERT INTO robustness_segments
               (model_id,segment_no,kind,start_ts,end_ts,bars,pnl,drawdown,trades,returns_blob,actual_bars)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)''',[
               (int(model_id),int(x['index']),x['kind'],int(x['start_ts']),int(x['end_ts']),
                int(x['bars']),float(x['pnl']),float(x['drawdown']),int(x['trades']),blobs[i],
                int(x.get('actual_bars',x['bars'])))
                for i,x in enumerate(segments)])

    def robustness_detail(self,model_id):
        from storage import unpack_curve
        import numpy as np
        row=self.db.execute('SELECT * FROM robustness_summary WHERE model_id=?',(int(model_id),)).fetchone()
        if row is None:return None
        data={k:row[k] for k in row.keys() if k!='stitched_curve'}
        data['tests']=[dict(r) for r in self.db.execute(
            '''SELECT model_id,segment_no,kind,start_ts,end_ts,bars,actual_bars,pnl,drawdown,trades
               FROM robustness_segments WHERE model_id=? ORDER BY segment_no''',(int(model_id),))]
        curve=unpack_curve(row['stitched_curve'])
        step=max(1,int(np.ceil(len(curve)/1000)))
        indices=list(range(0,len(curve),step))
        if not indices or indices[-1]!=len(curve)-1:indices.append(len(curve)-1)
        data['points']=[{'bar_index':int(i+1),'equity':float(curve[i])} for i in indices]
        data['chart_note']='Curva virtual: se suma el PnL de nueve cuentas reiniciadas; no reproduce compounding ni PAPER.'
        return data

    def round_start(self,seed,candles):
        if len(candles)!=self.cfg.history_bars:
            raise ValueError(f'Esperadas {self.cfg.history_bars} velas, recibidas {len(candles)}')
        compact=json_d(candles).encode('utf-8')
        digest=hashlib.sha256(compact).hexdigest()
        row=self.db.execute('SELECT id FROM datasets WHERE sha256=?',(digest,)).fetchone()
        if row:dataset_id=row['id']
        else:
            cur=self.db.execute('''INSERT INTO datasets
                 (sha256,first_ts,split_ts,last_ts,source,created_ms,closed_candles)
                 VALUES(?,?,?,?,?,?,?)''',
                 (digest,candles[0]['ts'],candles[self.cfg.train_bars]['ts'],candles[-1]['ts'],
                  'BINANCE_PUBLIC' if self.cfg.mode=='binance' else ('BINANCE_LABORATORIO_REPLAY' if self.cfg.mode=='laboratory' else 'DEMO_SINTETICO'),
                  utc_ms(),zlib.compress(compact,6)))
            dataset_id=cur.lastrowid
        last=candles[-1]['ts']
        prev=self.db.execute('SELECT last_ts FROM rounds WHERE status="done" ORDER BY id DESC LIMIT 1').fetchone()
        reused=int(prev is not None and prev['last_ts']==last)
        cur=self.db.execute('''INSERT INTO rounds(dataset_id,started_ms,seed,first_ts,split_ts,
                    last_ts,reused,status) VALUES(?,?,?,?,?,?,?,?)''',
                    (dataset_id,utc_ms(),int(seed),candles[0]['ts'],candles[self.cfg.train_bars]['ts'],
                     last,reused,'running'))
        return cur.lastrowid,reused

    def ensure_historical_trades(self,mid,stage):
        if stage not in ('train','oos'):raise ValueError('Etapa inválida')
        existing=self.db.execute('SELECT * FROM historical_replays WHERE model_id=? AND stage=?',
                                 (mid,stage)).fetchone()
        if existing:return dict(existing)
        m=self.model(mid)
        if m is None:raise KeyError('Modelo no encontrado')
        row=self.db.execute('''SELECT d.closed_candles FROM rounds r JOIN datasets d
                   ON d.id=r.dataset_id WHERE r.id=?''',(m['round_id'],)).fetchone()
        if row is None:raise RuntimeError('Dataset original no archivado: curva no reconstruible')
        candles=json.loads(zlib.decompress(row['closed_candles'] or self.archived_dataset(
            self.db.execute('SELECT dataset_id FROM rounds WHERE id=?',(m['round_id'],)).fetchone()['dataset_id'])))
        if len(candles) not in (2000,4000,self.cfg.history_bars):raise RuntimeError('Dataset de longitud no reconocida')
        split=(self.cfg.train_bars if self.cfg.mode=='laboratory' else len(candles)//2)
        arch=json.loads(m['architecture'])
        cfg=replace(self.cfg,history_bars=len(candles),train_bars=split,
                    window=int(arch['window']),hidden=int(arch['hidden']),direction=arch.get('direction','both'))
        from neural import Policy,rollout
        policy=Policy.unpack(self.weights_for(m),cfg.input_dim,cfg.hidden)
        data=[]
        if stage=='train':
            result,_,_,_=rollout(policy,candles[:split],cfg,train=False,
                                 start_idx=cfg.window-1,trade_sink=data)
        else:
            result,_,_,_=rollout(policy,candles,cfg,train=False,trade_sink=data)
        self.save_historical_trades(mid,stage,data,result['pnl'],source=f'REPLAY_{len(candles)}_VELAS')
        return dict(self.db.execute('SELECT * FROM historical_replays WHERE model_id=? AND stage=?',
                                    (mid,stage)).fetchone())

    def publish_market(self,candles,source):
        data=zlib.compress(json_d(candles).encode('utf-8'),3)
        self.db.execute('''INSERT INTO live_market(id,last_ts,data,updated_ms,source)
               VALUES(1,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
               last_ts=excluded.last_ts,data=excluded.data,
               updated_ms=excluded.updated_ms,source=excluded.source''',
               (candles[-1]['ts'],data,utc_ms(),source))

    def read_market(self):
        row=self.db.execute('SELECT * FROM live_market WHERE id=1').fetchone()
        if not row:return None
        return json.loads(zlib.decompress(row['data']))

    def add_shadow(self,mid):
        m=self.model(mid)
        if m is None or m['status'] not in ('qualified','shadow','retired'):return False
        old=self.db.execute('SELECT * FROM shadow_accounts WHERE model_id=?',(mid,)).fetchone()
        if old and old['stopped']:return False
        if m['status']!='shadow' and len(self.shadow_models())>=self.cfg.max_shadow:return False
        if m['status']=='shadow':return True
        with self.atomic():
            self.db.execute('INSERT OR IGNORE INTO shadow_accounts (model_id,created_ms,cash,peak,equity) VALUES(?,?,?,?,?)',
                     (mid,utc_ms(),self.cfg.strategy_capital,self.cfg.strategy_capital,self.cfg.strategy_capital))
            self.db.execute('UPDATE models SET status="shadow",reason="PAPER_SHADOW" WHERE id=?',(mid,))
            bar=int(self.get_meta('last_processed_candle','0'))
            self.db.execute("""INSERT INTO shadow_memberships(model_id,entry_bars,entry_bar)
                 VALUES(?,?,?) ON CONFLICT(model_id) DO UPDATE SET entry_bars=excluded.entry_bars,entry_bar=excluded.entry_bar""",
                 (mid,int(old['observed_bars']) if old else 0,bar))
            self._membership(mid,'SHADOW_ENTER','ADMISION_SHADOW',mode='IA_GESTORA')
        return True

    def exit_shadow(self,mid,bid,ask,ts,reason='ROTACION_SHADOW'):
        m=self.model(mid)
        if not m or m['status']!='shadow':return False
        with self.atomic():
            acc=self.shadow_account(m);self.attach_shadow(mid,acc)
            acc.mark(bid,ask,ts)
            acc.liquidate(bid,ask,ts,'SALIDA_SHADOW_IA')
            self.persist_shadow(mid,acc,bid,ask,ts,0)
            if not acc.stopped:
                self.db.execute("UPDATE models SET status='qualified',reason=? WHERE id=?",(reason,mid))
            self.db.execute('UPDATE shadow_memberships SET exit_bar=? WHERE model_id=?',
                            (int(self.get_meta('last_processed_candle','0')),mid))
            self._membership(mid,'SHADOW_EXIT',reason,mode='IA_GESTORA')
        return True

    def parents(self,n=8):
        return self.db.execute("""SELECT id,weights,architecture FROM models
            WHERE status IN ('active','qualified','shadow','retired') AND val_pnl>0
            ORDER BY CASE WHEN activated_ms IS NOT NULL THEN 1 ELSE 0 END DESC,
                     val_score DESC LIMIT ?""",(n,)).fetchall()

    def shadow_models(self):
        return self.db.execute('''SELECT m.* FROM models m JOIN shadow_accounts s ON s.model_id=m.id
                WHERE m.status='shadow' AND s.stopped=0 ORDER BY m.id DESC''').fetchall()

    def shadow_account(self,m):
        r=self.db.execute('SELECT * FROM shadow_accounts WHERE model_id=?',(m['id'],)).fetchone()
        if not r:return None
        acc=Account(self.cfg.strategy_capital,self.cfg.entry_usdc,self.cfg.taker,self.cfg.max_dd,
                    cash=float(r['cash']),peak=float(r['peak']),closed=int(r['closed']),
                    realized=float(r['realized']),stopped=bool(r['stopped']),direction=self.cfg.direction)
        for p in self.db.execute('SELECT * FROM shadow_positions WHERE model_id=? ORDER BY id',(m['id'],)):
            acc.positions.append(Position(p['side'],p['qty'],p['entry'],p['opened_ts'],
                                          p['entry_fee'],p['entry_penalty'],p['notional'],p['id']))
        return acc

    def attach_shadow(self,mid,acc):
        def on_open(p):
            cur=self.db.execute('''INSERT INTO shadow_positions
                    (model_id,side,qty,entry,opened_ts,notional,entry_fee,entry_penalty)
                    VALUES(?,?,?,?,?,?,?,?)''',
                    (mid,p.side,p.qty,p.entry,p.opened_ts,p.notional,p.entry_fee,p.entry_penalty))
            p.db_id=int(cur.lastrowid)
        def on_close(t):
            self.db.execute('DELETE FROM shadow_positions WHERE id=?',(t['position_id'],))
            self.db.execute('''INSERT INTO shadow_trades
                   (model_id,position_id,side,opened_ts,closed_ts,entry,exit,qty,notional,
                    entry_fee,entry_penalty,exit_fee,exit_penalty,gross,net,reason,equity_after_close)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (mid,t['position_id'],t['side'],t['entry_ts'],t['exit_ts'],t['entry'],t['exit'],
                     t['qty'],t['notional'],t['entry_fee'],t['entry_penalty'],t['exit_fee'],
                     t['exit_penalty'],t['gross'],t['net'],t['reason'],
                     acc.equity(acc.last_bid,acc.last_ask)))
        acc.on_open=on_open;acc.on_trade=on_close

    def persist_shadow(self,mid,acc,bid,ask,ts,increment):
        eq=acc.equity(bid,ask)
        self.db.execute('''UPDATE shadow_accounts SET cash=?,peak=?,realized=?,closed=?,
             observed_bars=observed_bars+?,equity=?,stopped=? WHERE model_id=?''',
             (acc.cash,acc.peak,acc.realized,acc.closed,int(increment),eq,int(acc.stopped),mid))
        if increment:
            self.db.execute('INSERT OR IGNORE INTO shadow_observations VALUES(?,?,?)',(mid,ts,eq))
        if acc.stopped:
            self.db.execute('''UPDATE models SET status='paused',reason='MAX_DRAWDOWN_SHADOW'
                               WHERE id=? AND status='shadow' ''',(mid,))
        return eq

    def latest_quote(self):
        row=self.db.execute('SELECT * FROM quotes ORDER BY ts DESC LIMIT 1').fetchone()
        return dict(row) if row else None

    def global_components(self,bid=None,ask=None):
        """Libro mayor independiente de la lista actual de miembros.
        Cada trade top cerrado queda en `trades` indefinidamente. Shadow aparte.
        El PnL abierto deduce ambas comisiones de la operación aún abierta.
        """
        realized=float(self.db.execute('SELECT COALESCE(SUM(net),0) net FROM trades').fetchone()['net'])
        rows=self.db.execute('SELECT * FROM positions').fetchall()
        if (bid is None or ask is None) and rows:
            quote=self.latest_quote()
            if quote:bid,ask=quote['bid'],quote['ask']
        floating=0.
        for p in rows:
            # Si no existe cotización, calcular ambos extremos al precio de entrada
            b=float(bid if bid is not None else p['entry'])
            a=float(ask if ask is not None else p['entry'])
            fill=b if p['side']=='LONG' else a
            gross=float(p['qty'])*(fill-float(p['entry']))*(1 if p['side']=='LONG' else -1)
            exit_cost=float(p['qty'])*fill*self.cfg.taker*1.5
            floating+=gross-float(p['entry_fee'])-float(p['entry_penalty'])-exit_cost
        equity=self.cfg.global_capital+realized+floating
        return dict(equity=equity,realized_balance=self.cfg.global_capital+realized,
                    realized_net=realized,open_net=floating,positions=len(rows))

    def total_equity(self):return self.global_components()['equity']

    def record_global(self,ts,bid=None,ask=None):
        c=self.global_components(bid,ask)
        active=len(self.active())
        self.db.execute('''INSERT INTO global_equity
             (candle_ts,equity,active,positions,realized_balance,open_pnl)
             VALUES(?,?,?,?,?,?) ON CONFLICT(candle_ts) DO UPDATE SET
             equity=excluded.equity,active=excluded.active,positions=excluded.positions,
             realized_balance=excluded.realized_balance,open_pnl=excluded.open_pnl''',
             (int(ts),c['equity'],active,c['positions'],c['realized_balance'],c['open_net']))
        if c['equity']<=self.cfg.global_floor:
            self.set_meta('kill_switch','1')
        return c['equity']

    def attach_account(self,mid,acc):
        super().attach_account(mid,acc)
        orig=acc.on_trade
        def trade_with_ledger(t):
            # Apertura/cierre de trade y anotación auditable: misma transacción.
            with self.db:
                orig(t)
                tid=int(self.db.execute('SELECT id FROM trades WHERE model_id=? AND position_id=? ORDER BY id DESC LIMIT 1', (mid,t['position_id'])).fetchone()['id'])
                balance=self.cfg.global_capital+float(self.db.execute('''SELECT COALESCE(SUM(net),0) x
                                    FROM trades''').fetchone()['x'])
                self.db.execute('''INSERT INTO portfolio_events
                   (ts,model_id,trade_id,event,delta_net,balance_after,detail)
                   VALUES(?,?,?,?,?,?,?)''',
                   (t['exit_ts'],mid,tid,'TOP_TRADE_CLOSED',t['net'],balance,t['reason']))
        acc.on_trade=trade_with_ledger

    def persist_account(self,m,acc,bid,ask,ts,increment=1):
        # La retirada forzosa por drawdown también queda en la auditoría TOP.
        old=self.db.execute('SELECT status FROM models WHERE id=?',(m['id'],)).fetchone()
        prev=old['status'] if old else None
        eq=super().persist_account(m,acc,bid,ask,ts,increment)
        if prev=='active' and acc.stopped:
            self._membership(m['id'],'TOP_EXIT_RISK','MAX_DRAWDOWN_20_PCT',
                             mode='CONTROL_RIESGO',eq_before=self.total_equity(),eq_after=self.total_equity())
        return eq

    def finalize_all(self,bid,ask,ts,reason='GLOBAL_KILL_SWITCH'):
        victims=[m['id'] for m in self.active()]
        super().finalize_all(bid,ask,ts,reason)
        eq=self.total_equity()
        for mid in victims:
            self._membership(mid,'TOP_EXIT_RISK',reason,mode='CONTROL_RIESGO',
                             eq_before=eq,eq_after=eq)

    def _membership(self,mid,event,reason,score=None,mode=None,eq_before=None,eq_after=None):
        self.db.execute('''INSERT INTO membership_events
           (ts,model_id,event,reason,score,selection_mode,top_equity_before,top_equity_after)
           VALUES(?,?,?,?,?,?,?,?)''',
           (utc_ms(),mid,event,reason,score,mode,eq_before,eq_after))

    def promote(self,mid,reason='DECISION_IA_GESTORA',score=None,mode=None,bid=None,ask=None,ts=None):
        if len(self.active())>=self.cfg.max_active:return False
        m=self.model(mid)
        if not m or m['status'] not in ('shadow','qualified','retired'):return False
        if self.get_meta('kill_switch','0')=='1' or float(m['equity'])<=float(m['peak'])*(1-self.cfg.max_dd):return False
        # No se promociona una política suspendida ni se suman resultados shadow.
        if m['status']=='shadow':
            row=self.db.execute('SELECT stopped FROM shadow_accounts WHERE model_id=?',(mid,)).fetchone()
            if row and row['stopped']:return False
        with self.db:
            before=self.total_equity()
            # Congelar SHADOW al admitir: los resultados no se transfieren al TOP.
            if m['status']=='shadow':
                acc=self.shadow_account(m)
                if acc and acc.positions:
                    self.attach_shadow(mid,acc)
                    if bid is None or ask is None:
                        quote=self.latest_quote()
                        if not quote:raise ValueError('Para liquidar SHADOW se requiere bid/ask reciente')
                        px=float(quote['bid']);ax=float(quote['ask'])
                    else:px=float(bid);ax=float(ask)
                    acc.liquidate(px,ax,int(ts or utc_ms()),'ADMISION_TOP20_SHADOW_FIN')
                    self.persist_shadow(mid,acc,px,ax,int(ts or utc_ms()),0)
            # No resetear ni cash ni equity del top tras retiradas previas.
            self.db.execute('''UPDATE models SET status='active',
                  activated_ms=COALESCE(activated_ms,?),reason=? WHERE id=?''',
                  (utc_ms(),reason,mid))
            self.db.execute('''INSERT INTO top_memberships(model_id,entry_bars,entry_ms,entry_bar)
                VALUES(?,?,?,?) ON CONFLICT(model_id) DO UPDATE SET
                entry_bars=excluded.entry_bars,entry_ms=excluded.entry_ms,entry_bar=excluded.entry_bar''',
                (mid,int(m['observed_bars']),utc_ms(),int(self.get_meta('last_processed_candle','0'))))
            self.db.execute('UPDATE shadow_memberships SET exit_bar=? WHERE model_id=?',(int(self.get_meta('last_processed_candle','0')),mid))
            self._membership(mid,'TOP_ENTER',reason,score,mode,before,self.total_equity())
        return True

    def demote(self,mid,bid,ask,ts,reason='DECISION_IA_GESTORA',score=None,mode=None):
        m=self.model(mid)
        if not m or m['status']!='active':return False
        # IMPORTANTE: cada posición top se cierra y se contabiliza ANTES de retirar.
        with self.db:
            before=self.total_equity()
            acc=self.account(m)
            self.attach_account(mid,acc)
            acc.liquidate(bid,ask,ts,'SALIDA_TOP20_IA')
            self.persist_account(m,acc,bid,ask,ts,0)
            shadow=self.db.execute('SELECT stopped FROM shadow_accounts WHERE model_id=?',(mid,)).fetchone()
            target='paused' if acc.stopped or (shadow and shadow['stopped']) else 'retired'
            self.db.execute('UPDATE models SET status=?,reason=? WHERE id=?',(target,reason,mid))
            self._membership(mid,'TOP_EXIT',reason,score,mode,before,self.total_equity())
            self.record_global(ts,bid,ask)
        return True

    def enqueue(self,mid,action,reason,score=None,mode=None):
        if action not in ('ADD_SHADOW','ENTER_TOP','EXIT_TOP','REPLACE_TOP','REPLACE_SHADOW','OBSERVE_TOP'):
            raise ValueError('Orden no permitida')
        row=self.db.execute('''SELECT id FROM manager_requests
              WHERE model_id=? AND action=? AND state='pending' ''',(mid,action)).fetchone()
        if row:return row['id']
        cur=self.db.execute('''INSERT INTO manager_requests
                (created_ms,model_id,action,reason,score,selection_mode)
                VALUES(?,?,?,?,?,?)''',(utc_ms(),mid,action,reason,score,mode))
        return int(cur.lastrowid)

    def enqueue_pair(self,outgoing,incoming,action,bar,features=None,gain=None,mode=None):
        if action not in ('REPLACE_TOP','REPLACE_SHADOW','OBSERVE_TOP'):raise ValueError('Relevo inválido')
        with self.atomic():
            if self.db.execute("SELECT 1 FROM manager_requests WHERE (state IN ('pending','processing') OR decision_bar=?) AND (action=? OR (? IN ('REPLACE_TOP','OBSERVE_TOP') AND action IN ('REPLACE_TOP','OBSERVE_TOP')))",(bar,action,action)).fetchone():return False
            self.db.execute("""INSERT INTO manager_requests(created_ms,model_id,peer_id,action,reason,score,
                selection_mode,decision_bar,comparison_features) VALUES(?,?,?,?,?,?,?,?,?)""",
                (utc_ms(),outgoing,incoming,action,action,gain,mode,bar,features))
        return True

    def apply_manager(self,bid,ask,ts):
        done=0
        if self.get_meta('kill_switch','0')=='1':return 0
        for cmd in self.db.execute("SELECT * FROM manager_requests WHERE state IN ('pending','processing') ORDER BY id LIMIT 100").fetchall():
            if self.get_meta('kill_switch','0')=='1':break
            try:
                with self.atomic():
                    mid=cmd['model_id'];action=cmd['action'];peer=cmd['peer_id']
                    ok=False
                    if action=='ADD_SHADOW':ok=self.add_shadow(mid)
                    elif action=='ENTER_TOP':ok=self.promote(mid,cmd['reason'],cmd['score'],cmd['selection_mode'],bid,ask,ts)
                    elif action=='EXIT_TOP':
                        ok=self.demote(mid,bid,ask,ts,cmd['reason'],cmd['score'],cmd['selection_mode'])
                        if ok and self.model(mid)['status']=='retired':self.add_shadow(mid)
                    elif action in ('REPLACE_TOP','REPLACE_SHADOW','OBSERVE_TOP'):
                        bar=int(self.get_meta('last_processed_candle','0'))
                        a,b=self.model(mid),self.model(peer)
                        # V5.2 no ejecuta relevos obsoletos ni reanima pausadas.
                        if bar!=cmd['decision_bar'] or not a or not b:pass
                        elif action=='OBSERVE_TOP' and a['status']=='active' and b['status']=='shadow':
                            cf.start_swap(self,a,b,bar,bid,ask,cmd['comparison_features'],cmd['score'],decision='KEEP')
                            ok=True
                        elif action=='REPLACE_TOP' and a['status']=='active' and b['status']=='shadow':
                            cf.start_swap(self,a,b,bar,bid,ask,cmd['comparison_features'],cmd['score'])
                            if not self.demote(mid,bid,ask,ts,action,cmd['score'],cmd['selection_mode']):raise RuntimeError('No se pudo retirar TOP')
                            if not self.promote(peer,action,cmd['score'],cmd['selection_mode'],bid,ask,ts):raise RuntimeError('No se pudo admitir TOP')
                            # La promoción libera exactamente una plaza SHADOW.
                            if self.model(mid)['status']=='retired' and not self.add_shadow(mid):raise RuntimeError('No se pudo transferir TOP a SHADOW')
                            ok=True
                        elif action=='REPLACE_SHADOW' and a['status']=='shadow' and b['status'] in ('qualified','retired'):
                            cf.start_swap(self,a,b,bar,bid,ask,cmd['comparison_features'],cmd['score'],kind='shadow_swap')
                            if not self.exit_shadow(mid,bid,ask,ts):raise RuntimeError('No se pudo retirar SHADOW')
                            if not self.add_shadow(peer):raise RuntimeError('No se pudo admitir SHADOW')
                            ok=True
                    self.db.execute('UPDATE manager_requests SET state=?,applied_ms=?,error=? WHERE id=?',
                                    ('applied' if ok else 'skipped',utc_ms(),None if ok else 'stale',cmd['id']))
                    done+=int(ok)
            except Exception as exc:
                self.db.execute("UPDATE manager_requests SET state='error',applied_ms=?,error=? WHERE id=?",
                                (utc_ms(),str(exc)[:500],cmd['id']))
                self.event('ERROR','GESTORA',f'Orden {cmd["id"]}: {exc}')
        return done

    def overview(self):
        state={r['status']:r['n'] for r in self.db.execute('SELECT status,COUNT(*) n FROM models GROUP BY status')}
        c=self.global_components()
        peak=float(self.db.execute('SELECT COALESCE(MAX(equity),?) x FROM global_equity',
                                  (self.cfg.global_capital,)).fetchone()['x'])
        peak=max(peak,self.cfg.global_capital,c['equity'])
        q=self.latest_quote()
        rounds=self.db.execute('SELECT COUNT(*) n FROM rounds WHERE status="done"').fetchone()['n']
        closed=self.db.execute('SELECT COUNT(*) n FROM trades').fetchone()['n']
        sh_closes=self.db.execute('SELECT COUNT(*) n FROM shadow_trades').fetchone()['n']
        openp=self.db.execute('SELECT COUNT(*) n FROM positions').fetchone()['n']
        managers=self.db.execute('SELECT * FROM manager_weights WHERE id=1').fetchone()
        cf_stats=dict(self.db.execute("""SELECT COUNT(*) AS total,
          COALESCE(SUM(state='pending'),0) AS pending,COALESCE(SUM(state='resolved'),0) AS resolved,
          COALESCE(SUM(state='censored'),0) AS censored,
          COALESCE(SUM(state='resolved' AND ((decision='REPLACE' AND advantage>0) OR (decision='KEEP' AND advantage<0))),0) AS favorable
          FROM counterfactuals WHERE kind='swap'""").fetchone())
        cf_fit=self.db.execute('SELECT samples,distinct_bars FROM counterfactual_weights WHERE id=1').fetchone()
        cf_stats['trained_samples']=int(cf_fit['samples']) if cf_fit else 0
        learned_cf=self.db.execute("SELECT samples,distinct_bars,informative FROM cf_horizon_weights WHERE kind='swap' AND horizon_bars=?",(self.cfg.manager_horizon_bars,)).fetchone()
        cf_stats['ready']=bool(learned_cf and learned_cf['samples']>=12 and learned_cf['distinct_bars']>=12 and learned_cf['informative']>=6)
        cf_stats['top_comparison_coverage']=int(self.db.execute("""SELECT COUNT(DISTINCT model_id) n FROM
           (SELECT model_id FROM counterfactuals WHERE kind='swap' ORDER BY id DESC LIMIT 20)""").fetchone()['n'])
        cf_stats['horizon_models']=[dict(r) for r in self.db.execute("""SELECT horizon_bars,samples,distinct_bars,informative,ROUND(mae,4) mae
           FROM cf_horizon_weights WHERE kind='swap' ORDER BY horizon_bars""")]
        cf_stats['individual_mode']=managers['model_version'] if managers else 'SIN_MUESTRAS' 
        cf_stats['legacy_unusable']=self.db.execute("SELECT COUNT(*) FROM manager_samples WHERE resolved_ms IS NOT NULL AND learned_reward IS NULL").fetchone()[0]
        return dict(counterfactual=cf_stats,mode=self.cfg.mode,global_equity=c['equity'],global_pnl=c['equity']-self.cfg.global_capital,
            global_realized=c['realized_balance'],global_floating=c['open_net'],
            global_drawdown=max(0.,(peak-c['equity'])/peak),global_peak=peak,
            active=state.get('active',0),qualified=state.get('qualified',0),
            shadow=state.get('shadow',0),rejected=state.get('rejected',0),paused=state.get('paused',0),
            retired=state.get('retired',0),models=sum(state.values()),rounds=rounds,closed=closed,
            shadow_closed=sh_closes,open_positions=openp,max_active=self.cfg.max_active,
            kill_switch=self.get_meta('kill_switch','0')=='1',last_quote=q,
            manager_samples=managers['samples'] if managers else 0,
            promising=self.db.execute("SELECT COUNT(*) n FROM candidate_pool p JOIN models m ON m.id=p.model_id WHERE m.status IN ('qualified','retired')").fetchone()['n'])

    def record_quote(self,q):
        super().record_quote(q)

    def model_accounts(self,mid):
        top=self.model(mid)
        shadow=self.db.execute('SELECT * FROM shadow_accounts WHERE model_id=?',(mid,)).fetchone()
        return dict(top=dict(top) if top else None,shadow=dict(shadow) if shadow else None)

    def _trade_equity_archived(self,mid,stage,rows):
        m=self.model(mid)
        if not m:raise KeyError('Modelo no encontrado')
        capital=float(self.cfg.strategy_capital);total=0.;peak=capital;dd=0.
        trades=[];points=[dict(trade_no=0,equity=capital,equity_marked=capital,net=0.,closed_ts=None)]
        for n,t in enumerate(rows,1):
            total+=float(t['net']);eq=capital+total
            recorded=t.get('realized_equity')
            if recorded is not None and abs(float(recorded)-eq)>0.001:
                raise RuntimeError('Inconsistencia de equity realizada en archivo comprimido')
            peak=max(peak,eq);dd=max(dd,(peak-eq)/peak)
            costs=sum(float(t.get(k) or 0) for k in ('entry_fee','entry_penalty','exit_fee','exit_penalty'))
            trades.append(dict(trade_no=n,opened_ts=t['opened_ts'],closed_ts=t['closed_ts'],
                side=t['side'],entry=t['entry'],exit=t['exit'],qty=t['qty'],notional=t['notional'],
                gross=t['gross'],net=t['net'],costs=costs,reason=t['reason'],equity=eq,
                equity_marked=t.get('equity_after_close')))
            points.append(dict(trade_no=n,equity=eq,equity_marked=t.get('equity_after_close'),
                               net=t['net'],closed_ts=t['closed_ts']))
        expected=float(m['train_pnl'] if stage=='train' else m['val_pnl'])
        return dict(model_id=mid,stage=stage,capital=capital,points=points,trades=trades,
            closed=len(trades),total_net=total,final_equity=capital+total,drawdown_realized=dd,
            expected_pnl=expected,expected_closed=m['train_trades'] if stage=='train' else m['val_trades'],
            replay_source='ARCHIVO_SQLITE_ZLIB',pnl_difference=expected-total,
            has_marked=any(p['equity_marked'] is not None for p in points[1:]))

    def trade_equity(self,mid,stage):
        if stage in ('train','oos'):
            self.ensure_historical_trades(mid,stage)
            archived=self._archived_history(mid,stage)
            if archived is not None:
                return self._trade_equity_archived(mid,stage,archived)
            return super().trade_equity(mid,stage)
        if stage!='shadow':return super().trade_equity(mid,stage)
        m=self.model(mid)
        if not m:raise KeyError('Modelo no encontrado')
        rows=self.db.execute('SELECT * FROM shadow_trades WHERE model_id=? ORDER BY closed_ts,id',(mid,)).fetchall()
        capital=float(self.cfg.strategy_capital)
        total=0.;peak=capital;dd=0.
        points=[dict(trade_no=0,equity=capital,equity_marked=capital,net=0.,closed_ts=None)]
        trades=[]
        for n,r in enumerate(rows,1):
            t=dict(r);total+=float(t['net']);eq=capital+total
            peak=max(peak,eq);dd=max(dd,(peak-eq)/peak)
            costs=sum(float(t.get(key) or 0) for key in ('entry_fee','entry_penalty','exit_fee','exit_penalty'))
            trades.append(dict(trade_no=n,opened_ts=t['opened_ts'],closed_ts=t['closed_ts'],side=t['side'],
                  entry=t['entry'],exit=t['exit'],qty=t['qty'],notional=t['notional'],gross=t['gross'],
                  net=t['net'],costs=costs,reason=t['reason'],equity=eq,
                  equity_marked=t['equity_after_close']))
            points.append(dict(trade_no=n,equity=eq,equity_marked=t['equity_after_close'],
                               net=t['net'],closed_ts=t['closed_ts']))
        return dict(model_id=mid,stage=stage,capital=capital,points=points,trades=trades,
                    closed=len(trades),total_net=total,final_equity=capital+total,
                    drawdown_realized=dd,expected_pnl=None,expected_closed=None,
                    replay_source='SHADOW_SQLITE',pnl_difference=None,has_marked=True)

    def sync_candidate_pool(self):
        self.db.execute('''INSERT OR IGNORE INTO candidate_pool(model_id,added_ms)
             SELECT id,created_ms FROM models WHERE status IN ('qualified','retired')
               AND val_pnl>0 AND val_trades>=? AND val_dd<?''',
             (self.cfg.min_valid_trades,self.cfg.max_dd))

    def candidate_batch(self,bar_ts,limit=None):
        self.sync_candidate_pool()
        limit=int(limit or self.cfg.candidate_rotation)
        return self.db.execute('''SELECT m.* FROM candidate_pool p
             JOIN models m ON m.id=p.model_id
             WHERE m.status IN ('qualified','retired') AND p.last_review_bar<?
             AND NOT EXISTS (SELECT 1 FROM shadow_accounts s WHERE s.model_id=m.id AND s.stopped=1)
             ORDER BY p.last_review_bar ASC,p.review_count ASC,m.id ASC LIMIT ?''',
             (int(bar_ts),limit)).fetchall()

    def candidate_review(self,mid,bar_ts,score,corr=None,decision='EVALUADA'):
        with self.db:
            cur=self.db.execute('''INSERT OR IGNORE INTO candidate_reviews
                (model_id,bar_ts,reviewed_ms,score,correlation,decision)
                VALUES(?,?,?,?,?,?)''',(mid,int(bar_ts),utc_ms(),score,corr,decision))
            if cur.rowcount:
                self.db.execute('''UPDATE candidate_pool SET last_review_bar=?,
                  review_count=review_count+1,last_prediction=?,last_outcome=? WHERE model_id=?''',
                  (int(bar_ts),score,decision,mid))

    def promising_page(self,limit=25,offset=0,search=None,sort="id",direction="desc"):
        self.sync_candidate_pool()
        args=[];where=" WHERE m.status IN ('qualified','retired')"
        if search:
            if not str(search).isdigit():return dict(rows=[],total=0,offset=offset,limit=limit)
            where+=' AND m.id=?';args.append(int(search))
        total=self.db.execute('''SELECT COUNT(*) n FROM candidate_pool p
            JOIN models m ON m.id=p.model_id'''+where,args).fetchone()['n']
        ordering={'id':'m.id','val_pnl':'m.val_pnl','val_trades':'m.val_trades',
                  'last_review_bar':'p.last_review_bar','review_count':'p.review_count',
                  'last_prediction':'p.last_prediction','created_ms':'m.created_ms'}
        col=ordering.get(sort,'m.id')
        order='ASC' if direction.lower()=='asc' else 'DESC'
        rows=[dict(r) for r in self.db.execute('''SELECT m.id,m.status,m.round_id,m.created_ms,
               m.val_pnl,m.val_dd,m.val_trades,m.train_pnl,p.added_ms,p.last_review_bar,
               p.review_count,p.last_prediction,p.last_outcome
               FROM candidate_pool p JOIN models m ON m.id=p.model_id'''+where+'''
               ORDER BY '''+col+' '+order+''',p.model_id ASC LIMIT ? OFFSET ?''',
               args+[min(100,max(1,int(limit))),max(0,int(offset))])]
        return dict(rows=rows,total=total,limit=min(100,max(1,int(limit))),offset=max(0,int(offset)))

    def update_paper_correlations(self,ts):
        # Covarianzas online: una actualización por pareja y por vela.
        if int(self.get_meta('paper_corr_last_ts','0'))>=ts:return 0
        active=[m['id'] for m in self.active()]
        others=[m['id'] for m in self.shadow_models()]
        deltas={}
        for table,ids in (('observations',active),('shadow_observations',others)):
            for mid in ids:
                rows=self.db.execute(f'''SELECT candle_ts,equity FROM {table}
                    WHERE model_id=? AND candle_ts IN (?,?) ORDER BY candle_ts''',
                    (mid,ts-self.cfg.bar_ms,ts)).fetchall()
                if len(rows)==2 and int(rows[0]['candle_ts'])==ts-self.cfg.bar_ms and int(rows[1]['candle_ts'])==ts:
                    deltas[mid]=float(rows[1]['equity'])-float(rows[0]['equity'])
        count=0
        with self.db:
            for i,a in enumerate(active):
                if a not in deltas:continue
                for b in active[i+1:]+others:
                    if b not in deltas:continue
                    lo,hi=sorted((a,b))
                    x,y=(deltas[a],deltas[b]) if a==lo else (deltas[b],deltas[a])
                    self.db.execute('''INSERT INTO paper_corr_cache
                        (a,b,n,sx,sy,sxx,syy,sxy,last_ts) VALUES(?,?,1,?,?,?,?,?,?)
                        ON CONFLICT(a,b) DO UPDATE SET
                        n=n+1,sx=sx+excluded.sx,sy=sy+excluded.sy,
                        sxx=sxx+excluded.sxx,syy=syy+excluded.syy,
                        sxy=sxy+excluded.sxy,last_ts=excluded.last_ts
                        WHERE excluded.last_ts>paper_corr_cache.last_ts''',
                        (lo,hi,x,y,x*x,y*y,x*y,ts))
                    count+=1
            self.set_meta('paper_corr_last_ts',ts)
        return count

    def open_positions_page(self,venue='top',limit=25,offset=0,search=None):
        """Posiciones PAPER abiertas: marcado bid/ask, no órdenes reales.
        Se consulta desde SQLite sin modificar capital ni realizar cierres.
        """
        if venue not in ('top','shadow'):raise ValueError('Modalidad inválida')
        t='positions' if venue=='top' else 'shadow_positions'
        p=[];where=''
        if search:
            if not str(search).isdigit():return dict(total=0,rows=[],limit=limit,offset=offset)
            where=' WHERE p.model_id=?';p=[int(search)]
        total=self.db.execute(f'SELECT COUNT(*) n FROM {t} p'+where,p).fetchone()['n']
        limit=min(max(int(limit),1),100);offset=max(int(offset),0)
        rows=[dict(r) for r in self.db.execute(f'''SELECT p.*,m.status
            FROM {t} p JOIN models m ON m.id=p.model_id{where}
            ORDER BY p.opened_ts DESC,p.id DESC LIMIT ? OFFSET ?''',p+[limit,offset])]
        quote=self.latest_quote()
        for r in rows:
            side=r['side'];price=(float(quote['bid']) if side=='LONG' else float(quote['ask'])) if quote else None
            qty=float(r['qty']);entry=float(r['entry']);r['mark_price']=price
            r['quote_ts']=int(quote['ts']) if quote else None
            r['current_gross']=(qty*(price-entry)*(1 if side=='LONG' else -1)) if price is not None else None
            if price is not None:
                exit_cost=qty*price*self.cfg.taker*1.5
                entry_cost=float(r['entry_fee'])+float(r['entry_penalty'])
                r['estimated_net']=r['current_gross']-exit_cost-entry_cost
                r['unrealized_excluding_entry']=r['current_gross']-exit_cost
            else:
                r['estimated_net']=None;r['unrealized_excluding_entry']=None
        return dict(total=total,rows=rows,limit=limit,offset=offset,
                    quote_ts=int(quote['ts']) if quote else None,venue=venue)

    def page(self,table,limit=25,offset=0,status=None,search=None,model_id=None,sort='id',direction='desc'):
        if table=='promising':return self.promising_page(limit,offset,search,sort=sort,direction=direction)
        if table in ('positions','shadow_positions'):
            return self.open_positions_page('top' if table=='positions' else 'shadow',limit,offset,search)
        if table not in ('models','rounds','trades','shadow_trades','events','membership_events',
                         'manager_requests','manager_samples','portfolio_events','historical_trades',
                         'selection_correlations','candidate_reviews','candidate_pool','counterfactuals','counterfactual_weights','manager_scores','manager_portfolio_decisions'):
            raise ValueError('Tabla no paginable')
        wh=[];p=[]
        if status and status!='all' and table=='models':wh.append('status=?');p.append(status)
        if status and status!='all' and table=='counterfactuals':
            if status not in ('swap','shadow_swap','sample'):raise ValueError('Tipo inválido')
            wh.append('kind=?');p.append(status)
        if search and table=='models':
            if not str(search).isdigit():return dict(total=0,rows=[],limit=limit,offset=offset)
            wh.append('id=?');p.append(int(search))
        if model_id is not None and table in ('trades','shadow_trades','historical_trades'):
            wh.append('model_id=?');p.append(int(model_id))
        where=' WHERE '+' AND '.join(wh) if wh else ''
        total=self.db.execute(f'SELECT COUNT(*) n FROM {table}{where}',p).fetchone()['n']
        maxlimit=min(max(int(limit),1),100)
        offset=max(int(offset),0)
        if table=='models':
            cols='id,round_id,parent_id,created_ms,seed,sha256,architecture,status,train_pnl,train_dd,train_trades,val_pnl,val_dd,val_trades,val_score,activated_ms,observed_bars,paper_closed,equity,cash,peak,realized,reason'
        elif table=='counterfactuals':cols='id,kind,sample_id,model_id,peer_id,start_ts,due_ts,last_ts,state,reason,keep_delta,replace_delta,advantage,resolved_ms,predicted_gain,decision,initial_bid,initial_ask,final_bid,final_ask'
        elif table=='historical_trades':cols='*'
        else:cols='*'
        # Ordenación SQL sobre TODOS los resultados, no solo la página visible.
        allowed_sort={
          'models':{'id','round_id','val_pnl','train_pnl','val_trades','observed_bars','paper_closed','equity','realized','created_ms','shadow_equity','shadow_bars','shadow_closed'},
          'rounds':{'id','created','approved','started_ms','finished_ms'},
          'trades':{'id','net','closed_ts','opened_ts','model_id'},
          'shadow_trades':{'id','net','closed_ts','opened_ts','model_id'},
          'manager_scores':{'id','predicted_net','top_net','shadow_net','uncertainty'},
          'counterfactuals':{'id','advantage','due_ts'},
        }
        allowed=allowed_sort.get(table,{'id'})
        column=sort if sort in allowed else 'id'
        order='ASC' if direction.lower()=='asc' else 'DESC'
        if table=='models' and column.startswith('shadow_'):
            field={'shadow_equity':'equity','shadow_bars':'observed_bars','shadow_closed':'closed'}[column]
            column=f'COALESCE((SELECT {field} FROM shadow_accounts WHERE shadow_accounts.model_id=models.id),0)'
        rows=[dict(r) for r in self.db.execute(f'''SELECT {cols} FROM {table}{where}
                        ORDER BY {column} {order},id DESC LIMIT ? OFFSET ?''',p+[maxlimit,offset]).fetchall()]
        if table=='models':
            for r in rows:
                s=self.db.execute('SELECT equity,closed,observed_bars,stopped FROM shadow_accounts WHERE model_id=?',
                                  (r['id'],)).fetchone()
                r['shadow_equity']=s['equity'] if s else None
                r['shadow_closed']=s['closed'] if s else 0
                r['shadow_bars']=s['observed_bars'] if s else 0
        return dict(total=total,rows=rows,limit=maxlimit,offset=offset)
