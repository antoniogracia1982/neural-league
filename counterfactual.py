"""V5.2: ramas PAPER aisladas. Nunca conectan callbacks de la contabilidad TOP.
Una rama de muestra conserva el estado al cierre de la vela. Un relevo compara
mantener la plaza vs sustituirla, con mismo flujo futuro de cotizaciones y costes.
No reconstruye fills durante desconexiones ni usa precios posteriores al horizonte.
"""
import json
from dataclasses import asdict
from functools import lru_cache
from collections import OrderedDict
from weakref import WeakKeyDictionary
import os
import numpy as np
from market import BAR_MS,quote_from_close
from neural import Policy, market_observation
from simulator import Account, Position
from storage import utc_ms, json_d
import adaptive_manager as am
from optimization import POLICIES, PROFILE



# Caché LRU de estados activos, separada por instancia de BD. Cada barra queda
# escrita en SQLite: en un reinicio se reconstruye desde la última barra
# confirmada. No se usa en cotizaciones sin vela cerrada (bar=None).
_CF_CACHE=WeakKeyDictionary()
_CF_CACHE_LIMIT=max(1,int(os.environ.get('BTC_CF_ACCOUNT_CACHE','1024')))

def invalidate_accounts(db=None,branch_id=None):
    if db is None:
        _CF_CACHE.clear();return
    state=_CF_CACHE.get(db)
    if state is None:return
    if branch_id is None:state.clear()
    else:state.pop(int(branch_id),None)

def _accounts(db,r,bar):
    if bar is not None:
        state=_CF_CACHE.setdefault(db,OrderedDict())
        cached=state.get(int(r['id']))
        if cached is not None and cached[0]==int(r['last_ts']):
            state.move_to_end(int(r['id']))
            return cached[1],cached[2]
    data=db.db.execute('SELECT keep_state,replace_state FROM counterfactuals WHERE id=?',(r['id'],)).fetchone()
    if not data:raise ValueError('Rama contrafactual desaparecida')
    return unpack(data['keep_state']),unpack(data['replace_state']) if data['replace_state'] else None

def _remember_accounts(db,r,bar,keep,other,finished):
    if bar is None:return
    state=_CF_CACHE.setdefault(db,OrderedDict())
    if finished:
        state.pop(int(r['id']),None)
    else:
        state[int(r['id'])]=(int(bar),keep,other)
        state.move_to_end(int(r['id']))
        while len(state)>_CF_CACHE_LIMIT:state.popitem(last=False)

def setup(db):
    db.db.executescript('''
    CREATE TABLE IF NOT EXISTS evaluation_snapshots(
      model_id INTEGER PRIMARY KEY, venue TEXT NOT NULL, bar_ts INTEGER NOT NULL,
      equity REAL NOT NULL, account_state TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS counterfactuals(
      id INTEGER PRIMARY KEY, kind TEXT NOT NULL, sample_id INTEGER UNIQUE,
      model_id INTEGER NOT NULL, peer_id INTEGER, start_ts INTEGER NOT NULL,
      due_ts INTEGER NOT NULL, last_ts INTEGER NOT NULL, created_ms INTEGER NOT NULL,
      state TEXT NOT NULL DEFAULT 'pending', reason TEXT,
      keep_state TEXT NOT NULL, replace_state TEXT,
      keep_base REAL NOT NULL, replace_base REAL,
      keep_high REAL NOT NULL, keep_adverse REAL NOT NULL DEFAULT 0,
      replace_high REAL, replace_adverse REAL NOT NULL DEFAULT 0,
      keep_delta REAL, replace_delta REAL, advantage REAL, resolved_ms INTEGER,
      features TEXT, predicted_gain REAL, decision TEXT NOT NULL DEFAULT 'REPLACE',
      initial_bid REAL,initial_ask REAL,final_bid REAL,final_ask REAL,
      initial_keep_state TEXT,initial_replace_state TEXT);
    CREATE INDEX IF NOT EXISTS ix_cf_pending ON counterfactuals(state,due_ts);
    CREATE INDEX IF NOT EXISTS ix_cf_kind_id ON counterfactuals(kind,id);
    CREATE INDEX IF NOT EXISTS ix_cf_pairs ON counterfactuals(kind,model_id,peer_id);
    CREATE TABLE IF NOT EXISTS cf_horizon_results(
      cf_id INTEGER NOT NULL REFERENCES counterfactuals(id),
      horizon_bars INTEGER NOT NULL,completed_ts INTEGER NOT NULL,
      keep_delta REAL,replace_delta REAL,advantage REAL,
      keep_adverse REAL,replace_adverse REAL,
      PRIMARY KEY(cf_id,horizon_bars));
    CREATE INDEX IF NOT EXISTS ix_cf_horizon ON cf_horizon_results(horizon_bars,cf_id);
    CREATE TABLE IF NOT EXISTS cf_horizon_weights(
      kind TEXT NOT NULL,horizon_bars INTEGER NOT NULL,updated_ms INTEGER,
      samples INTEGER,distinct_bars INTEGER,informative INTEGER,mae REAL,weights TEXT,
      PRIMARY KEY(kind,horizon_bars));
    CREATE TABLE IF NOT EXISTS shadow_memberships(
      model_id INTEGER PRIMARY KEY, entry_bars INTEGER NOT NULL, entry_bar INTEGER NOT NULL,
      exit_bar INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS counterfactual_weights(
      id INTEGER PRIMARY KEY CHECK(id=1), updated_ms INTEGER, samples INTEGER,
      distinct_bars INTEGER, weights TEXT);
    ''')
    # Una misma migración puede ser iniciada simultáneamente por múltiples procesos.
    db.ensure_columns('cf_horizon_weights', {'informative':'INTEGER DEFAULT 0'})
    db.ensure_columns('manager_samples', {'resolution':'TEXT'})
    db.ensure_columns('manager_requests', {
        'peer_id':'INTEGER', 'decision_bar':'INTEGER', 'comparison_features':'TEXT',
    })
    # Resueltos antiguos: sus únicos datos verificables corresponden al
    # horizonte final existente. No se fabrican checkpoints intermedios.
    if db.get_meta('cf_horizon_migrated_v53')!='1':
        db.db.execute('''INSERT OR IGNORE INTO cf_horizon_results
           (cf_id,horizon_bars,completed_ts,keep_delta,replace_delta,advantage,keep_adverse,replace_adverse)
           SELECT id,CAST((due_ts-start_ts)/? AS INTEGER),due_ts,
                  keep_delta,replace_delta,advantage,keep_adverse,replace_adverse
           FROM counterfactuals WHERE state='resolved' AND kind!='sample'
           AND due_ts>start_ts AND (due_ts-start_ts)%?=0''',(BAR_MS,BAR_MS))
        db.set_meta('cf_horizon_migrated_v53','1')
    # Antigüedad existente conservada para la migración de SHADOW.
    db.db.execute('''INSERT OR IGNORE INTO shadow_memberships(model_id,entry_bars,entry_bar)
        SELECT model_id,0,0 FROM shadow_accounts''')


def pack(acc):
    keys=('initial','entry_usdc','taker','max_dd','cash','peak','closed','realized','stopped','last_bid','last_ask','direction')
    d={k:getattr(acc,k) for k in keys}
    d['positions']=[asdict(p) for p in acc.positions]
    return json_d(d)


def unpack(s):
    d=json.loads(s);d['positions']=[Position(**p) for p in d['positions']]
    return Account(**d)


def snapshot(db,mid,venue,ts,acc,bid,ask):
    acc.last_bid,acc.last_ask=bid,ask
    db.db.execute('''INSERT INTO evaluation_snapshots VALUES(?,?,?,?,?)
       ON CONFLICT(model_id) DO UPDATE SET venue=excluded.venue,bar_ts=excluded.bar_ts,
       equity=excluded.equity,account_state=excluded.account_state''',
       (mid,venue,ts,acc.equity(bid,ask),pack(acc)))


def start_sample(db,sid,mid,venue,ts,due):
    s=db.db.execute('SELECT * FROM evaluation_snapshots WHERE model_id=? AND venue=? AND bar_ts=?',
                   (mid,venue,ts)).fetchone()
    if not s:return False
    db.db.execute('''INSERT OR IGNORE INTO counterfactuals
      (kind,sample_id,model_id,start_ts,due_ts,last_ts,created_ms,keep_state,keep_base,keep_high,decision,initial_bid,initial_ask,initial_keep_state)
      VALUES('sample',?,?,?,?,?,?,?,?,?, 'FOLLOW',?,?,?)''',
      (sid,mid,ts,due,ts,utc_ms(),s['account_state'],s['equity'],s['equity'],
       json.loads(s['account_state'])['last_bid'],json.loads(s['account_state'])['last_ask'],s['account_state']))
    return True


def start_swap(db,outgoing,incoming,bar,bid,ask,features,gain,decision="REPLACE",kind="swap"):
    # TOP entrante comienza con su cuenta TOP propia, no su balance SHADOW.
    if kind=='shadow_swap':
        keep=db.shadow_account(outgoing)
        new=db.shadow_account(incoming) or Account(db.cfg.strategy_capital,db.cfg.entry_usdc,db.cfg.taker,db.cfg.max_dd,direction=db.cfg.direction)
        if new.stopped:raise ValueError('Candidata SHADOW pausada')
    else:
        keep=db.account(outgoing);new=db.account(incoming)
    if new.positions:raise ValueError('Entrante no TOP con posiciones TOP')
    keep.last_bid= new.last_bid=bid;keep.last_ask=new.last_ask=ask
    keep_base=keep.equity(bid,ask);new_base=new.equity(bid,ask)
    # Valor de liquidación neto: equity de mantener ya descuenta el coste de
    # cerrar. En el escenario sustituir, liquidamos exactamente al mismo bid/ask.
    liquidated=unpack(pack(keep)).liquidate(bid,ask,bar,'CF_EXIT')
    if abs(liquidated-keep_base)>1e-7:raise ValueError('MTM y liquidación incompatibles')
    # 1h en todas las ramas; 6h en aproximadamente 1/8; 24h en 1/32.
    # Una rama larga almacena también sus hitos de 1h y 6h, sin ejecutar
    # tres políticas independientes para la misma comparación.
    base=int(db.cfg.manager_horizon_bars)
    horizon=base
    if base==12 and kind=='swap':
        prev=int(db.db.execute("SELECT COUNT(*) FROM counterfactuals WHERE kind='swap'").fetchone()[0])
        if (prev+1)%32==0:horizon=288
        elif (prev+1)%8==0:horizon=72
    due=bar+horizon*BAR_MS
    db.db.execute('''INSERT INTO counterfactuals
      (kind,model_id,peer_id,start_ts,due_ts,last_ts,created_ms,keep_state,replace_state,
       keep_base,replace_base,keep_high,replace_high,features,predicted_gain,decision,initial_bid,initial_ask,initial_keep_state,initial_replace_state)
      VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
      (kind,outgoing['id'],incoming['id'],bar,due,bar,utc_ms(),pack(keep),pack(new),keep_base,new_base,
       keep_base,new_base,features,gain,decision,bid,ask,pack(keep),pack(new)))


def censor(db,r,reason):
    with db.atomic():
        _censor(db,r,reason)

def _censor(db,r,reason):
    invalidate_accounts(db,r['id'])
    db.db.execute("UPDATE counterfactuals SET state='censored',reason=?,resolved_ms=? WHERE id=? AND state='pending'",
                  (reason,utc_ms(),r['id']))
    if r['sample_id'] is not None:
        db.db.execute('UPDATE manager_samples SET resolution=?,resolved_ms=? WHERE id=? AND resolved_ms IS NULL',
                      (reason,utc_ms(),r['sample_id']))


def censor_pending(db,reason):
    with db.atomic():
        for r in db.db.execute("SELECT * FROM counterfactuals WHERE state='pending'").fetchall():_censor(db,r,reason)


@lru_cache(maxsize=128)
def _policy(weights,win,hidden):
    return Policy.unpack(weights,win*5+5,hidden)


def _step(db,mid,acc,bid,ask,ts,candles,cache,opening_quote=None):
    # Misma acción greedy/mascara que PAPER. No callbacks de ejecución ni ledger.
    if acc.stopped:return
    if opening_quote is None:acc.mark(bid,ask,ts)
    if candles is None or acc.stopped:return
    policy,win=POLICIES.from_id(db,mid)
    if opening_quote is not None:
        # REPLAY causal: decidir con la barra PREVIA y ejecutar en la apertura.
        prev=candles[-2]
        prevbid,prevask=quote_from_close(prev['close'],db.cfg.hist_spread_bps)
        if win not in cache:cache[win]=market_observation(candles,len(candles)-2,win)
        obs=np.concatenate([cache[win],acc.state(prevbid,prevask)])
        act,_,_=policy.select(obs,acc.mask(),greedy=True)
        acc.action(act,opening_quote['bid'],opening_quote['ask'],ts)
        acc.mark(bid,ask,ts+BAR_MS-1)
    else:
        if win not in cache:cache[win]=market_observation(candles,len(candles)-1,win)
        obs=np.concatenate([cache[win],acc.state(bid,ask)])
        act,_,_=policy.select(obs,acc.mask(),greedy=True)
        acc.action(act,bid,ask,ts)


def advance(db,q,bar=None,candles=None,cache=None,opening_quote=None):
    with db.atomic():
        return _advance(db,q,bar,candles,cache,opening_quote)

def _advance(db,q,bar=None,candles=None,cache=None,opening_quote=None):
    """Marca a mercado en cada cotización; decide una vez por vela cerrada.
    Repetir una vela no duplica acciones. Si se perdió alguna, censurar.
    """
    if bar is not None and candles is None:
        raise ValueError('No se evalúan contrafactuales sin las velas cerradas completas')
    cache={} if cache is None else cache
    bid,ask=q['bid'],q['ask'];done=0
    for r in db.db.execute("""SELECT id,kind,sample_id,model_id,peer_id,start_ts,due_ts,last_ts,
            keep_base,replace_base,keep_high,keep_adverse,replace_high,replace_adverse
            FROM counterfactuals WHERE state='pending' ORDER BY id""").fetchall():
        if bar is not None:
            if bar<=r['last_ts']:continue
            if bar!=r['last_ts']+BAR_MS or bar>r['due_ts']:
                censor(db,r,'SIN_CONTINUIDAD_DE_VELAS');continue
        try:
            keep,other=_accounts(db,r,bar)
            if bar is None and not keep.positions and (other is None or not other.positions):continue
            _step(db,r['model_id'],keep,bid,ask,bar if bar is not None else q['ts'],candles,cache,opening_quote)
            a=keep.equity(bid,ask);high=max(r['keep_high'],a);adverse=max(r['keep_adverse'],high-a)
            b=bh=ba=None
            if other is not None:
                _step(db,r['peer_id'],other,bid,ask,bar if bar is not None else q['ts'],candles,cache,opening_quote)
                b=other.equity(bid,ask);bh=max(r['replace_high'],b);ba=max(r['replace_adverse'],bh-b)
            finish=bar is not None and bar==r['due_ts']
            da=a-r['keep_base'];delta=b-r['replace_base'] if b is not None else None
            uplift=delta-da if delta is not None else None
            with db.atomic():
                db.db.execute('''UPDATE counterfactuals SET keep_state=?,replace_state=?,last_ts=?,
                   keep_high=?,keep_adverse=?,replace_high=?,replace_adverse=?,keep_delta=?,replace_delta=?,
                   advantage=?,state=?,resolved_ms=?,final_bid=?,final_ask=? WHERE id=? AND state='pending' ''',
                   (pack(keep),pack(other) if other else None,bar if bar is not None else r['last_ts'],
                    high,adverse,bh,ba or 0.,da,delta,uplift,'resolved' if finish else 'pending',
                    utc_ms() if finish else None,bid,ask,r['id']))
                if bar is not None and r['kind']!='sample':
                    elapsed=int((bar-r['start_ts'])//BAR_MS)
                    if elapsed in (int(db.cfg.manager_horizon_bars),72,288) and bar<=r['due_ts']:
                        db.db.execute('''INSERT OR IGNORE INTO cf_horizon_results
                            (cf_id,horizon_bars,completed_ts,keep_delta,replace_delta,advantage,keep_adverse,replace_adverse)
                            VALUES(?,?,?,?,?,?,?,?)''',
                            (r['id'],elapsed,bar,da,delta,uplift,adverse,ba))
                if finish and r['sample_id'] is not None:
                    db.db.execute('''UPDATE manager_samples SET learned_reward=?,resolved_ms=?,resolution='RAMA_CONTINUA'
                         WHERE id=? AND resolved_ms IS NULL''',(da,utc_ms(),r['sample_id']))
                    am.remember_resolved(db,r['sample_id'])
            _remember_accounts(db,r,bar,keep,other,finish)
            done+=int(finish)
        except (ValueError,KeyError,TypeError) as exc:
            invalidate_accounts(db,r['id'])
            censor(db,r,'RAMA_NO_EVALUABLE: '+str(exc)[:150])
    return done


def _labels(db,kind,horizon,dim):
    rows=db.db.execute("""SELECT c.features,h.advantage,c.start_ts FROM cf_horizon_results h
        JOIN counterfactuals c ON c.id=h.cf_id
        WHERE c.kind=? AND h.horizon_bars=? AND c.features IS NOT NULL
        AND h.advantage IS NOT NULL ORDER BY c.id DESC LIMIT 10000""",
        (kind,horizon)).fetchall()
    # Compatibilidad con comparaciones V5.2 ya resueltas antes de crear hitos.
    # Se recupera únicamente el horizonte final registrado, nunca uno inventado.
    old=db.db.execute("""SELECT features,advantage,start_ts FROM counterfactuals
       WHERE kind=? AND state='resolved' AND features IS NOT NULL
       AND advantage IS NOT NULL AND due_ts-start_ts=?
       AND id NOT IN (SELECT cf_id FROM cf_horizon_results WHERE horizon_bars=?)
       ORDER BY id DESC LIMIT 10000""",(kind,horizon*BAR_MS,horizon)).fetchall()
    rows=list(rows)+list(old)
    data=[]
    for r in rows:
        try:
            f=json.loads(r['features'])
            # V5.3 almacenaba 30 variables por red (61 con bias); V5.5 añade
            # cuatro covariables al final de cada red. Las etiquetas antiguas
            # se conservan rellenando esas nuevas dimensiones con cero.
            if len(f)==61 and dim==79:
                f=[f[0]]+f[1:31]+[0.]*9+f[31:61]+[0.]*9
            if len(f)==dim and np.all(np.isfinite(f)):
                data.append((f,float(r['advantage']),int(r['start_ts'])))
        except (TypeError,ValueError):pass
    return data


def fit_horizon(db,dim,kind='swap',horizon_bars=12):
    import math
    from collections import Counter
    data=_labels(db,kind,horizon_bars,dim)
    n=len(data);distinct=len(set(t for _,_,t in data))
    w=np.zeros(dim);mae=.5
    informative=sum(abs(y)>1e-6 for _,y,_ in data)
    ready=n>=12 and distinct>=12 and informative>=6
    if ready:
        X=np.asarray([f for f,_,_ in data]);y=np.asarray([v for _,v,_ in data]);counts=Counter(t for _,_,t in data)
        sw=np.asarray([1./math.sqrt(counts[t]) for _,_,t in data]);A=X.T@(sw[:,None]*X)+3*np.eye(dim)
        w=np.linalg.solve(A,X.T@(sw*y))
        mae=max(.10,float(np.average(np.abs(y-X@w),weights=sw)))
    db.db.execute("""INSERT INTO cf_horizon_weights(kind,horizon_bars,updated_ms,samples,distinct_bars,informative,mae,weights)
      VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(kind,horizon_bars) DO UPDATE SET
      updated_ms=excluded.updated_ms,samples=excluded.samples,distinct_bars=excluded.distinct_bars,
      informative=excluded.informative,mae=excluded.mae,weights=excluded.weights""",
      (kind,horizon_bars,utc_ms(),n,distinct,informative,mae,json_d(w.tolist())))
    return dict(weights=w,n=n,distinct=distinct,informative=informative,mae=mae,ready=ready)


def fit_horizon_models(db,feature_dim,kind='swap'):
    dim=2*feature_dim+1
    horizons=[int(db.cfg.manager_horizon_bars)]
    if int(db.cfg.manager_horizon_bars)==12:horizons.extend([72,288])
    return {h:fit_horizon(db,dim,kind,h) for h in horizons}


def fit_swaps(db,dim,kind='swap'):
    # Mantener interfaz histórica (w,n,distinct). El predictor actualizado
    # utiliza etiquetas de hitos 12/72/288 y no impone sesgo de antigüedad.
    info=fit_horizon(db,dim,kind,int(db.cfg.manager_horizon_bars))
    w,n,distinct=info['weights'],info['n'],info['distinct']
    if kind=='swap':
        db.db.execute('''INSERT INTO counterfactual_weights VALUES(1,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
          updated_ms=excluded.updated_ms,samples=excluded.samples,
          distinct_bars=excluded.distinct_bars,weights=excluded.weights''',
          (utc_ms(),n,distinct,json_d(w.tolist())))
    return w,n,distinct
