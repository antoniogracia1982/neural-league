"""V5.5: predictor de rentabilidad con información de correlación y cartera.

Las métricas de experiencia, operaciones y regularidad son covariables, no
recompensas adicionales. Solo se entrena con etiquetas futuras netas válidas.
TOP y SHADOW usan los mismos datos de mercado, pero cuentas independientes:
no se suman equities de etapas diferentes ni se duplica el capital global.
"""
import json
import hashlib
import math
from collections import Counter
import numpy as np
from market import BAR_MS

# Se versiona explícitamente: muestras y pesos V5.2 no se interpretan con otra semántica.
FEATURES = (
    'bias', 'oos_net', 'oos_cierres', 'train_net',
    'paper_net_activo', 'top_net', 'shadow_net',
    'paper_12', 'paper_72', 'paper_288',
    'suavidad_72', 'suavidad_288', 'concentracion_ganancias',
    'cierres_efectivos', 'cierres_totales', 'velas_efectivas',
    'actividad_72', 'actividad_288', 'max_dd', 'dd_reciente',
    'exposicion', 'exposicion_neta', 'flotante',
    'corr_max', 'corr_media', 'corr_cobertura',
    'retorno_btc_12', 'retorno_btc_72', 'volatilidad_btc_72',
    'inactividad_reciente',
    # V5.5: dependencias adicionales y riesgo agregado de cartera.
    'corr_struct_max', 'corr_robust_max', 'corr_loss_overlap',
    'portfolio_directional_imbalance',
    'corr_recent_signed_mean', 'corr_struct_signed_mean',
    'corr_robust_signed_mean', 'corr_most_negative', 'corr_downside_mean',
)
LEGACY_FEATURES_V53 = 30


def cap(x, limit=4.):
    return max(-limit, min(limit, float(x)))


def _curve(db, mid, venue, limit=289):
    t = 'observations' if venue == 'top' else 'shadow_observations'
    return list(reversed(db.db.execute(
        f'SELECT candle_ts,equity FROM {t} WHERE model_id=? ORDER BY candle_ts DESC LIMIT ?',
        (mid, limit)).fetchall()))


def _curve_info(rows, window):
    if len(rows) < 2:
        return 0., 0., 0.
    cutoff = rows[-1]['candle_ts'] - window * BAR_MS
    seq = [float(r['equity']) for r in rows if r['candle_ts'] >= cutoff]
    if len(seq) < 2:
        return 0., 0., 0.
    movement = np.diff(seq)
    # Regularidad con signo: una caída constante NO obtiene puntuación positiva.
    net = float(seq[-1] - seq[0])
    smoothness = net / (sum(abs(v) for v in movement) + 1e-6)
    peak = np.maximum.accumulate(seq)
    dd = float(max(peak - seq) / max(1., max(peak)))
    return net, smoothness, dd


def market_context(db):
    """Solo información ya publicada hasta la última vela cerrada."""
    bars = db.read_market() or []
    if len(bars) < 73:
        return (0., 0., 0.)
    c = np.asarray([float(b['close']) for b in bars[-73:]], dtype=float)
    if not np.all(np.isfinite(c)) or np.any(c <= 0):
        return (0., 0., 0.)
    ret = np.diff(np.log(c))
    return (cap(float(np.sum(ret[-12:])) * 20),
            cap(float(np.sum(ret)) * 20),
            cap(float(np.std(ret) * math.sqrt(72)) * 40))


def features(db, m, active, corr, context=None):
    mid = m['id']
    status = m['status']
    current = 'top' if status == 'active' else 'shadow'
    sr = db.db.execute('SELECT * FROM shadow_accounts WHERE model_id=?', (mid,)).fetchone()
    if current == 'shadow' and status == 'shadow' and not sr:
        return None
    top_eq = float(m['equity'])
    shadow_eq = float(sr['equity']) if sr else db.cfg.strategy_capital
    top_age = int(m['observed_bars'])
    shadow_age = int(sr['observed_bars']) if sr else 0
    top_closed = int(m['paper_closed'])
    shadow_closed = int(sr['closed']) if sr else 0
    age = top_age + shadow_age
    total_closed = top_closed + shadow_closed
    eq = top_eq if current == 'top' else shadow_eq
    peak = float(m['peak']) if current == 'top' else float(sr['peak']) if sr else db.cfg.strategy_capital
    rows = _curve(db, mid, current)
    p12, _, _ = _curve_info(rows, 12)
    p72, s72, d72 = _curve_info(rows, 72)
    p288, s288, _ = _curve_info(rows, 288)
    table = 'trades' if current == 'top' else 'shadow_trades'
    # 288 velas más recientes: concentración y eventos de cierres temporalmente distinguibles.
    ts = rows[-1]['candle_ts'] if rows else 0
    since = max(0, ts - 288 * BAR_MS)
    trades = db.db.execute(f'''SELECT closed_ts,net FROM {table}
        WHERE model_id=? AND closed_ts>=? ORDER BY closed_ts''', (mid, since)).fetchall()
    profits = [max(0., float(t['net'])) for t in trades]
    concentration = max(profits) / sum(profits) if sum(profits) > 1e-9 else 0.
    effective = len({int(t['closed_ts']) // (6 * BAR_MS) for t in trades})
    recent72 = sum(int(t['closed_ts']) >= ts - 72 * BAR_MS for t in trades) if ts else 0
    opened_table = 'positions' if current == 'top' else 'shadow_positions'
    positions = db.db.execute(f'SELECT side,notional FROM {opened_table} WHERE model_id=?', (mid,)).fetchall()
    gross = sum(float(p['notional']) for p in positions)
    signed = sum(float(p['notional']) * (1 if p['side'] == 'LONG' else -1) for p in positions)
    last = db.latest_quote()
    floating = 0.
    if last and positions:
        acc = db.account(m) if current == 'top' else db.shadow_account(m)
        floating = acc.unreal(float(last['bid']), float(last['ask'])) if acc else 0.
    similarity = corr.against(mid, [a['id'] for a in active if a['id'] != mid])
    if context is None:
        context = market_context(db)
    inactive = (ts - trades[-1]['closed_ts']) / BAR_MS if trades and ts else 288
    exposure = corr.portfolio_exposure()
    return np.asarray((
        1., cap((m['val_pnl'] or 0) / 5), min(1., math.log1p(m['val_trades'] or 0) / 6),
        cap((m['train_pnl'] or 0) / 5), cap((eq - db.cfg.strategy_capital) / 5),
        cap((top_eq - db.cfg.strategy_capital) / 5), cap((shadow_eq - db.cfg.strategy_capital) / 5),
        cap(p12 / 5), cap(p72 / 5), cap(p288 / 5),
        cap(s72), cap(s288), concentration,
        min(1., math.log1p(effective) / 5), min(1., math.log1p(total_closed) / 6),
        min(1., math.log1p(age) / math.log1p(288 * 60)),
        min(2., recent72 / 10), min(2., len(trades) / 20),
        max(0., (peak - eq) / max(peak, 1e-9)) * 5,
        d72 * 5, min(2., gross / 90), cap(signed / 90), cap(floating / 5),
        similarity['max_similarity'] or 0., similarity['mean_similarity'] or 0.,
        similarity['comparable'] / max(1, similarity['compared']),
        *context, min(1., max(0., inactive) / 288),
        similarity.get('structural_max_similarity') or 0.,
        similarity.get('robustness_max_similarity') or 0.,
        similarity.get('mean_loss_overlap') or 0.,
        exposure.get('directional_imbalance', 0.),
        similarity.get('recent_mean_pearson') or 0.,
        similarity.get('structural_mean_pearson') or 0.,
        similarity.get('robustness_mean_pearson') or 0.,
        similarity.get('most_negative_pearson') or 0.,
        similarity.get('mean_downside_pearson') or 0.), dtype=float)


def remember_resolved(db,sample_id,capacity=4000):
    """Reservorio persistente acotado de resultados económicos históricos.

    Algorithm R: cada etiqueta válida pasada tiene probabilidad equivalente
    de ser conservada, incluso muchos meses después de su producción.
    """
    row=db.db.execute('''SELECT id,start_ts,features,learned_reward,resolution
        FROM manager_samples WHERE id=?''',(sample_id,)).fetchone()
    if not row or row['learned_reward'] is None or row['resolution']!='RAMA_CONTINUA':return False
    try:
        vector=json.loads(row['features'])
        if len(vector) not in (LEGACY_FEATURES_V53, len(FEATURES)) or not np.all(np.isfinite(vector)):return False
        if len(vector)==LEGACY_FEATURES_V53:
            vector = vector + [0.] * (len(FEATURES)-LEGACY_FEATURES_V53)
    except (TypeError,ValueError):return False
    seen=int(db.get_meta('manager_v53_memory_seen','0'))+1
    db.set_meta('manager_v53_memory_seen',str(seen))
    if seen<=capacity:slot=seen
    else:
        # Aleatoriedad determinista, no depende del reloj global.
        digest=hashlib.sha256(f'{sample_id}|{row["start_ts"]}|53'.encode()).digest()
        j=int.from_bytes(digest[:8],'big')%seen
        if j>=capacity:return False
        slot=j+1
    db.db.execute('''INSERT INTO manager_replay_memory(slot,sample_id,start_ts,features,reward)
        VALUES(?,?,?,?,?) ON CONFLICT(slot) DO UPDATE SET
        sample_id=excluded.sample_id,start_ts=excluded.start_ts,
        features=excluded.features,reward=excluded.reward''',
        (slot,sample_id,row['start_ts'],row['features'],row['learned_reward']))
    return True


def training_rows(db, limit=10000):
    """Hasta 60% recientes y 40% de memoria histórica diversificada."""
    n_recent=int(limit*.6)
    recent=db.db.execute('''SELECT id,start_ts,features,learned_reward FROM manager_samples
        WHERE learned_reward IS NOT NULL AND resolution='RAMA_CONTINUA'
        ORDER BY id DESC LIMIT ?''',(n_recent,)).fetchall()
    older=db.db.execute('''SELECT sample_id id,start_ts,features,reward learned_reward
        FROM manager_replay_memory ORDER BY slot LIMIT ?''',(limit-n_recent,)).fetchall()
    seen=set();valid=[]
    for r in list(recent)+list(older):
        try:
            if r['id'] in seen:continue
            f=json.loads(r['features'])
            if len(f)==LEGACY_FEATURES_V53:
                f=f+[0.]*(len(FEATURES)-LEGACY_FEATURES_V53)
            if len(f)==len(FEATURES) and np.all(np.isfinite(f)):
                valid.append((r['start_ts'],f,float(r['learned_reward'])))
                seen.add(r['id'])
        except (TypeError,ValueError):pass
    return valid


def fit_predictor(db):
    data = training_rows(db)
    dim = len(FEATURES)
    n = len(data)
    unique = len({x[0] for x in data})
    informative = sum(abs(x[2]) > 1e-6 for x in data)
    A = np.eye(dim) * 3.
    w = np.zeros(dim)
    residual = .35
    trained = unique >= 12 and informative >= 6
    if trained:
        X = np.asarray([x[1] for x in data], dtype=float)
        y = np.asarray([x[2] for x in data], dtype=float)
        counts = Counter(x[0] for x in data)
        # Reduce el peso de muestras que comparten el mismo movimiento BTC.
        sw = np.asarray([1 / math.sqrt(counts[x[0]]) for x in data])
        A = X.T @ (sw[:, None] * X) + np.eye(dim) * 3.
        w = np.linalg.solve(A, X.T @ (sw * y))
        residual = max(.10, float(np.sqrt(np.average((y - X @ w) ** 2, weights=sw))))
    return dict(weights=w, A=A, n=n, distinct=unique, informative=informative,
                trained=trained, residual=residual)


def predict(f, model):
    mean = float(f @ model['weights'])
    var = float(f @ np.linalg.solve(model['A'], f))
    return mean, float(model['residual'] * math.sqrt(max(.0, var)))
