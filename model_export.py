"""Exportación LEÍBLE Y REPRODUCIBLE de una única política PPO.

No modifica modelos, tablas, operaciones, datos de cuenta ni motores.
Los pesos NPZ son los bytes originales, incluidos modelos trasladados al archivo SQLite.
"""
from __future__ import annotations

import hashlib
import io
import json
import zlib
import zipfile
from pathlib import Path

from neural import N_ACTIONS, Policy


ACTION_NAMES = [
    'ESPERAR', 'ABRIR_LONG', 'ABRIR_SHORT', 'CERRAR_LONG',
    'CERRAR_SHORT', 'CERRAR_TODAS',
]


def _json(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')


def build_model_bundle(db, model_id: int, source_root: Path) -> bytes:
    """Devuelve un ZIP del modelo sin tocar el estado de SQLite.

    Incluye pesos originales, metadatos completos no binarios, código para
    interpretarlos, y contexto histórico si está conservado en SQLite.
    No reentrena, no recalcula operaciones y no altera el libro mayor.
    """
    model = db.model(model_id)
    if model is None:
        raise KeyError(f'Modelo #{model_id} no encontrado')

    weights = bytes(db.weights_for(model))
    digest = hashlib.sha256(weights).hexdigest()
    if digest != model['sha256']:
        raise RuntimeError('La huella SHA256 de los pesos no coincide con la registrada en SQLite')

    try:
        architecture = json.loads(model['architecture'])
        window, hidden = int(architecture['window']), int(architecture['hidden'])
        if window < 2 or hidden < 1:
            raise ValueError('dimensiones inválidas')
        # np.load(..., allow_pickle=False), dimensiones y nombres de matrices.
        Policy.unpack(weights, 5 * window + 5, hidden)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f'No se pueden verificar la arquitectura y los pesos: {exc}') from exc

    doc = {key: model[key] for key in model.keys()
           if key not in ('weights', 'valid_curve')}
    doc['architecture'] = architecture
    doc['export'] = {
        'format': 'NEURAL_LEAGUE_MODEL_EXPORT_V1',
        'mode': db.cfg.mode,
        'direction': architecture.get('direction','both'),
        'symbol': db.cfg.symbol,
        'interval': db.cfg.interval,
        'policy': ({'indicator':'Indicador técnico paramétrico evolucionado', 'symbolic':'Indicador inventado por programación genética simbólica'}.get(architecture.get('policy_type'),'PPO actor-critic / MLP (2 capas tanh)')),
        'input_dim': 5 * window + 5,
        'market_window_candles': window,
        'ohlcv_values_per_candle': 5,
        'account_state_values': 5,
        'action_count': N_ACTIONS,
        'actions': {str(i): name for i, name in enumerate(ACTION_NAMES)},
        'weights_file': 'pesos_originales.npz',
        'weights_sha256': digest,
        'weights_file_is_original': True,
        'risk_and_execution': {
            'strategy_capital_usdc': db.cfg.strategy_capital,
            'entry_notional_usdc': db.cfg.entry_usdc,
            'taker_rate': db.cfg.taker,
            'historical_spread_bps': db.cfg.hist_spread_bps,
            'max_strategy_drawdown': db.cfg.max_dd,
        },
        'notes': [
            ('La fórmula simbólica contiene un árbol de operadores seguros creado y evolucionado solo con TRAIN.' if architecture.get('policy_type')=='symbolic' else 'La fórmula paramétrica utiliza señales derivadas de OHLCV hasta el cierre observable.' if architecture.get('policy_type')=='indicator' else 'Los pesos no describen reglas explícitas de trading.'),
            'La observación concatena OHLCV normalizado y estado dinámico de cuenta.',
            'Las acciones disponibles dependen de la máscara de posiciones y capital.',
            'No contiene claves ni credenciales de Binance.',
        ],
    }

    bundle: dict[str, bytes] = {
        'pesos_originales.npz': weights,
    }
    if architecture.get('policy_type')=='symbolic':
        from symbolic import formula_text, SymbolicPolicy, FEATURE_NAMES
        symbolic=SymbolicPolicy.unpack(weights,5*window+5,hidden)
        doc['export']['symbolic_formula']=formula_text(symbolic.tree)
        doc['export']['symbolic_feature_names']=list(FEATURE_NAMES)
        doc['export']['symbolic_tree']=symbolic.tree
        doc['export']['symbolic_nodes']=__import__('symbolic').node_size(symbolic.tree)
        bundle['formula_simbolica.txt']=(formula_text(symbolic.tree)+'\n').encode('utf-8')

    # Preservar también la curva OOS binaria de origen si existe.
    if model['valid_curve']:
        curve = bytes(model['valid_curve'])
    elif not model['weights']:
        _old_weights, old_curve = db.archived_weights(model_id)
        curve = old_curve or b''
    else:
        curve = b''
    if curve:
        bundle['curva_oos.float32.zlib'] = curve
        doc['export']['original_oos_curve'] = 'curva_oos.float32.zlib'

    # Adjuntar el dataset ORIGINAL de su ronda, en el mismo formato guardado;
    # no inventar velas ni reconstruir la descarga de Binance desde la web.
    ds = db.db.execute('''SELECT d.id,d.sha256,d.first_ts,d.split_ts,d.last_ts,
            d.source,d.closed_candles FROM datasets d
            JOIN rounds r ON r.dataset_id=d.id WHERE r.id=?''',
            (model['round_id'],)).fetchone()
    if ds:
        candle_blob = bytes(ds['closed_candles'] or db.archived_dataset(ds['id']))
        try:
            raw = zlib.decompress(candle_blob)
        except zlib.error as exc:
            raise RuntimeError(f'El histórico original está corrupto: {exc}') from exc
        if hashlib.sha256(raw).hexdigest() != ds['sha256']:
            raise RuntimeError('SHA256 incorrecto en el histórico de velas')
        candle_count = len(json.loads(raw))
        bundle['datos_originales_velas.json.zlib'] = candle_blob
        doc['export']['historical_dataset'] = {
            'file': 'datos_originales_velas.json.zlib',
            'dataset_id': ds['id'], 'source': ds['source'],
            'candle_count': candle_count, 'sha256_uncompressed': ds['sha256'],
            'first_ts': ds['first_ts'], 'split_ts': ds['split_ts'],
            'last_ts': ds['last_ts'], 'train_bars': db.cfg.train_bars,
            'oos_bars': candle_count - db.cfg.train_bars,
        }
    else:
        doc['export']['historical_dataset'] = None

    # Incluir los registros existentes, SIN ejecutar backtests ni escribir filas.
    history_info = {}
    for stage in ('train', 'oos'):
        archived = db._archived_history(model_id, stage)
        if archived is not None:
            records = archived
        else:
            records = [dict(row) for row in db.db.execute('''SELECT * FROM historical_trades
                  WHERE model_id=? AND stage=? ORDER BY trade_no''', (model_id,stage))]
        if records:
            name = f'trades_{stage}.json'
            bundle[name] = _json(records)
            history_info[stage] = dict(file=name, count=len(records))
        else:
            history_info[stage] = dict(file=None, count=0, note='No hay cierres históricos persistidos')
    doc['export']['trades_historicos'] = history_info

    # Evidencia adicional V5.4: nueve evaluaciones por la misma política congelada.
    robust=db.db.execute('SELECT * FROM robustness_summary WHERE model_id=?',(model_id,)).fetchone()
    if robust is not None:
        robust_doc={k:robust[k] for k in robust.keys() if k!='stitched_curve'}
        robust_doc['segments']=[dict(r) for r in db.db.execute(
            '''SELECT model_id,segment_no,kind,start_ts,end_ts,bars,pnl,drawdown,trades
               FROM robustness_segments WHERE model_id=? ORDER BY segment_no''',(model_id,))]
        # V5.5: los retornos comprimidos se exportan por separado para poder
        # reconstruir las correlaciones históricas sin exponer BLOBs en JSON.
        for segment in db.db.execute(
            'SELECT segment_no,returns_blob FROM robustness_segments WHERE model_id=? ORDER BY segment_no',
            (model_id,)):
            if segment['returns_blob']:
                bundle[f"robustez/segmento_{int(segment['segment_no']):02d}.float32.zlib"] = bytes(segment['returns_blob'])
        bundle['robustez_9_tramos.json']=_json(robust_doc)
        bundle['curva_robustez_virtual.float32.zlib']=bytes(robust['stitched_curve'])
        doc['export']['robustness']={
            'summary_file':'robustez_9_tramos.json',
            'virtual_curve_file':'curva_robustez_virtual.float32.zlib',
            'historical_universe':'archive.market_bars (en respaldo completo, sin duplicar 200k velas por red)',
            'note':'Ocho bloques anteriores a TRAIN/OOS y OOS reciente; cada prueba reinicia cuenta.'}
    else:
        doc['export']['robustness']=None

    # Código exacto de la implementación, para análisis reproducible fuera del dashboard.
    for filename in ('neural.py', 'symbolic.py', 'indicators.py', 'simulator.py', 'market.py', 'config.py'):
        bundle[f'codigo_referencia/{filename}'] = (source_root / filename).read_bytes()

    bundle['modelo.json'] = _json(doc)
    bundle['LEEME_ANALISIS.txt'] = (
        f'NEURAL LEAGUE - MODELO #{model_id}\n\n'
        'pesos_originales.npz contiene pesos PPO, parámetros o una fórmula simbólica, según el tipo de política.\n'
        'modelo.json contiene arquitectura, SHA256, entrenamiento, validación y acciones disponibles.\n'
        'codigo_referencia/ contiene las funciones de observación, inferencia y simulación.\n'
        'datos_originales_velas.json.zlib contiene, si existe, las velas cerradas de su ronda.\n'
        'trades_train.json / trades_oos.json contienen operaciones históricas registradas, si existen.\n'
        'curva_oos.float32.zlib conserva la curva del OOS INMEDIATO.\n'
        'robustez_9_tramos.json y curva_robustez_virtual.float32.zlib guardan la evaluación agregada, si existe.\n'
        'La curva virtual suma PnL de cuentas reiniciadas; no es una estrategia operando 18k velas consecutivas.\n\n'
        'Para análisis técnico, conserva y comparte este paquete de exportación.\n'
        'El archivo NO concede acceso a tu cuenta, NO contiene claves API y NO permite operar por sí solo.\n'
        'Los pesos son NumPy NPZ, sin objetos pickle; para cargar usa np.load(...,allow_pickle=False).\n'
        'Resultados históricos o PAPER no garantizan resultados futuros.\n'
    ).encode('utf-8')

    bundle['MANIFIESTO_SHA256.json'] = _json({
        'format': 'NEURAL_LEAGUE_MODEL_EXPORT_V1',
        'model_id': model_id, 'mode': db.cfg.mode,
        'files_sha256': {name: hashlib.sha256(contents).hexdigest()
                         for name, contents in sorted(bundle.items())},
    })
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,contents in bundle.items():
            z.writestr(name,contents)
    return buf.getvalue()
