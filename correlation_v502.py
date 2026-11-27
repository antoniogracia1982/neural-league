"""Correlación V5.5 de retornos netos, firmada y alineada por timestamp.

Fuentes:
- PAPER: cambios de equity observados en la misma vela, con ventanas móviles
  independientes de 288 y 2.000 velas.
- ROBUSTEZ/OOS: retornos de los nueve segmentos históricos guardados con sus
  timestamps reales. Nunca se correlacionan curvas virtuales por índice.

Pearson conserva el signo (-1..1). `similarity` es solo la parte positiva
(max(0, Pearson)); no confunde una relación inversa con independencia.
"""
import math
import zlib
import numpy as np
from market import BAR_MS
from storage import unpack_curve


class CorrelationEngine:
    RECENT_BARS = 288
    STRUCTURAL_BARS = 2000
    MIN_RECENT = 30
    MIN_STRUCTURAL = 100
    MIN_ROBUST = 100

    def __init__(self, db, min_live=16, min_oos=30):
        self.db = db
        # Se conservan los argumentos por compatibilidad con consumidores V5.4.
        self.min_live = int(min_live)
        self.min_oos = int(min_oos)
        cfg = getattr(db, 'cfg', None)
        self.recent_bars = int(getattr(cfg, 'correlation_recent_bars', self.RECENT_BARS))
        self.structural_bars = int(getattr(cfg, 'correlation_structural_bars', self.STRUCTURAL_BARS))
        self.min_recent = int(getattr(cfg, 'correlation_min_recent', self.MIN_RECENT))
        self.min_structural = int(getattr(cfg, 'correlation_min_structural', self.MIN_STRUCTURAL))
        self.min_robust = int(getattr(cfg, 'correlation_min_robust', self.MIN_ROBUST))
        self.cache = {}

    def live_returns(self, mid, status, window=STRUCTURAL_BARS):
        """Retorno PAPER neto por vela; la clave es el timestamp de la vela."""
        table = 'observations' if status == 'active' else 'shadow_observations'
        key = ('paper', int(mid), table, int(window))
        if key in self.cache:
            return self.cache[key]
        rows = self.db.db.execute(
            f'''SELECT candle_ts,equity FROM {table}
                WHERE model_id=? ORDER BY candle_ts DESC LIMIT ?''',
            (int(mid), int(window) + 1)).fetchall()[::-1]
        series = {}
        previous = None
        for row in rows:
            ts = int(row['candle_ts'])
            equity = float(row['equity'])
            if previous is not None and ts - previous[0] == self.db.cfg.bar_ms:
                delta = equity - previous[1]
                if math.isfinite(delta):
                    series[ts] = delta
            previous = (ts, equity)
        self.cache[key] = series
        return series

    def robustness_arrays(self, mid):
        """Retornos de robustez como arrays compactos (timestamp, retorno)."""
        key=('robust_arrays',int(mid))
        if key in self.cache:return self.cache[key]
        timestamps=[];values=[]
        rows=self.db.db.execute(
            "SELECT segment_no,start_ts,bars,returns_blob FROM robustness_segments WHERE model_id=? ORDER BY segment_no",
            (int(mid),)).fetchall()
        complete=self.has_full_robustness(mid)
        has_saved=False
        for row in (rows if complete else []):
            blob=row['returns_blob'] if 'returns_blob' in row.keys() else None
            if not blob:continue
            try:
                part=np.frombuffer(zlib.decompress(blob),dtype='<f4')
                if len(part)!=int(row['bars']) or not np.isfinite(part).all():continue
                start=int(row['start_ts'])
                timestamps.append(start+np.arange(len(part),dtype=np.int64)*self.db.cfg.bar_ms)
                values.append(part)
                has_saved=True
            except (ValueError,zlib.error,TypeError):continue
        if not (has_saved and len(timestamps)==9):
            timestamps=[];values=[]
            row=self.db.db.execute(
                "SELECT r.split_ts,m.valid_curve FROM models m JOIN rounds r ON r.id=m.round_id WHERE m.id=?",
                (int(mid),)).fetchone()
            curve_blob=row['valid_curve'] if row else None
            if row and curve_blob is None:
                try:curve_blob=self.db.archived_weights(int(mid))[1]
                except (RuntimeError,KeyError,TypeError):curve_blob=None
            if row and curve_blob is not None and row['split_ts'] is not None:
                try:
                    curve=unpack_curve(curve_blob)
                    timestamps.append(int(row['split_ts'])+np.arange(len(curve),dtype=np.int64)*self.db.cfg.bar_ms)
                    values.append(np.asarray(curve,dtype=np.float64))
                except (ValueError,TypeError):pass
        if timestamps:
            ts=np.concatenate(timestamps);ret=np.concatenate(values)
            order=np.argsort(ts,kind='mergesort');ts=ts[order];ret=ret[order]
            if len(ts)>1:
                keep=np.concatenate(([True],ts[1:]!=ts[:-1]))
                ts=ts[keep];ret=ret[keep]
        else:
            ts=np.asarray([],dtype=np.int64);ret=np.asarray([],dtype=np.float64)
        self.cache[key]=(ts,ret)
        return self.cache[key]

    def robustness_returns(self, mid):
        """Compatibilidad: vista diccionario de los retornos por timestamp."""
        ts,values=self.robustness_arrays(mid)
        return {int(t):float(v) for t,v in zip(ts,values)}

    # Compatibilidad con el nombre que utilizaba V5.4.
    def oos_returns(self, mid):
        return self.robustness_returns(mid)

    def has_full_robustness(self, mid):
        key=('robust_full',int(mid))
        if key in self.cache:return self.cache[key]
        row=self.db.db.execute('''SELECT COUNT(*) n,COALESCE(SUM(bars),0) bars
            FROM robustness_segments WHERE model_id=? AND returns_blob IS NOT NULL''',
            (int(mid),)).fetchone()
        complete=bool(row and int(row['n'])==9 and int(row['bars'])==18000)
        self.cache[key]=complete
        return complete

    @staticmethod
    def _stat(a, b, source, minimum):
        common = sorted(a.keys() & b.keys())
        if len(common) < int(minimum):
            return None
        x = np.asarray([a[t] for t in common], dtype=float)
        y = np.asarray([b[t] for t in common], dtype=float)
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            return None
        if np.std(x) < 1e-9 or np.std(y) < 1e-9:
            return None
        rho = float(np.corrcoef(x, y)[0, 1])
        if not math.isfinite(rho):
            return None
        rho = max(-1., min(1., rho))
        loss_x = x < 0
        loss_y = y < 0
        joint = int(np.count_nonzero(loss_x & loss_y))
        union = int(np.count_nonzero(loss_x | loss_y))
        dx = np.minimum(x, 0.)
        dy = np.minimum(y, 0.)
        downside = None
        if np.std(dx) >= 1e-9 and np.std(dy) >= 1e-9:
            candidate = float(np.corrcoef(dx, dy)[0, 1])
            if math.isfinite(candidate):
                downside = max(-1., min(1., candidate))
        return dict(
            pearson=rho,
            similarity=max(0., rho),
            observations=len(common),
            source=source,
            loss_overlap=(joint / union) if union else 0.,
            joint_loss_rate=joint / len(common),
            downside_pearson=downside,
            first_ts=int(common[0]),
            last_ts=int(common[-1]),
        )

    @staticmethod
    def _stat_arrays(ts_a, values_a, ts_b, values_b, source, minimum, tail=None, bar_ms=BAR_MS):
        if len(ts_a)==0 or len(ts_b)==0:return None
        common,ia,ib=np.intersect1d(ts_a,ts_b,assume_unique=True,return_indices=True)
        if tail is not None and len(common):
            cutoff=int(common[-1])-(int(tail)-1)*bar_ms
            mask=common>=cutoff
            common=common[mask];ia=ia[mask];ib=ib[mask]
        if len(common)<int(minimum):return None
        x=np.asarray(values_a[ia],dtype=float);y=np.asarray(values_b[ib],dtype=float)
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.std(x)<1e-9 or np.std(y)<1e-9:return None
        rho=float(np.corrcoef(x,y)[0,1])
        if not math.isfinite(rho):return None
        rho=max(-1.,min(1.,rho));lx=x<0;ly=y<0
        joint=int(np.count_nonzero(lx&ly));union=int(np.count_nonzero(lx|ly))
        dx=np.minimum(x,0.);dy=np.minimum(y,0.);downside=None
        if np.std(dx)>=1e-9 and np.std(dy)>=1e-9:
            value=float(np.corrcoef(dx,dy)[0,1])
            if math.isfinite(value):downside=max(-1.,min(1.,value))
        return dict(pearson=rho,similarity=max(0.,rho),observations=len(common),source=source,
                    loss_overlap=(joint/union) if union else 0.,joint_loss_rate=joint/len(common),
                    downside_pearson=downside,first_ts=int(common[0]),last_ts=int(common[-1]))

    @classmethod
    def _window_stat(cls, a, b, bars, source, minimum, bar_ms=BAR_MS):
        common=sorted(a.keys() & b.keys())
        if not common:return None
        cutoff=common[-1]-(int(bars)-1)*bar_ms
        aa={t:a[t] for t in common if t>=cutoff}
        bb={t:b[t] for t in common if t>=cutoff}
        return cls._stat(aa,bb,source,minimum)

    @staticmethod
    def _tail(series, bars):
        if not series:
            return {}
        keys = sorted(series)[-int(bars):]
        return {k: series[k] for k in keys}

    def pair(self, a, b, include_robust=True):
        a = int(a); b = int(b)
        if a == b:
            identical = dict(pearson=1., similarity=1., observations=0,
                             source='IDENTICO', loss_overlap=1., joint_loss_rate=0.,
                             downside_pearson=1.)
            return dict(identical, recent=identical, structural=identical,
                        robustness=identical)
        key = ('pair_v55', min(a, b), max(a, b), bool(include_robust))
        if key in self.cache:
            return self.cache[key]

        rows = self.db.db.execute(
            'SELECT id,status FROM models WHERE id IN (?,?)', (a, b)).fetchall()
        statuses = {int(r['id']): r['status'] for r in rows}
        recent = structural = robust = None
        source = 'ROBUSTEZ_9'

        if len(statuses) == 2 and all(statuses[x] in ('active', 'shadow') for x in (a, b)):
            status_a, status_b = statuses[a], statuses[b]
            aa = self.live_returns(a, status_a, self.structural_bars)
            bb = self.live_returns(b, status_b, self.structural_bars)
            recent = self._window_stat(aa,bb,self.recent_bars,
                                       f'PAPER_{self.recent_bars}',self.min_recent,self.db.cfg.bar_ms)
            structural = self._window_stat(aa,bb,self.structural_bars,
                                           f'PAPER_{self.structural_bars}',self.min_structural,self.db.cfg.bar_ms)
            if recent is not None or structural is not None:
                source = 'PAPER'

        # Si PAPER no alcanza muestra, se usa OOS/robustez. Además, cuando
        # ambos modelos tienen los nueve segmentos completos, se calcula esa
        # tercera medida SIEMPRE, aunque ya exista PAPER suficiente.
        full_nine=bool(include_robust and self.has_full_robustness(a) and self.has_full_robustness(b))
        if recent is None or structural is None or full_nine:
            ta,va=self.robustness_arrays(a)
            tb,vb=self.robustness_arrays(b)
            if len(ta) and len(tb):
                if recent is None:
                    recent=self._stat_arrays(ta,va,tb,vb,'OOS_RECIENTE',self.min_recent,
                                             tail=self.recent_bars,bar_ms=self.db.cfg.bar_ms)
                if structural is None:
                    structural=self._stat_arrays(ta,va,tb,vb,f'OOS_{self.structural_bars}',
                                                 self.min_structural,tail=self.structural_bars,bar_ms=self.db.cfg.bar_ms)
                if full_nine:
                    robust=self._stat_arrays(ta,va,tb,vb,'ROBUSTEZ_9',self.min_robust)
                if source != 'PAPER':
                    source = 'ROBUSTEZ_9' if robust is not None else 'OOS'

        available = [x for x in (recent, structural, robust) if x is not None]
        if not available:
            result = None
        else:
            # La vista principal conserva el Pearson reciente; si aún no hay
            # suficientes datos, cae a la mejor ventana disponible.
            primary = recent or structural or robust
            result = dict(primary)
            max_window=max((x for x in available),key=lambda x:x['similarity'])
            result.update(
                recent=recent,
                structural=structural,
                robustness=robust,
                source=source,
                max_similarity=max_window['similarity'],
                max_similarity_source=max_window['source'],
                mean_similarity=float(np.mean([x['similarity'] for x in available])),
                max_positive_pearson=max(x['pearson'] for x in available),
                min_pearson=min(x['pearson'] for x in available),
                mean_loss_overlap=float(np.mean([x['loss_overlap'] for x in available])),
            )
        self.cache[key] = result
        return result

    def against(self, mid, active_ids):
        comparisons = []
        for other in active_ids:
            if int(other) == int(mid):
                continue
            corr = self.pair(mid, other)
            if corr is not None:
                comparisons.append(dict(model_id=int(other), **corr))
        compared = len([x for x in active_ids if int(x) != int(mid)])
        if not comparisons:
            return dict(max_similarity=None, mean_similarity=None, most_similar=None,
                        source=None, observations=0, comparable=0, compared=compared,
                        recent_max_pearson=None, structural_max_pearson=None,
                        robustness_max_pearson=None, mean_loss_overlap=None,
                        most_negative_pearson=None)

        def values(window, field):
            return [x[window][field] for x in comparisons if x.get(window) is not None]

        recent_sim = values('recent', 'similarity')
        structural_sim = values('structural', 'similarity')
        robust_sim = values('robustness', 'similarity')
        scored = [(x.get('max_similarity', x['similarity']), x) for x in comparisons]
        nearest = max(scored, key=lambda v: v[0])[1]
        all_pearson = [v for x in comparisons for v in
                       [x.get('recent', {}).get('pearson') if x.get('recent') else None,
                        x.get('structural', {}).get('pearson') if x.get('structural') else None,
                        x.get('robustness', {}).get('pearson') if x.get('robustness') else None]
                       if v is not None]
        downside_values=[v for x in comparisons for v in
                         [x.get('recent',{}).get('downside_pearson') if x.get('recent') else None,
                          x.get('structural',{}).get('downside_pearson') if x.get('structural') else None,
                          x.get('robustness',{}).get('downside_pearson') if x.get('robustness') else None]
                         if v is not None]
        recent_signed=values('recent','pearson')
        structural_signed=values('structural','pearson')
        robust_signed=values('robustness','pearson')
        return dict(
            max_similarity=float(max(x[0] for x in scored)),
            mean_similarity=float(np.mean(recent_sim or [x['similarity'] for x in comparisons])),
            most_similar=int(nearest['model_id']), source=nearest.get('max_similarity_source',nearest['source']),
            observations=int(nearest['observations']), comparable=len(comparisons),
            compared=compared,
            recent_max_pearson=max(values('recent', 'pearson')) if values('recent', 'pearson') else None,
            structural_max_pearson=max(values('structural', 'pearson')) if values('structural', 'pearson') else None,
            robustness_max_pearson=max(values('robustness', 'pearson')) if values('robustness', 'pearson') else None,
            recent_max_similarity=max(recent_sim) if recent_sim else None,
            structural_max_similarity=max(structural_sim) if structural_sim else None,
            robustness_max_similarity=max(robust_sim) if robust_sim else None,
            mean_loss_overlap=float(np.mean([x.get('mean_loss_overlap', x.get('loss_overlap', 0.)) for x in comparisons])),
            most_negative_pearson=min(all_pearson) if all_pearson else None,
            recent_mean_pearson=float(np.mean(recent_signed)) if recent_signed else None,
            structural_mean_pearson=float(np.mean(structural_signed)) if structural_signed else None,
            robustness_mean_pearson=float(np.mean(robust_signed)) if robust_signed else None,
            mean_downside_pearson=float(np.mean(downside_values)) if downside_values else None,
        )

    def portfolio_exposure(self):
        key=('portfolio_exposure',)
        if key in self.cache:return self.cache[key]
        rows = self.db.db.execute('SELECT side,notional FROM positions').fetchall()
        long_notional = sum(float(r['notional']) for r in rows if r['side'] == 'LONG')
        short_notional = sum(float(r['notional']) for r in rows if r['side'] == 'SHORT')
        gross = long_notional + short_notional
        net = long_notional - short_notional
        result=dict(long_notional=long_notional, short_notional=short_notional,
                    gross_notional=gross, net_notional=net,
                    directional_imbalance=abs(net) / gross if gross else 0.,
                    long_positions=sum(1 for r in rows if r['side'] == 'LONG'),
                    short_positions=sum(1 for r in rows if r['side'] == 'SHORT'))
        self.cache[key]=result
        return result

    def matrix(self, models, include_robust=True):
        ids = [int(m['id']) if not isinstance(m, int) else int(m) for m in models]
        cells = []
        for i, a in enumerate(ids):
            row = []
            for j, b in enumerate(ids):
                row.append(self.pair(a, b,include_robust=include_robust) if i != j else
                           dict(pearson=1., similarity=1., observations=0, source='IDENTICO',
                                recent=dict(pearson=1., similarity=1., observations=0, source='IDENTICO'),
                                structural=None, robustness=None, loss_overlap=1.))
            cells.append(row)
        return dict(ids=ids, cells=cells, metric='Pearson firmado (-1..1)',
                    include_robust=bool(include_robust),
                    windows=dict(recent_bars=self.recent_bars,
                                 structural_bars=self.structural_bars,
                                 robustness='nueve segmentos alineados por timestamp'),
                    disclaimer='PAPER es prospectivo. Robustez/OOS es retrospectivo; N/D significa muestra insuficiente.')
