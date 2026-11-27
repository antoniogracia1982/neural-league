"""Configuración estrictamente local y libre de credenciales de trading."""
import os
import json
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
DATA = ROOT / 'data'
LOGS = ROOT / 'logs'
DATA.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


def env(name, default, kind):
    v = os.environ.get(name, str(default))
    if kind is bool:
        return v.lower() in ('1','true','yes','on')
    return kind(v)


@dataclass(frozen=True)
class Config:
    mode: str = env('BTC_MODE','binance',str)
    symbol: str = env('BTC_SYMBOL','BTCUSDC',str)
    interval: str = env('BTC_INTERVAL','5m',str)
    host: str = env('BTC_HOST','127.0.0.1',str)
    port: int = env('BTC_PORT',8501,int)
    history_bars: int = 4000
    train_bars: int = 2000
    oos_bars: int = 2000
    robust_blocks: int = 8
    robust_block_bars: int = 2000
    lab_variant: str = env('BTC_LAB_VARIANT','learned',str)
    lab_neural_fraction: float = env('BTC_LAB_NEURAL_FRACTION',0.70,float)
    lab_symbolic_fraction: float = env('BTC_LAB_SYMBOLIC_FRACTION',0.15,float)
    lab_universe_bars: int = env('BTC_LAB_UNIVERSE_BARS',1000000,int)
    lab_warmup_bars: int = env('BTC_LAB_WARMUP_BARS',30000,int)
    lab_bars_per_tick: int = env('BTC_LAB_BARS_PER_TICK',1000,int)
    lab_tick_seconds: float = env('BTC_LAB_TICK_SECONDS',60,float)
    lab_research_every_bars: int = env('BTC_LAB_RESEARCH_EVERY_BARS',1000,int)
    lab_manager_every_bars: int = env('BTC_LAB_MANAGER_EVERY_BARS',12,int)
    lab_future_horizon_bars: int = env('BTC_LAB_FUTURE_HORIZON_BARS',2000,int)
    lab_explore_rate: float = env('BTC_LAB_EXPLORE_RATE',0.20,float)
    lab_max_research_bars: int = env('BTC_LAB_MAX_RESEARCH_BARS',200000,int)
    lab_holdout_fraction: float = env('BTC_LAB_HOLDOUT_FRACTION',0.15,float)
    round_seconds: int = env('BTC_ROUND_SECONDS',300,int)
    candidates_per_round: int = env('BTC_CANDIDATES_PER_ROUND',8,int)
    train_episodes: int = env('BTC_TRAIN_EPISODES',2,int)
    ppo_epochs: int = env('BTC_PPO_EPOCHS',3,int)
    window: int = env('BTC_WINDOW',16,int)
    hidden: int = env('BTC_HIDDEN',48,int)
    seed: int = env('BTC_SEED',20261118,int)
    strategy_capital: float = env('BTC_STRATEGY_CAPITAL',100,float)
    entry_usdc: float = env('BTC_ENTRY_USDC',15,float)
    max_active: int = min(20, env('BTC_MAX_ACTIVE',20,int))
    global_capital: float = env('BTC_GLOBAL_CAPITAL',5000,float)
    global_floor: float = env('BTC_GLOBAL_FLOOR',4000,float)
    max_dd: float = env('BTC_MAX_DRAWDOWN',0.20,float)
    taker: float = env('BTC_TAKER_RATE',0.0004,float)
    hist_spread_bps: float = env('BTC_HIST_SPREAD_BPS',2,float)
    manager_seconds: int = env('BTC_MANAGER_SECONDS',300,int)
    manager_horizon_bars: int = env('BTC_MANAGER_HORIZON_BARS',12,int)
    max_shadow: int = env('BTC_MAX_SHADOW',80,int)
    min_shadow_bars: int = env('BTC_MIN_SHADOW_BARS',12,int)
    min_shadow_trades: int = env('BTC_MIN_SHADOW_TRADES',1,int)
    manager_min_tenure_bars: int = env('BTC_MANAGER_MIN_TENURE_BARS',12,int)
    min_valid_trades: int = env('BTC_MIN_VALID_TRADES',6,int)
    min_survival_bars: int = env('BTC_MIN_SURVIVAL_BARS',24,int)
    min_survival_trades: int = env('BTC_MIN_SURVIVAL_TRADES',4,int)
    replace_margin: float = env('BTC_REPLACE_MARGIN',1.5,float)
    max_corr: float = env('BTC_MAX_CORRELATION',0.97,float)
    correlation_recent_bars: int = env('BTC_CORRELATION_RECENT_BARS',288,int)
    correlation_structural_bars: int = env('BTC_CORRELATION_STRUCTURAL_BARS',2000,int)
    correlation_min_recent: int = env('BTC_CORRELATION_MIN_RECENT',30,int)
    correlation_min_structural: int = env('BTC_CORRELATION_MIN_STRUCTURAL',100,int)
    correlation_min_robust: int = env('BTC_CORRELATION_MIN_ROBUST',100,int)
    portfolio_min_common_bars: int = env('BTC_PORTFOLIO_MIN_COMMON_BARS',24,int)
    portfolio_min_coverage: float = env('BTC_PORTFOLIO_MIN_COVERAGE',0.80,float)
    candidate_rotation: int = env('BTC_CANDIDATE_ROTATION',64,int)
    archive_batch: int = env('BTC_ARCHIVE_BATCH',48,int)
    poll_seconds: float = env('BTC_POLL_SECONDS',10,float)

    direction: str = env('BTC_DIRECTION','both',str)

    def __post_init__(self):
        if self.mode=='laboratory':
            # La interfaz guarda esta configuración antes del primer experimento.
            settings=DATA/'laboratory_settings.json'
            if settings.is_file():
                allowed={'lab_universe_bars','lab_warmup_bars','lab_bars_per_tick','lab_tick_seconds',
                         'lab_research_every_bars','lab_manager_every_bars','lab_future_horizon_bars',
                         'lab_explore_rate','lab_max_research_bars','lab_holdout_fraction','train_bars','oos_bars',
                         'robust_blocks','robust_block_bars','round_seconds','interval','lab_neural_fraction','lab_symbolic_fraction'}
                stored=json.loads(settings.read_text(encoding='utf-8'))
                # Un experimento antiguo contenía 100% PPO: no cambiar esa mezcla en una actualización.
                if 'lab_neural_fraction' not in stored:object.__setattr__(self,'lab_neural_fraction',1.0)
                # Un LAB ya iniciado en V5.6.4 no cambia de familias al actualizar.
                if 'lab_symbolic_fraction' not in stored:object.__setattr__(self,'lab_symbolic_fraction',0.0)
                for key,value in stored.items():
                    if key in allowed:object.__setattr__(self,key,value)
            object.__setattr__(self,'history_bars',self.train_bars+self.oos_bars)
        else:
            object.__setattr__(self,'oos_bars',self.history_bars-self.train_bars)
        if self.interval not in ('5m','15m','30m','1h','4h','8h','1d','1w'):
            raise ValueError('Temporalidad no soportada')
        if not (0<=self.lab_neural_fraction<=1 and 0<=self.lab_symbolic_fraction<=1 and
                self.lab_neural_fraction+self.lab_symbolic_fraction<=1.000000001):
            raise ValueError('Las fracciones PPO + simbólica deben sumar como máximo 1. El resto son indicadores paramétricos.')
        if self.direction not in ('long','short','both'):
            raise ValueError('Dirección inválida: long, short o both')
        if self.mode not in ('binance','demo','laboratory') or self.symbol != 'BTCUSDC':
            raise ValueError('Solo BTCUSDC; modos binance, demo o laboratory')
        if self.entry_usdc <= 0 or self.strategy_capital < 2*self.entry_usdc:
            raise ValueError('Capital/entrada incompatible')
        if not (0 < self.max_dd < 1) or self.max_active < 1:
            raise ValueError('Limites de riesgo no validos')
        if not (0 < self.global_floor < self.global_capital):
            raise ValueError('Suelo global invalido')
        if self.round_seconds < 5 or self.candidates_per_round < 1 or self.train_episodes < 1:
            raise ValueError('Entrenamiento/reloj invalido')
        if (self.history_bars != self.train_bars + self.oos_bars or
            (self.mode!='laboratory' and self.history_bars!=2*self.train_bars) or
            self.max_shadow<1 or self.manager_horizon_bars<1):
            raise ValueError('Configuración de ventanas/gestora inválida')
        if self.window < 2 or self.window > 100 or self.hidden < 8:
            raise ValueError('Arquitectura invalida')
        if not (0 < self.max_corr <= 1):
            raise ValueError('La correlación máxima debe estar entre 0 y 1')
        if self.candidate_rotation < 1 or self.archive_batch < 1:
            raise ValueError('Rotación/archivo inválidos')
        if (self.correlation_recent_bars < 30 or self.correlation_structural_bars < self.correlation_recent_bars
                or self.correlation_min_recent < 2 or self.correlation_min_structural < self.correlation_min_recent
                or self.correlation_min_robust < 2 or self.portfolio_min_common_bars < 2
                or not (0.0 < self.portfolio_min_coverage <= 1.0)):
            raise ValueError('Configuración de correlación/cartera inválida')
        if self.mode=='laboratory':
            if self.lab_variant not in ('learned','legacy'):
                raise ValueError('Variante A/B de laboratorio inválida')
            minimum=self.history_bars+self.robust_blocks*self.robust_block_bars+self.window
            if (self.train_bars<24 or self.oos_bars<24 or self.robust_blocks<1 or
                self.robust_block_bars<16 or self.lab_warmup_bars<minimum or
                self.lab_universe_bars<=self.lab_warmup_bars+self.lab_future_horizon_bars or
                self.lab_bars_per_tick<1 or self.lab_tick_seconds<0 or
                self.lab_research_every_bars<1 or self.lab_manager_every_bars<1 or
                self.lab_future_horizon_bars<12 or not 0<=self.lab_explore_rate<=1 or
                self.lab_max_research_bars<minimum or
                not 0.05<=self.lab_holdout_fraction<=.40 or
                int(self.lab_universe_bars*(1-self.lab_holdout_fraction))<=self.lab_warmup_bars+self.lab_future_horizon_bars):
                raise ValueError('Parámetros del laboratorio incompatibles: faltan velas para tramos o validación futura')
        if self.taker < 0 or self.hist_spread_bps < 0:
            raise ValueError('Costes invalidos')

    @property
    def database(self):
        return DATA / f'neural_{self.mode}.sqlite3'

    @property
    def archive_database(self):
        return DATA / f'archive_{self.mode}.sqlite3'

    @property
    def input_dim(self):
        return 5*self.window + 5

    @property
    def risk_signature(self):
        return f'{self.strategy_capital}|{self.entry_usdc}|{self.global_capital}|{self.global_floor}|{self.max_dd}|{self.taker}|{self.hist_spread_bps}'

    @property
    def bar_ms(self):
        from market import INTERVAL_MS
        return INTERVAL_MS[self.interval]
