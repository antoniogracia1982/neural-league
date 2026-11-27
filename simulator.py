"""Microcuenta de 100 USDC, fills por bid/ask, comision y 50% taker de penalización.

SIN apalancamiento ni funding real. Esta implementación es exclusivamente PAPER.
"""
import math
from dataclasses import dataclass,field

ACTIONS = ('ESPERAR','ABRIR_LONG','ABRIR_SHORT','CERRAR_LONG','CERRAR_SHORT','CERRAR_TODO')

@dataclass
class Position:
    side: str
    qty: float
    entry: float
    opened_ts: int
    entry_fee: float
    entry_penalty: float
    notional: float
    db_id: int | None = None

@dataclass
class Account:
    initial: float
    entry_usdc: float
    taker: float
    max_dd: float
    cash: float | None = None
    positions: list = field(default_factory=list)
    peak: float | None = None
    closed: int = 0
    realized: float = 0.0
    stopped: bool = False
    last_bid: float = 0.
    last_ask: float = 0.
    on_trade: object = None
    on_open: object = None
    direction: str = 'both'

    def __post_init__(self):
        if self.direction not in ('long','short','both'):
            raise ValueError('Dirección inválida')
        if self.cash is None: self.cash=self.initial
        if self.peak is None: self.peak=self.initial

    def charges(self,notional):
        fee = notional*self.taker
        return fee,fee*0.5

    def unreal(self,bid,ask):
        total=0.
        for p in self.positions:
            liquidation_price=bid if p.side=='LONG' else ask
            gross=p.qty*(liquidation_price-p.entry)*(1 if p.side=='LONG' else -1)
            fee,slip=self.charges(p.qty*liquidation_price)
            total+=gross-fee-slip
        return total

    def equity(self,bid,ask):
        return self.cash+sum(p.notional for p in self.positions)+self.unreal(bid,ask)

    def free_cash(self):
        # Las pérdidas abiertas también reducen el margen libre disponible.
        if self.last_bid>0 and self.last_ask>0:
            occupied=sum(p.notional for p in self.positions)
            return max(0.,min(self.cash,self.equity(self.last_bid,self.last_ask)-occupied))
        return max(0.,self.cash)

    def mask(self):
        can_open=(not self.stopped and self.free_cash() >= self.entry_usdc*(1+self.taker*1.5)
                  and len(self.positions)<int(self.initial//self.entry_usdc))
        long_count=sum(p.side=='LONG' for p in self.positions)
        short_count=len(self.positions)-long_count
        return [True,can_open and self.direction != 'short',can_open and self.direction != 'long',long_count>0,short_count>0,len(self.positions)>0]

    def open(self,side,bid,ask,ts):
        self.last_bid,self.last_ask=bid,ask
        if not self.mask()[1 if side=='LONG' else 2]: return False
        fill=ask if side=='LONG' else bid
        fee,pen=self.charges(self.entry_usdc)
        if self.free_cash() < self.entry_usdc+fee+pen: return False
        qty=self.entry_usdc/fill
        p=Position(side,qty,fill,ts,fee,pen,self.entry_usdc)
        self.cash-=self.entry_usdc+fee+pen
        self.positions.append(p)
        if self.on_open: self.on_open(p)
        return True

    def close(self,side,bid,ask,ts,reason):
        # La cotización del cierre debe estar disponible para auditar la
        # equity MTM, incluso en liquidaciones manuales o por kill switch.
        self.last_bid,self.last_ask=bid,ask
        matches=[p for p in self.positions if side is None or p.side==side]
        if not matches: return None
        p=matches[0]
        fill=bid if p.side=='LONG' else ask
        gross=p.qty*(fill-p.entry)*(1 if p.side=='LONG' else -1)
        exit_n=p.qty*fill
        exitfee,exitpen=self.charges(exit_n)
        net=gross-p.entry_fee-p.entry_penalty-exitfee-exitpen
        self.cash+=p.notional+gross-exitfee-exitpen
        self.positions.remove(p)
        self.closed+=1
        self.realized+=net
        info=dict(side=p.side,entry=p.entry,exit=fill,entry_ts=p.opened_ts,exit_ts=ts,
                  qty=p.qty,notional=p.notional,entry_fee=p.entry_fee,
                  entry_penalty=p.entry_penalty,exit_fee=exitfee,exit_penalty=exitpen,
                  gross=gross,net=net,reason=reason,position_id=p.db_id)
        if self.on_trade: self.on_trade(info)
        return info

    def action(self,idx,bid,ask,ts):
        if not (math.isfinite(bid) and math.isfinite(ask) and 0<bid<=ask):
            raise ValueError('Bid/ask inválidos')
        self.last_bid,self.last_ask=bid,ask
        if self.stopped: return
        if idx==1: self.open('LONG',bid,ask,ts)
        elif idx==2: self.open('SHORT',bid,ask,ts)
        elif idx==3: self.close('LONG',bid,ask,ts,'POLITICA_NEURONAL')
        elif idx==4: self.close('SHORT',bid,ask,ts,'POLITICA_NEURONAL')
        elif idx==5:
            while self.positions: self.close(None,bid,ask,ts,'POLITICA_NEURONAL')
        self.mark(bid,ask,ts)

    def mark(self,bid,ask,ts):
        self.last_bid,self.last_ask=bid,ask
        eq=self.equity(bid,ask)
        self.peak=max(self.peak,eq)
        if eq<=self.peak*(1-self.max_dd)+1e-10:
            self.stopped=True
            while self.positions: self.close(None,bid,ask,ts,'MAX_DRAWDOWN_20_PCT')
        return self.equity(bid,ask)

    def liquidate(self,bid,ask,ts,reason):
        while self.positions: self.close(None,bid,ask,ts,reason)
        return self.equity(bid,ask)

    def state(self,bid,ask):
        long=sum(p.side=='LONG' for p in self.positions)
        short=len(self.positions)-long
        return [self.cash/self.initial,long/6.,short/6.,
                self.equity(bid,ask)/self.initial,self.unreal(bid,ask)/self.initial]


def metrics(initial,points,closed):
    peak=initial
    dd=0.
    for e in points:
        peak=max(peak,e)
        dd=max(dd,(peak-e)/max(peak,1e-9))
    final=points[-1] if points else initial
    return dict(pnl=final-initial,drawdown=dd,trades=closed,
                final_equity=final,score=(final-initial)*1.0-dd*20.0+min(closed,30)*0.003)
