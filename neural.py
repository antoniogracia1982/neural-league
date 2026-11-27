"""Políticas neuronales PPO (actor-critic) entrenadas directamente con OHLCV.

No hay indicadores técnicos, nombres de patrones ni reglas alcistas/bajistas.
Sí hay definición de acciones, costes, recompensa económica y límites de riesgo.
"""
import io
import math
import numpy as np
from simulator import Account, metrics
from market import quote_from_close

N_ACTIONS=6
from market import BAR_MS as BAR_LENGTH_MS


def market_observation(candles,t,window):
    """Solo datos disponibles hasta el cierre de t; normalización, NO indicadores."""
    start=max(0,t-window+1)
    seq=candles[start:t+1]
    if len(seq)<window: seq=[seq[0]]*(window-len(seq))+seq
    base=max(float(seq[-1]['close']),1e-8)
    vol=np.log1p(np.maximum([r['volume'] for r in seq],0.))
    vm=float(np.mean(vol))
    vs=float(np.std(vol))+1.0
    out=[]
    for i,r in enumerate(seq):
        out.extend([float(np.clip(np.log(max(float(r[k]),1e-8)/base)*100.,-2.,2.))
                    for k in ('open','high','low','close')])
        out.append(float(np.clip((vol[i]-vm)/vs,-3,3)))
    return np.asarray(out,dtype=np.float64)


def precompute_market_observations(candles,window):
    """OHLCV causal vectorizado por bloques con memoria máxima acotada.

    Equivale a market_observation() en cada barra (diferencia de redondeo
    floating-point despreciable), con relleno inicial de la primera vela.
    Nunca extrae una vela posterior al instante observado.
    """
    if not candles:
        raise ValueError('No se pueden precalcular observaciones vacías')
    if window<1:raise ValueError('Ventana de mercado inválida')
    values=np.asarray([[float(r[k]) for k in ('open','high','low','close','volume')]
                       for r in candles],dtype=np.float64)
    # Las ventanas son vistas, no copias del histórico completo.
    padded=np.concatenate((np.repeat(values[:1],window-1,axis=0),values),axis=0)
    frames=np.lib.stride_tricks.sliding_window_view(padded,window,axis=0).transpose(0,2,1)
    out=np.empty((len(candles),window*5),dtype=np.float64)
    # El tamaño de bloque impide crear un tensor grande para universos de 1M.
    for start in range(0,len(candles),4096):
        stop=min(len(candles),start+4096)
        bars=frames[start:stop]
        base=np.maximum(bars[:,-1,3],1e-8)
        price=np.clip(np.log(np.maximum(bars[:,:,:4],1e-8)/base[:,None,None])*100.,-2.,2.)
        vol=np.log1p(np.maximum(bars[:,:,4],0.))
        mean=vol.mean(axis=1,keepdims=True)
        sd=vol.std(axis=1,keepdims=True)+1.0
        volume=np.clip((vol-mean)/sd,-3.,3.)
        dest=out[start:stop].reshape(-1,window,5)
        dest[:,:,:4]=price
        dest[:,:,4]=volume
    return out


class Policy:
    def __init__(self,dim,hidden,rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        self.dim,self.hidden=dim,hidden
        self.p={
            'w1':rng.normal(0,0.75/np.sqrt(dim),(dim,hidden)),
            'b1':np.zeros(hidden),
            'w2':rng.normal(0,0.75/np.sqrt(hidden),(hidden,hidden)),
            'b2':np.zeros(hidden),
            'wp':rng.normal(0,0.45/np.sqrt(hidden),(hidden,N_ACTIONS)),
            'bp':np.zeros(N_ACTIONS),
            'wv':rng.normal(0,0.45/np.sqrt(hidden),(hidden,1)),
            'bv':np.zeros(1),
        }
        self.opt_m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.opt_v={k:np.zeros_like(v) for k,v in self.p.items()}
        self.opt_t=0

    def forward(self,x,mask=None,cache=False):
        if x.ndim==1: x=x[None,:]
        a=np.tanh(x@self.p['w1']+self.p['b1'])
        b=np.tanh(a@self.p['w2']+self.p['b2'])
        logits=b@self.p['wp']+self.p['bp']
        if mask is not None:
            m=np.asarray(mask,dtype=bool)
            if m.ndim==1: m=m[None,:]
            logits=np.where(m,logits,-1.e9)
        z=logits-np.max(logits,axis=1,keepdims=True)
        exp=np.exp(z)
        prob=exp/exp.sum(axis=1,keepdims=True)
        val=(b@self.p['wv']+self.p['bv']).ravel()
        return (prob,val,(x,a,b)) if cache else (prob,val)

    def select(self,obs,mask,rng=None,greedy=False):
        prob,value=self.forward(obs,np.asarray(mask,bool))
        idx=int(np.argmax(prob[0])) if greedy else int(rng.choice(N_ACTIONS,p=prob[0]))
        return idx,float(np.log(max(prob[0,idx],1e-12))),float(value[0])

    def update(self,obs,mask,actions,oldlog,adv,returns,epochs,rng,lr=0.0007):
        n=len(actions)
        if n==0:return
        # PPO clipped objective con entropía; gradiente analítico y Adam.
        for _ in range(epochs):
            order=rng.permutation(n)
            for chunk in np.array_split(order,max(1,math.ceil(n/256))):
                x=obs[chunk]
                p,v,(x,h1,h2)=self.forward(x,mask[chunk],cache=True)
                act=actions[chunk]
                ratio=np.exp(np.clip(np.log(np.maximum(p[np.arange(len(chunk)),act],1e-12))-oldlog[chunk],-10,10))
                advantage=adv[chunk]
                clipped=((advantage>=0)&(ratio>1.2))|((advantage<0)&(ratio<0.8))
                strength=np.where(clipped,0.,-advantage*ratio)/len(chunk)
                one=np.zeros_like(p)
                one[np.arange(len(chunk)),act]=1.
                dl=strength[:,None]*(one-p)
                logp=np.log(np.maximum(p,1e-12))
                entropy_part=p*(logp-np.sum(p*logp,axis=1,keepdims=True))
                dl+=0.003*entropy_part/len(chunk)
                dl=np.where(mask[chunk],dl,0.)
                dv=(0.25*(v-returns[chunk])/len(chunk))[:,None]
                grad={}
                grad['wp']=h2.T@dl
                grad['bp']=dl.sum(axis=0)
                grad['wv']=h2.T@dv
                grad['bv']=dv.sum(axis=0)
                dz2=(dl@self.p['wp'].T+dv@self.p['wv'].T)*(1-h2*h2)
                grad['w2']=h1.T@dz2
                grad['b2']=dz2.sum(axis=0)
                dz1=(dz2@self.p['w2'].T)*(1-h1*h1)
                grad['w1']=x.T@dz1
                grad['b1']=dz1.sum(axis=0)
                norm=math.sqrt(sum(float(np.sum(g*g)) for g in grad.values()))
                scale=min(1.,1.0/max(norm,1e-12))
                self.opt_t+=1
                for k,g in grad.items():
                    g=g*scale
                    self.opt_m[k]=.9*self.opt_m[k]+.1*g
                    self.opt_v[k]=.999*self.opt_v[k]+.001*g*g
                    mh=self.opt_m[k]/(1-.9**self.opt_t)
                    vh=self.opt_v[k]/(1-.999**self.opt_t)
                    self.p[k]-=lr*mh/(np.sqrt(vh)+1e-8)

    def pack(self):
        buf=io.BytesIO()
        # float32 reduce a la mitad el espacio sin introducir pesos incompletos.
        np.savez_compressed(buf,**{k:np.asarray(v,dtype=np.float32) for k,v in self.p.items()})
        return buf.getvalue()

    @classmethod
    def unpack(cls,data,dim,hidden):
        with np.load(io.BytesIO(data),allow_pickle=False) as f:
            if 'symbolic_tree' in f:
                from symbolic import SymbolicPolicy
                return SymbolicPolicy.unpack(data,dim,hidden)
            if 'indicator_params' in f:
                from indicators import IndicatorPolicy
                return IndicatorPolicy.unpack(data,dim,hidden)
        obj=cls(dim,hidden)
        with np.load(io.BytesIO(data),allow_pickle=False) as f:
            for k in obj.p:
                if k not in f or f[k].shape!=obj.p[k].shape:
                    raise ValueError('Pesos incompatibles con arquitectura')
                obj.p[k]=np.asarray(f[k],dtype=np.float64).copy()
        return obj

    def mutate(self,rng,noise=0.015):
        for k in self.p:
            if k.startswith('w') or k.startswith('b'):
                self.p[k]+=rng.normal(0,noise,self.p[k].shape)


def rollout(policy,candles,cfg,seed=0,train=False,start_idx=None,trade_sink=None,market_cache=None,collect_transitions=True):
    """Observa cierre t, ejecuta a apertura t+1 y marca a cierre t+1.

    Impide ejecutar al precio de cierre de una vela que todavía no podía
    conocerse y mantiene las 1000 velas OOS fuera de actualización de pesos.
    """
    if market_cache is not None and (len(market_cache)!=len(candles) or
                                     market_cache.shape[1]!=cfg.window*5):
        raise ValueError('Cache OHLCV incompatible con la ventana/arquitectura')
    rng=np.random.default_rng(seed)
    account=Account(cfg.strategy_capital,cfg.entry_usdc,cfg.taker,cfg.max_dd,direction=cfg.direction)
    if trade_sink is not None:
        # Registro de cada posición cerrada: un cierre = un trade.
        # equity_after_close incluye PnL flotante de las otras posiciones abiertas.
        # realized_equity es capital inicial + PnL de todas las posiciones cerradas.
        def _capture_trade(trade):
            row=dict(trade)
            row['equity_after_close']=float(account.equity(account.last_bid,account.last_ask))
            row['realized_equity']=float(cfg.strategy_capital+account.realized)
            trade_sink.append(row)
        account.on_trade=_capture_trade
    records=[]
    balances=[]
    last_bid=last_ask=0.
    # Evaluación OOS empieza en la ULTIMA vela train (t=999), la primera
    # operación hipotética es en la APERTURA de la vela 1000 (primera OOS).
    start=(cfg.window-1 if train else cfg.train_bars-1) if start_idx is None else start_idx
    prev_equity=cfg.strategy_capital
    for i in range(start,len(candles)-1):
        observed=candles[i]
        nextbar=candles[i+1]
        # El estado de la cartera se valora con el precio disponible al cerrar t.
        obs_bid,obs_ask=quote_from_close(observed['close'],cfg.hist_spread_bps)
        x=np.concatenate(((market_cache[i] if market_cache is not None else market_observation(candles,i,cfg.window)),account.state(obs_bid,obs_ask)))
        mask=np.array(account.mask(),dtype=bool)
        idx,logp,v=policy.select(x,mask,rng,greedy=not train)
        fill_bid,fill_ask=quote_from_close(nextbar['open'],cfg.hist_spread_bps)
        account.action(idx,fill_bid,fill_ask,nextbar['ts'])
        # La recompensa recoge el movimiento de precio REALIZADO después de
        # la decisión, no solo el cargo de abrir/cerrar.
        last_bid,last_ask=quote_from_close(nextbar['close'],cfg.hist_spread_bps)
        account.mark(last_bid,last_ask,nextbar['ts']+BAR_LENGTH_MS-1)
        eq=account.equity(last_bid,last_ask)
        reward=float(np.clip(eq-prev_equity,-2.,2.))
        prev_equity=eq
        if collect_transitions:
            records.append((x,mask,idx,logp,v,reward))
        balances.append(eq)
        if account.stopped:
            break
    if balances:
        last_time=candles[start+len(balances)]['ts']+BAR_LENGTH_MS-1
        before=account.equity(last_bid,last_ask)
        after=account.liquidate(last_bid,last_ask,last_time,'FIN_EVALUACION')
        if collect_transitions:
            records[-1]=(records[-1][0],records[-1][1],records[-1][2],records[-1][3],records[-1][4],
                         records[-1][5]+float(np.clip(after-before,-2,2)))
        balances[-1]=after
    results=metrics(cfg.strategy_capital,balances,account.closed)
    increments=np.diff(np.asarray([cfg.strategy_capital]+balances,dtype=np.float64))
    return results,records,increments,balances


def train_policy(policy,train_bars,cfg,seed,progress=None,trade_sink=None,market_cache=None):
    from indicators import IndicatorPolicy,train_indicator
    from symbolic import SymbolicPolicy,train_symbolic
    if isinstance(policy,SymbolicPolicy):
        return train_symbolic(policy,train_bars,cfg,seed,progress,trade_sink,market_cache)
    if isinstance(policy,IndicatorPolicy):
        return train_indicator(policy,train_bars,cfg,seed,progress,trade_sink,market_cache)
    rng=np.random.default_rng(seed)
    last_metrics={}
    for ep in range(cfg.train_episodes):
        metr,rows,_,_=rollout(policy,train_bars,cfg,seed+ep,train=True,market_cache=market_cache)
        last_metrics=metr
        if rows:
            ob=np.stack([r[0] for r in rows])
            masks=np.stack([r[1] for r in rows])
            actions=np.asarray([r[2] for r in rows],np.int64)
            oldlog=np.asarray([r[3] for r in rows])
            vals=np.asarray([r[4] for r in rows])
            rewards=np.asarray([r[5] for r in rows])
            adv=np.zeros(len(rows))
            gae=0.
            next_value=0.
            for i in range(len(rows)-1,-1,-1):
                delta=rewards[i]+0.99*next_value-vals[i]
                gae=delta+0.99*0.95*gae
                adv[i]=gae
                next_value=vals[i]
            returns=adv+vals
            sd=np.std(adv)
            advantage=(adv-np.mean(adv))/(sd+1e-8)
            policy.update(ob,masks,actions,oldlog,advantage,returns,cfg.ppo_epochs,rng)
        if progress:progress(ep+1,cfg.train_episodes,metr)
    # Congelar la precisión que se archivará para que validación = replay del modelo guardado.
    for k in policy.p:
        policy.p[k]=np.asarray(policy.p[k],dtype=np.float32).astype(np.float64)
    result,_,_,_=rollout(policy,train_bars,cfg,seed,train=False,start_idx=cfg.window-1,trade_sink=trade_sink,market_cache=market_cache,collect_transitions=False)
    return result


def validation(policy,all_bars,cfg,trade_sink=None,market_cache=None):
    m,_,returns,_=rollout(policy,all_bars,cfg,train=False,trade_sink=trade_sink,market_cache=market_cache,collect_transitions=False)
    valid=bool(m['pnl']>0 and m['trades']>=cfg.min_valid_trades and
               m['drawdown']<cfg.max_dd)
    return m,valid,returns


def correlation(a,b):
    size=min(len(a),len(b))
    if size<12:return 0.
    a=np.asarray(a[-size:],float)
    b=np.asarray(b[-size:],float)
    if np.std(a)<1e-9 or np.std(b)<1e-9:return 0.
    return float(np.corrcoef(a,b)[0,1])
