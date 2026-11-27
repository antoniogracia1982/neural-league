"""Políticas evolutivas de indicadores técnicos inventados en TRAIN.

Cada política es una fórmula paramétrica de momentum, media/reversión,
volatilidad y volumen con parámetros continuos evolucionados sin ver OOS.
No se presentan como indicadores descubiertos por una red generativa;
son expresiones no lineales evolucionables, interpretables y auditables.
"""
import io
import numpy as np

class IndicatorPolicy:
    family='indicator'
    def __init__(self,dim,hidden,rng=None,params=None):
        self.dim=dim;self.hidden=hidden
        rng=rng if rng is not None else np.random.default_rng()
        self.p={'indicator_params':np.asarray(params if params is not None else rng.normal(0,.8,12),dtype=float).copy()}
    def pack(self):
        buff=io.BytesIO()
        np.savez_compressed(buff,indicator_params=np.asarray(self.p['indicator_params'],np.float32))
        return buff.getvalue()
    @classmethod
    def unpack(cls,data,dim,hidden):
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            p=np.asarray(z['indicator_params'],dtype=float)
        if p.shape!=(12,) or not np.all(np.isfinite(p)):
            raise ValueError('Fórmula de indicador inválida')
        return cls(dim,hidden,params=p)
    def mutate(self,rng,noise=.05):
        self.p['indicator_params']=np.clip(self.p['indicator_params']+rng.normal(0,noise*5,12),-5,5)
    def forward(self,obs,mask=None,cache=False):
        x=np.asarray(obs,dtype=float)
        if x.ndim==1:x=x[None,:]
        w=(self.dim-5)//5
        z=x[:,:w*5].reshape(-1,w,5)
        close=z[:,:,3];vol=z[:,:,4];high=z[:,:,1];low=z[:,:,2]
        p=self.p['indicator_params']
        # Toda variable proviene de la ventana ya observada; no lee OHLCV futuros.
        mom=close[:,-1]-close[:,max(0,w//2)]
        short=np.mean(close[:,-min(w,4):],axis=1)
        long=np.mean(close,axis=1)
        cross=short-long
        rv=np.std(np.diff(close,axis=1),axis=1) if w>1 else np.zeros(len(x))
        vol_surprise=np.mean(vol[:,-min(w,4):],axis=1)
        range_width=np.mean(high-low,axis=1)
        trend=np.tanh(.8*mom)+np.tanh(.5*cross)
        score=(p[0]*np.tanh(mom)+p[1]*np.tanh(cross)+p[2]*np.tanh(rv)
               +p[3]*np.tanh(vol_surprise)+p[4]*np.tanh(range_width)
               +p[5]*np.tanh(trend)+p[6]*np.tanh(mom*vol_surprise)+p[7]*np.tanh(cross*rv)+p[8])
        score=np.tanh(score)
        threshold=.08+.5/(1+np.exp(-np.clip(p[9],-8,8)))
        strength=np.maximum(0,np.abs(score)-threshold)
        # Acción 0 HOLD; 1 BUY, 2 SELL, 3 CLOSE LONG, 4 CLOSE SHORT (ACTIONS).
        # Las máscaras de cuenta impiden cualquier acción inválida.
        logits=np.zeros((len(x),6),dtype=float)
        logits[:,0]=1.-2*strength
        logits[:,1]=3.*score+strength
        logits[:,2]=-3.*score+strength
        logits[:,3]=p[10]-.5*score
        logits[:,4]=p[11]+.5*score
        logits[:,5]=-.2+.3*abs(score)
        if mask is not None:
            mask=np.asarray(mask,dtype=bool)
            if mask.ndim==1:mask=mask[None,:]
            logits=np.where(mask,logits,-1e9)
        probs=np.exp(logits-np.max(logits,axis=1,keepdims=True))
        probs/=probs.sum(axis=1,keepdims=True)
        val=np.zeros(len(x))
        return (probs,val,(x,)) if cache else (probs,val)
    def select(self,obs,mask,rng=None,greedy=False):
        p,v=self.forward(obs,mask)
        choice=int(np.argmax(p[0])) if greedy else int((rng or np.random.default_rng()).choice(len(p[0]),p=p[0]))
        return choice,float(np.log(max(p[0,choice],1e-12))),float(v[0])
    def update(self,*args,**kwargs):
        # Los indicadores se optimizan por evolución en TRAIN, NO por PPO.
        pass


def train_indicator(policy,bars,cfg,seed,progress=None,trade_sink=None,market_cache=None):
    from neural import rollout
    rng=np.random.default_rng(seed)
    def score(candidate):
        met,_,_,_=rollout(candidate,bars,cfg,seed,train=False,start_idx=cfg.window-1,
                           market_cache=market_cache,collect_transitions=False)
        return met['pnl']-cfg.strategy_capital*.7*met['drawdown']-max(0,2-met['trades'])*.5
    best=score(policy)
    for ep in range(cfg.train_episodes):
        for _ in range(6):
            candidate=IndicatorPolicy(policy.dim,policy.hidden,params=policy.p['indicator_params'])
            candidate.mutate(rng,noise=.12/(1+ep))
            value=score(candidate)
            if value>best:
                policy.p['indicator_params']=candidate.p['indicator_params'];best=value
        if progress:progress(ep+1,cfg.train_episodes,{'pnl':best})
    policy.p['indicator_params']=np.asarray(policy.p['indicator_params'],np.float32).astype(float)
    result,_,_,_=rollout(policy,bars,cfg,seed,train=False,start_idx=cfg.window-1,
                         trade_sink=trade_sink,market_cache=market_cache,collect_transitions=False)
    return result
