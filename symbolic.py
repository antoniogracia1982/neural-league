"""Políticas de INDICADORES SIMBÓLICOS INVENTADOS mediante programación genética.

Se evoluciona el árbol de una expresión matemática libre dentro de una gramática
segura (no se ejecuta código generado, ni eval, ni exec). Las únicas entradas
son OHLCV NORMALIZADOS de la ventana de velas cerradas hasta t, sin futuro.
La selección de fórmulas, mutaciones y cruzamientos usa EXCLUSIVAMENTE TRAIN.

Al aplicar cada política se usan las mismas máscaras, comisiones y ejecución
que PPO e indicadores paramétricos. Una fórmula histórica NO garantiza alpha.
"""
import io
import json
import math
import numpy as np

FEATURE_NAMES=(
    'open_actual','high_actual','low_actual','close_actual','vol_actual',
    'retorno_1','retorno_3','retorno_8',
    'precio_vs_media_4','precio_vs_media_larga','media_4_vs_media_larga',
    'rango_actual','rango_medio','cuerpo_actual','volumen_vs_media_4',
    'volatilidad_retornos','posicion_canal','tendencia_aceleracion',
    'volumen_reciente','maximo_vs_cierre','minimo_vs_cierre',
)
UNARY=('tanh','abs','neg','signlog','square','sqrtabs')
BINARY=('add','sub','mul','safe_div','min','max')
MAX_NODES=31
MAX_DEPTH=6
MAX_ENCODED=4096


def market_features(obs,dim):
    x=np.asarray(obs,dtype=np.float64)
    if x.ndim==1:x=x[None,:]
    if x.ndim!=2 or x.shape[1]!=dim or dim<15 or (dim-5)%5:
        raise ValueError('Observación incompatible con indicador simbólico')
    w=(dim-5)//5
    z=np.clip(x[:,:w*5].reshape(-1,w,5),-10,10)
    op,hi,lo,cl,vol=[z[:,:,j] for j in range(5)]
    def back(a,k):return a[:,-min(w,k+1)]
    recent=cl[:,-1]
    r1=recent-back(cl,1)
    r3=recent-back(cl,3)
    r8=recent-back(cl,8)
    m4=np.mean(cl[:,-min(w,4):],axis=1)
    m_all=np.mean(cl,axis=1)
    breadth=(hi-lo)
    rmean=np.mean(breadth,axis=1)
    vmax=np.max(hi,axis=1)
    vmin=np.min(lo,axis=1)
    volatility=np.std(np.diff(cl,axis=1),axis=1) if w>1 else np.zeros(len(x))
    avgvol=np.mean(vol[:,-min(w,4):],axis=1)
    newestvol=vol[:,-1]
    feats=(op[:,-1],hi[:,-1],lo[:,-1],recent,newestvol,
        r1,r3,r8,recent-m4,recent-m_all,m4-m_all,
        breadth[:,-1],rmean,cl[:,-1]-op[:,-1],newestvol-avgvol,
        volatility,(recent-vmin)/np.maximum(vmax-vmin,.05)-.5,
        r1-(back(cl,1)-back(cl,2)),avgvol,vmax-recent,recent-vmin)
    result=np.stack(feats,axis=1)
    return np.nan_to_num(np.clip(result,-20,20),nan=0,posinf=20,neginf=-20)


def node_size(tree):
    return 1+sum(node_size(child) for child in tree[1:] if isinstance(child,list))


def validate(tree,depth=0):
    if not isinstance(tree,list) or not tree or depth>MAX_DEPTH:
        raise ValueError('Árbol simbólico inválido')
    op=tree[0]
    if op=='feature':
        if len(tree)!=2 or type(tree[1]) is not int or not 0<=tree[1]<len(FEATURE_NAMES):
            raise ValueError('Variable simbólica desconocida')
    elif op=='const':
        if len(tree)!=2 or type(tree[1]) not in (float,int) or not math.isfinite(tree[1]) or abs(tree[1])>5:
            raise ValueError('Constante simbólica fuera de rango')
    elif op in UNARY:
        if len(tree)!=2:raise ValueError('Operador unario inválido')
        validate(tree[1],depth+1)
    elif op in BINARY:
        if len(tree)!=3:raise ValueError('Operador binario inválido')
        validate(tree[1],depth+1);validate(tree[2],depth+1)
    else:raise ValueError('Operador simbólico no permitido')
    if node_size(tree)>MAX_NODES:raise ValueError('Árbol simbólico demasiado complejo')
    return tree


def has_feature(tree):
    return tree[0]=='feature' or any(has_feature(t) for t in tree[1:] if isinstance(t,list))

def has_composition(tree):
    """Al menos dos variables y un operador binario para un indicador inventado."""
    features=set()
    def collect(node):
        if node[0]=='feature':features.add(node[1])
        for child in node[1:]:
            if isinstance(child,list):collect(child)
    collect(tree)
    return len(features)>=2 and any(isinstance(node,list) and node[0] in BINARY for node in _walk(tree))

def _walk(tree):
    yield tree
    for child in tree[1:]:
        if isinstance(child,list):yield from _walk(child)


def random_tree(rng,depth=0,max_depth=4):
    if depth>=max_depth or (depth>0 and rng.random()<.27):
        return ['feature',int(rng.integers(len(FEATURE_NAMES)))] if rng.random()<.84 else ['const',float(rng.uniform(-1.8,1.8))]
    if rng.random()<.36:
        return [str(rng.choice(UNARY)),random_tree(rng,depth+1,max_depth)]
    return [str(rng.choice(BINARY)),random_tree(rng,depth+1,max_depth),random_tree(rng,depth+1,max_depth)]


def safe_tree(rng):
    for _ in range(30):
        tree=random_tree(rng,max_depth=int(rng.integers(2,5)))
        if node_size(tree)<=MAX_NODES and has_composition(tree):return tree
    return ['sub',['feature',5],['feature',6]]


def _locations(tree,path=()):
    points=[path]
    for i,node in enumerate(tree[1:],1):
        if isinstance(node,list):points.extend(_locations(node,path+(i,)))
    return points


def _at(tree,path):
    for i in path:tree=tree[i]
    return tree


def _replace(tree,path,new):
    tree=json.loads(json.dumps(tree))
    if not path:return new
    parent=_at(tree,path[:-1]);parent[path[-1]]=new
    return tree


def mutate_tree(tree,rng):
    original=json.loads(json.dumps(tree))
    for _ in range(20):
        locs=_locations(original)
        path=locs[int(rng.integers(len(locs)))]
        old=_at(original,path)
        choice=int(rng.integers(4))
        if choice==0:
            replacement=random_tree(rng,max_depth=2)
        elif choice==1 and old[0]=='const':
            replacement=['const',float(np.clip(float(old[1])+rng.normal(0,.3),-4.5,4.5))]
        elif choice==2 and old[0] in BINARY:
            replacement=[str(rng.choice(BINARY)),old[1],old[2]]
        elif choice==2 and old[0] in UNARY:
            replacement=[str(rng.choice(UNARY)),old[1]]
        elif choice==3 and old[0] in BINARY:
            replacement=old[int(rng.choice((1,2)))]
        elif old[0]=='feature':
            replacement=['feature',int(rng.integers(len(FEATURE_NAMES)))]
        else:replacement=random_tree(rng,max_depth=2)
        candidate=_replace(original,path,replacement)
        try:
            validate(candidate)
            if has_composition(candidate):return candidate
        except ValueError:pass
    return original


def crossover(first,second,rng):
    """Intercambia subárboles entre dos individuos; complejidad acotada."""
    p1=_locations(first);p2=_locations(second)
    for _ in range(25):
        a=p1[int(rng.integers(len(p1)))]
        b=p2[int(rng.integers(len(p2)))]
        candidate=_replace(first,a,json.loads(json.dumps(_at(second,b))))
        try:
            validate(candidate)
            if has_composition(candidate):return candidate
        except ValueError:pass
    return json.loads(json.dumps(first))


def evaluate_tree(tree,features):
    """Intérprete de operadores en lista blanca. No evalúa Python generado."""
    op=tree[0]
    if op=='feature':return features[:,tree[1]]
    if op=='const':return np.full(len(features),tree[1],dtype=np.float64)
    a=evaluate_tree(tree[1],features)
    if op=='tanh':out=np.tanh(a)
    elif op=='abs':out=np.abs(a)
    elif op=='neg':out=-a
    elif op=='signlog':out=np.sign(a)*np.log1p(np.abs(a))
    elif op=='square':out=np.clip(a*a,0,20)
    elif op=='sqrtabs':out=np.sqrt(np.abs(a))
    else:
        b=evaluate_tree(tree[2],features)
        if op=='add':out=a+b
        elif op=='sub':out=a-b
        elif op=='mul':out=a*b
        elif op=='safe_div':
            den=np.where(np.abs(b)<.15,np.where(b<0,-.15,.15),b)
            out=a/den
        elif op=='min':out=np.minimum(a,b)
        elif op=='max':out=np.maximum(a,b)
        else:raise ValueError('Operador desconocido')
    return np.nan_to_num(np.clip(out,-20,20),nan=0,posinf=20,neginf=-20)


def formula_text(tree):
    op=tree[0]
    if op=='feature':return FEATURE_NAMES[tree[1]]
    if op=='const':return f'{tree[1]:.4g}'
    if op in UNARY:return f'{op}({formula_text(tree[1])})'
    if op in ('add','sub','mul','safe_div'):
        operator={'add':'+','sub':'-','mul':'*','safe_div':'÷ protegido'}[op]
        return f'({formula_text(tree[1])} {operator} {formula_text(tree[2])})'
    return f'{op}({formula_text(tree[1])}, {formula_text(tree[2])})'


class SymbolicPolicy:
    family='symbolic'
    def __init__(self,dim,hidden,rng=None,tree=None,controls=None):
        if dim<15 or (dim-5)%5:raise ValueError('Dimensión del indicador simbólico inválida')
        self.dim=dim;self.hidden=hidden
        rng=rng if rng is not None else np.random.default_rng()
        self.tree=validate(json.loads(json.dumps(tree))) if tree is not None else safe_tree(rng)
        if not has_composition(self.tree):raise ValueError('La fórmula inventada debe combinar al menos dos variables de mercado')
        self.controls=np.asarray(controls if controls is not None else rng.normal(0,.4,3),dtype=np.float64).copy()
        if self.controls.shape!=(3,) or not np.all(np.isfinite(self.controls)):
            raise ValueError('Controles simbólicos inválidos')
        self.controls=np.clip(self.controls,-5,5)
        # Interfaz de entrenamiento y exportación; los árboles no usan gradientes PPO.
        self.p={'symbolic_controls':self.controls}
    def pack(self):
        raw=json.dumps(self.tree,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode('utf8')
        if len(raw)>MAX_ENCODED:raise ValueError('Fórmula demasiado larga')
        out=io.BytesIO()
        np.savez_compressed(out,symbolic_tree=np.frombuffer(raw,dtype=np.uint8),
                            symbolic_controls=np.asarray(self.controls,np.float32))
        return out.getvalue()
    @classmethod
    def unpack(cls,data,dim,hidden):
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            if set(z.files)!={'symbolic_tree','symbolic_controls'}:raise ValueError('Formato simbólico incompatible')
            payload=z['symbolic_tree'];controls=z['symbolic_controls']
            if payload.dtype!=np.uint8 or payload.ndim!=1 or len(payload)>MAX_ENCODED or controls.shape!=(3,):
                raise ValueError('Datos simbólicos inválidos')
            tree=json.loads(payload.tobytes().decode('utf8'))
        return cls(dim,hidden,tree=tree,controls=controls)
    def mutate(self,rng,noise=.05):
        self.tree=mutate_tree(self.tree,rng)
        self.controls=np.clip(self.controls+rng.normal(0,max(.02,noise*2),3),-5,5)
        self.p['symbolic_controls']=self.controls
    def forward(self,obs,mask=None,cache=False):
        f=market_features(obs,self.dim)
        score=np.tanh(evaluate_tree(self.tree,f))
        threshold=.06+.5/(1+np.exp(-np.clip(self.controls[0],-8,8)))
        strength=np.maximum(0,np.abs(score)-threshold)
        logits=np.zeros((len(f),6),dtype=np.float64)
        logits[:,0]=.8-2*strength
        logits[:,1]=3.5*score+strength+self.controls[2]
        logits[:,2]=-3.5*score+strength+self.controls[2]
        logits[:,3]=self.controls[1]-.7*score
        logits[:,4]=self.controls[1]+.7*score
        logits[:,5]=-.5+.4*np.abs(score)
        if mask is not None:
            valid=np.asarray(mask,dtype=bool)
            if valid.ndim==1:valid=valid[None,:]
            if (valid.ndim!=2 or valid.shape[1]!=6 or valid.shape[0] not in (1,len(f))
                    or np.any(~np.any(valid,axis=1))):
                raise ValueError('Máscara simbólica de acciones inválida')
            logits=np.where(valid,logits,-1e9)
        e=np.exp(logits-np.max(logits,axis=1,keepdims=True))
        p=e/np.sum(e,axis=1,keepdims=True)
        val=np.zeros(len(f))
        return (p,val,(f,)) if cache else (p,val)
    def select(self,obs,mask,rng=None,greedy=False):
        p,v=self.forward(obs,mask)
        choice=int(np.argmax(p[0])) if greedy else int((rng if rng is not None else np.random.default_rng()).choice(len(p[0]),p=p[0]))
        return choice,float(np.log(max(p[0,choice],1e-12))),float(v[0])
    def update(self,*args,**kwargs):
        raise RuntimeError('Las fórmulas simbólicas se entrenan mediante evolución, no PPO')


def train_symbolic(policy,bars,cfg,seed,progress=None,trade_sink=None,market_cache=None):
    """Elige árboles con torneo, mutación y crossover SOLO en TRAIN.

    La penalización de complejidad reduce búsqueda de fórmulas espurias; no
    sustituye el posterior OOS, el walk-forward ni el holdout independiente.
    """
    from neural import rollout
    rng=np.random.default_rng(seed)
    def quality(candidate):
        met,_,_,_=rollout(candidate,bars,cfg,seed,train=False,start_idx=cfg.window-1,
                            market_cache=market_cache,collect_transitions=False)
        # Penalización explícita por el árbol y riesgo: aplicada solo en TRAIN.
        score=float(met['pnl'])-cfg.strategy_capital*.7*met['drawdown']
        score-=max(0,2-met['trades'])*.5
        score-=0.02*node_size(candidate.tree)
        return score
    population=[policy]
    for _ in range(5):
        child=SymbolicPolicy(policy.dim,policy.hidden,tree=policy.tree,controls=policy.controls)
        child.mutate(rng,noise=.15)
        population.append(child)
    scored=[(quality(q),q) for q in population]
    rounds=max(1,int(cfg.train_episodes))
    for gen in range(rounds):
        scored.sort(key=lambda t:t[0],reverse=True)
        elites=[q for _,q in scored[:3]]
        children=[]
        for _ in range(6):
            p1=elites[int(rng.integers(len(elites)))]
            p2=elites[int(rng.integers(len(elites)))]
            tree=crossover(p1.tree,p2.tree,rng) if rng.random()<.55 else json.loads(json.dumps(p1.tree))
            child=SymbolicPolicy(policy.dim,policy.hidden,tree=tree,controls=p1.controls)
            if rng.random()<.85:child.mutate(rng,noise=.15/(1+.25*gen))
            children.append((quality(child),child))
        scored=scored[:3]+children
        if progress:progress(gen+1,rounds,{'pnl':max(q[0] for q in scored)})
    scored.sort(key=lambda t:t[0],reverse=True)
    winner=scored[0][1]
    policy.tree=winner.tree
    policy.controls=np.asarray(winner.controls,np.float32).astype(float)
    policy.p['symbolic_controls']=policy.controls
    # El modelo final congelado es el mismo que se persistirá en SQLite.
    result,_,_,_=rollout(policy,bars,cfg,seed,train=False,start_idx=cfg.window-1,
                        trade_sink=trade_sink,market_cache=market_cache,collect_transitions=False)
    return result
