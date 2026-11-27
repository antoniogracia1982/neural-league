"""Evaluador no lineal MLP: entrenamiento temporal, sin etiquetas futuras.

Modelo pequeño de dos capas, ensemble de dos semillas y regularización L2.
Trabaja únicamente con resultados ya resueltos por el reloj virtual. El modelo
no extrapola causalidad ni sustituye la validación final congelada.
"""
import numpy as np


def _forward(net, X):
    h=np.tanh(X @ net['w1']+net['b1'])
    h2=np.tanh(h @ net['w2']+net['b2'])
    return h2 @ net['w3']+net['b3'], h, h2


def train(rows, seed=564, epochs=14, width=28):
    """Devuelve ensamble y calidad en un tramo cronológico *interno*.

    No utiliza el tramo de evaluación para ajustar pesos. Cada entrada de rows
    tiene (due_ts, features, target); están ordenadas por vencimiento DESC.
    """
    ordered=sorted(rows,key=lambda r:r[0])
    x=np.asarray([r[1] for r in ordered],np.float64)
    y=np.asarray([r[2] for r in ordered],np.float64)
    dates=np.asarray([r[0] for r in ordered])
    unique=np.unique(dates)
    if len(x)<200 or len(unique)<20:
        return None
    # Evitar ejemplos de la misma fecha a ambos lados del split.
    cutoff=unique[max(1,int(.85*len(unique))-1)]
    train_idx=dates<=cutoff
    if sum(train_idx)<100 or sum(~train_idx)<30:
        return None
    xx=x[train_idx]; yy=y[train_idx]
    xm=xx.mean(axis=0); xs=np.maximum(xx.std(axis=0),.05)
    ym=yy.mean(axis=0); ys=np.maximum(yy.std(axis=0),[.3,.03,.08,.12])
    xn=np.clip((x-xm)/xs,-5,5)
    yn=np.clip((y-ym)/ys,-8,8)
    # Los modelos resueltos en el mismo horizonte no son muestras independientes.
    _,counts=np.unique(dates[train_idx],return_counts=True)
    groups=dict(zip(*np.unique(dates[train_idx],return_counts=True)))
    w=np.array([1./np.sqrt(groups[t]) for t in dates[train_idx]])
    w/=w.mean()
    train_x=xn[train_idx]; train_y=yn[train_idx]
    ensemble=[]
    for s in (seed,seed+11):
        rng=np.random.default_rng(s)
        net={'w1':rng.normal(0,0.10,(x.shape[1],width)),
             'b1':np.zeros(width),
             'w2':rng.normal(0,.08,(width,16)),
             'b2':np.zeros(16),
             'w3':rng.normal(0,.08,(16,y.shape[1])),
             'b3':np.zeros(y.shape[1])}
        # Adam con pasos por mini-lote, gradientes acotados y decaimiento L2.
        moment={k:np.zeros_like(v) for k,v in net.items()}
        var={k:np.zeros_like(v) for k,v in net.items()}
        step=0;best_loss=float('inf');best_net=None;no_progress=0
        for ep in range(epochs):
            for idx in np.array_split(rng.permutation(len(train_x)),max(1,(len(train_x)+511)//512)):
                z=train_x[idx]; target=train_y[idx]
                pred,h,h2=_forward(net,z)
                d=(pred-target)*(w[idx,None]/max(1,sum(w[idx])))
                grad={'w3':h2.T@d+.003*net['w3'],'b3':np.sum(d,axis=0)}
                dz2=(d@net['w3'].T)*(1.-h2*h2)
                grad['w2']=h.T@dz2+.003*net['w2'];grad['b2']=np.sum(dz2,axis=0)
                dz=(dz2@net['w2'].T)*(1.-h*h)
                grad['w1']=z.T@dz+.003*net['w1'];grad['b1']=np.sum(dz,axis=0)
                norm=np.sqrt(sum(float(np.sum(g*g)) for g in grad.values()))
                scale=min(1.,2./max(norm,1e-12))
                step+=1
                for k,g in grad.items():
                    g=g*scale
                    moment[k]=.9*moment[k]+.1*g
                    var[k]=.999*var[k]+.001*g*g
                    net[k]-=.004*(moment[k]/(1-.9**step))/(np.sqrt(var[k]/(1-.999**step))+1e-8)
            if ep%2==1:
                vp=_forward(net,xn[~train_idx])[0]
                score=float(np.mean(np.square(vp-yn[~train_idx])))
                if score+1e-5<best_loss:
                    best_loss=score;best_net={k:v.copy() for k,v in net.items()};no_progress=0
                else:no_progress+=1
                if no_progress>=3:break
        ensemble.append(best_net if best_net is not None else net)
    pred=np.mean([_forward(n,xn[~train_idx])[0] for n in ensemble],axis=0)*ys+ym
    val_y=y[~train_idx]
    val_mae=float(np.mean(np.abs(pred[:,0]-val_y[:,0])))
    val_brier=float(np.mean((np.clip(pred[:,3],0,1)-val_y[:,3])**2))
    train_pred=np.mean([_forward(n,xn[train_idx])[0] for n in ensemble],axis=0)*ys+ym
    resid=yy-train_pred
    uncertainty=np.maximum(np.std(resid,axis=0),[.10,.02,.04,.10])
    return dict(trained=True,n=len(x),epochs=len(unique),version='MLP_ENSEMBLE_V564',
                mean=xm,sd=xs,ymean=ym,ysd=ys,ensemble=ensemble,rms=uncertainty,
                validation_mae=val_mae,validation_brier=val_brier,
                validation_n=int(sum(~train_idx)),validation_periods=int(len(np.unique(dates[~train_idx]))))


def forecast(model,features):
    z=np.clip((np.asarray(features,dtype=float)-model['mean'])/model['sd'],-5,5)[None,:]
    pred=np.asarray([_forward(net,z)[0][0] for net in model['ensemble']])*model['ysd']+model['ymean']
    mean=pred.mean(axis=0)
    uncertainty=float(np.sqrt(model['rms'][0]**2+np.var(pred[:,0])))
    return dict(net=float(mean[0]),drawdown=float(np.clip(mean[1],0,1)),
                stability=float(np.clip(mean[2],0,1)),
                success_probability=float(np.clip(mean[3],0,1)),uncertainty=uncertainty,
                trained=True,samples=model['n'],epochs=model['epochs'])
