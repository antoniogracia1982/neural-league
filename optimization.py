"""Optimización transparente para V5.6.3.

Las políticas son inmutables tras la publicación de cada modelo. Esta caché usa
(id, sha256, arquitectura, BD) y LRU limitado: nunca se reutilizan pesos distintos.
Se consulta SHA256 en SQLite al recuperar políticas por identificador para
reconocer modificaciones, archivado y eliminación sin leer el BLOB cada barra.
"""
import json
import os
import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from neural import Policy

class PolicyCache:
    def __init__(self,capacity=256):
        self.capacity=max(1,int(capacity));self.items=OrderedDict()
        self.hits=0;self.misses=0

    @staticmethod
    def _db_name(db):
        return str(db.cfg.database.resolve())

    def _get(self,key,loader):
        obj=self.items.get(key)
        if obj is not None:
            self.items.move_to_end(key);self.hits+=1
            return obj
        self.misses+=1
        obj=loader()
        self.items[key]=obj
        while len(self.items)>self.capacity:self.items.popitem(last=False)
        return obj

    def from_row(self,db,row,weights_loader=None):
        arch=json.loads(row['architecture'])
        win,hidden=int(arch['window']),int(arch['hidden'])
        key=(self._db_name(db),int(row['id']),str(row['sha256']),win,hidden)
        # Solo cargar/descomprimir pesos archivados en un MISS de la caché.
        return self._get(key,lambda:Policy.unpack(
            weights_loader() if weights_loader is not None else row['weights'],
            win*5+5,hidden))

    def from_id(self,db,mid):
        meta=db.db.execute('SELECT id,sha256,architecture FROM models WHERE id=?',(mid,)).fetchone()
        if meta is None:raise ValueError('Pesos de rama no disponibles')
        arch=json.loads(meta['architecture'])
        win,hidden=int(arch['window']),int(arch['hidden'])
        key=(self._db_name(db),int(mid),str(meta['sha256']),win,hidden)
        def load():
            weights=db.db.execute('SELECT weights FROM models WHERE id=?',(mid,)).fetchone()
            if not weights or not weights['weights']:
                raise ValueError('Pesos de rama no disponibles')
            return Policy.unpack(weights['weights'],win*5+5,hidden)
        return self._get(key,load),win

    def clear(self):self.items.clear()

POLICIES=PolicyCache(int(os.environ.get('BTC_POLICY_CACHE_MODELS','256')))

class Profiler:
    """Medición opt-in; no interviene en decisiones ni consume histórico de mercado."""
    def __init__(self):
        self.enabled=os.environ.get('BTC_PROFILE_ENABLED','0').lower() in ('1','yes','true')
        self.total=defaultdict(float);self.calls=defaultdict(int)
    @contextmanager
    def span(self,name):
        if not self.enabled:
            yield;return
        t=time.perf_counter()
        try:yield
        finally:
            self.total[name]+=time.perf_counter()-t
            self.calls[name]+=1
    def report(self,reset=True):
        info={k:dict(seconds=round(v,4),calls=self.calls[k]) for k,v in sorted(self.total.items())}
        if reset:self.total.clear();self.calls.clear()
        return info

PROFILE=Profiler()
