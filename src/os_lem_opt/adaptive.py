"""Bounded DE -> multistart Powell ask/tell session; no model/acoustic ownership.

A worker runs SciPy while the caller compiles and evaluates each proposed vector.
Only one outstanding candidate per session. Cancellation/expiry wakes the worker.
"""
from copy import deepcopy
from threading import Condition, Thread
import time
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize


class SearchStopped(Exception): pass
class BudgetExhausted(Exception): pass


class AdaptiveSession:
    def __init__(self, bounds, global_budget=128, local_budget=64, seed=17, timeout=60.):
        if not 1 <= len(bounds) <= 8 or len({b['id'] for b in bounds}) != len(bounds):
            raise ValueError('One to eight distinct numeric variables required.')
        if not 24 <= global_budget <= 2048 or not 16 <= local_budget <= 512:
            raise ValueError('Global budget: 24–2048; local budget per start: 16–512.')
        for b in bounds:
            if not all(isinstance(b[k],(int,float)) and math.isfinite(b[k]) for k in ('min','max','value')) or not b['min']<b['max']:
                raise ValueError('Finite increasing bounds required.')
        self.bounds=deepcopy(bounds);self.global_budget=global_budget;self.local_budget=local_budget
        self.seed=int(seed);self.timeout=timeout;self.cv=Condition();self.pending=None;self.answer=None
        self.finished_at=None;self.cancelled=False;self.done=False;self.error='';self.count=0;self.stage='global';self.archive=[];self.cache={}
        self.thread=Thread(target=self._work,daemon=True);self.thread.start()

    def cancel(self):
        with self.cv:
            self.cancelled=True;self.cv.notify_all()

    def step(self, reply=None):
        with self.cv:
            if reply is not None:
                if self.pending is None or reply.get('token')!=self.pending['token'] or self.answer is not None:
                    raise ValueError('Reply does not match the outstanding candidate.')
                score=reply.get('score');feasible=reply.get('feasible')
                if not isinstance(score,(int,float)) or not math.isfinite(score) or score<0 or not isinstance(feasible,bool):
                    raise ValueError('Reply must contain finite nonnegative score and boolean feasibility.')
                self.answer=(min(float(score),1e10) if feasible else 1e12,feasible)
                self.pending=None;self.cv.notify_all()
            self.cv.wait_for(lambda:self.pending is not None or self.done or self.cancelled,timeout=10)
            if self.pending is not None:return deepcopy(self.pending)
            return dict(done=self.done or self.cancelled,cancelled=self.cancelled,error=self.error,stage=self.stage,count=self.count)

    def _evaluate(self, x):
        if self.cancelled:raise SearchStopped()
        key=tuple(np.round(x,12))
        if key in self.cache:return self.cache[key][0]
        if self.stage_count>=self.stage_budget:raise BudgetExhausted()
        with self.cv:
            if self.cancelled:raise SearchStopped()
            self.count+=1;self.stage_count+=1
            values={b['id']:float(b['min']+v*(b['max']-b['min'])) for b,v in zip(self.bounds,x)}
            self.pending=dict(token=self.count,values=values,stage=self.stage,count=self.count,done=False)
            self.answer=None;self.cv.notify_all()
            arrived=self.cv.wait_for(lambda:self.answer is not None or self.cancelled,timeout=self.timeout)
            if not arrived:self.cancelled=True
            if self.cancelled:raise SearchStopped()
            score,feasible=self.answer;self.answer=None
        self.cache[key]=(score,feasible)
        if feasible:
            self.archive.append((score,np.array(x,copy=True)))
            self.archive.sort(key=lambda pair:pair[0]);self.archive=self.archive[:100]
        return score

    def _work(self):
        try:
            n=len(self.bounds);size=max(8,4*n)
            rng=np.random.default_rng(self.seed)
            population=rng.uniform(size=(size,n))
            population[0]=[np.clip((b['value']-b['min'])/(b['max']-b['min']),0,1) for b in self.bounds]
            self.stage_count=0;self.stage_budget=self.global_budget
            try:
                differential_evolution(self._evaluate,[(0,1)]*n,init=population,seed=self.seed,
                    maxiter=max(1,self.global_budget//size),polish=False,tol=0,atol=0,workers=1)
            except BudgetExhausted:pass
            starts=[]
            for _,x in self.archive:
                if all(np.linalg.norm(x-y)>=.15 for y in starts): starts.append(x)
                if len(starts)==3:break
            for i,x in enumerate(starts):
                if self.cancelled:raise SearchStopped()
                self.stage=f'local {i+1}/{len(starts)}';self.stage_count=0;self.stage_budget=self.local_budget
                # All variables may move; geometry stays in a small neighbourhood.
                radii=np.array([.25 if b.get('local_wide',False) else .1 for b in self.bounds])
                local=list(zip(np.maximum(0,x-radii),np.minimum(1,x+radii)))
                try:minimize(self._evaluate,x,method='Powell',bounds=local,options={'maxfev':self.local_budget,'xtol':1e-3,'ftol':1e-4})
                except BudgetExhausted:pass
        except SearchStopped:pass
        except Exception as error:self.error=str(error)
        finally:
            with self.cv:self.done=True;self.finished_at=time.monotonic();self.pending=None;self.cv.notify_all()
