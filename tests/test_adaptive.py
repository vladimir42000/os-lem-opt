import time
import pytest
from os_lem_opt.adaptive import AdaptiveSession

BOUNDS=[dict(id='x',min=-2,max=2,value=1.8),dict(id='y',min=-2,max=2,value=-1.8,local_wide=True)]

def run(seed=17):
    job=AdaptiveSession(BOUNDS,global_budget=48,local_budget=32,seed=seed)
    reply=None;history=[]
    for _ in range(200):
        item=job.step(reply)
        if item.get('done'):break
        x,y=item['values']['x'],item['values']['y']
        assert -2<=x<=2 and -2<=y<=2
        score=(x-.2)**2+(y+.3)**2
        history.append((item['stage'],x,y,score))
        reply=dict(token=item['token'],score=score,feasible=True)
    job.thread.join(2)
    assert job.done and not job.error
    assert len(history)<=48+3*32
    assert any(s.startswith('local') for s,*_ in history)
    assert min(h[3] for h in history)<.01
    return history


def test_de_powell_deterministic_and_bounded():assert run()==run()


def test_cancel_and_expiry_release_workers():
    job=AdaptiveSession(BOUNDS,24,16);job.step();job.cancel();job.thread.join(2);assert job.done
    job=AdaptiveSession(BOUNDS,24,16,timeout=.05);job.thread.join(2);assert job.cancelled and job.done


def test_reply_token_and_nonfinite_scores_rejected():
    job=AdaptiveSession(BOUNDS,24,16)
    try:
        item=job.step()
        with pytest.raises(ValueError):job.step(dict(token=999,score=1,feasible=True))
        with pytest.raises(ValueError):job.step(dict(token=item['token'],score=float('nan'),feasible=True))
    finally:job.cancel();job.thread.join(2)


def test_infeasible_points_do_not_seed_local_search():
    job=AdaptiveSession(BOUNDS,24,16);reply=None
    while True:
        item=job.step(reply)
        if item.get('done'):break
        assert item['stage']=='global'
        reply=dict(token=item['token'],score=0,feasible=False)
    assert not job.archive
