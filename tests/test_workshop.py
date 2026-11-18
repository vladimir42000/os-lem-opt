import math
import pytest
from os_lem_opt.workshop import candidate_plan, evaluate

OBJECTIVE = dict(low_hz=20, high_hz=200, target_db=85, max_volume_l=100, max_excursion_mm=5)

def response():
    return dict(frequencies_hz=[10,20,50,100,200,1000],series={'spl_sum':[85]*6,'spl_front':[100]*6},properties={'cone_excursion_mm':[1]*6,'group_delay_ms':[2]*6})

def test_bounded_deterministic_plan():
    bounds=[dict(id='length',min=1,max=3,value=2),dict(id='offset',min=0,max=1,value=0)]
    a=candidate_plan(bounds,16)
    assert a==candidate_plan(bounds,16)
    assert len(a)==16
    assert all(1<=x['length']<=3 and 0<=x['offset']<=1 for x in a)
    assert len({int((x['length']-1)/2*16) for x in a})==16

@pytest.mark.parametrize('bounds,budget', [([],8),([dict(id='x',min=3,max=1,value=2)],8),([dict(id='x',min=1,max=3,value=0)],8),([dict(id='x',min=1,max=3,value=2)],999)])
def test_invalid_search_rejected(bounds,budget):
    with pytest.raises(ValueError):candidate_plan(bounds,budget)

def test_displayed_combined_response_and_fixed_level():
    d=response()
    assert evaluate(d,OBJECTIVE,40)['score']==0
    d['series']['spl_sum']=[80]*6
    assert evaluate(d,OBJECTIVE,40)['score']==5
    d['series']['spl_sum']=[]
    assert evaluate(d,OBJECTIVE,40)['score']==pytest.approx(15)

def test_constraints_include_excursion_outside_target_band():
    d=response();d['properties']['cone_excursion_mm'][0]=6
    e=evaluate(d,OBJECTIVE,101)
    assert not e['feasible'] and e['violations']==['volume','excursion']

@pytest.mark.parametrize('value', [[],[1]*5,[math.nan]*6])
def test_missing_excursion_is_not_zero(value):
    d=response();d['properties']['cone_excursion_mm']=value
    with pytest.raises(ValueError):evaluate(d,OBJECTIVE,30)

def test_delay_at_deep_null_excluded():
    d=response();d['series']['spl_sum'][2]=0;d['properties']['group_delay_ms'][2]=1000
    assert evaluate(d,OBJECTIVE,30)['peak_group_delay_ms']==2
