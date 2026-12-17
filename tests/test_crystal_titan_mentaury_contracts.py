import pytest
from core.crystal_titan_mentaury_contracts import *

def test_span_verify_and_tamper():
    p=make_span_provenance("doc1","alpha beta gamma",6,10)
    assert p.quote=="beta" and p.verify("alpha beta gamma")
    assert not p.verify("alpha BETA gamma") and not p.verify(None)
@pytest.mark.parametrize("a,b",[(-1,2),(2,2),(2,99),(True,2)])
def test_span_bounds(a,b):
    with pytest.raises(ValueError): make_span_provenance("d","abc",a,b)
def test_planner_budget_voi():
    steps=[PlanStep("cheap",1,10,0.9),PlanStep("pricey",10,10,0.9),PlanStep("certain",1,10,0.0)]
    sel,spent,skip=plan_with_budget(steps,budget=2,min_voi=0.1)
    assert [s.name for s in sel]==["cheap"] and spent==1 and len(skip)==2
def test_planner_rejects_bad():
    with pytest.raises(ValueError): plan_with_budget([PlanStep("x",-1,1,0.5)],1)
    with pytest.raises(ValueError): plan_with_budget([],float("nan"))
def test_epr_doubt():
    d=epr_active_doubt("c",0,0,"f","check"); assert d.belief==0.5 and d.doubt==1.0 and d.needs_check
    d=epr_active_doubt("c",9,1,"f","check"); assert d.belief==0.9 and not d.needs_check
    d=epr_active_doubt("c",5,5,"f","check"); assert d.needs_check
def test_epr_requires_falsifier():
    with pytest.raises(ValueError): epr_active_doubt("c",1,0,"","check")
