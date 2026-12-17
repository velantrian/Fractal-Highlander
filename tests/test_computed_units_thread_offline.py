"""Offline T1-T5 «Нить»: units m/mark/knot, dimensionless multiplier, fake model. No external calls."""
from core.agent_v6 import AgentV6, CorpusRecord, HostToolbox
from core.contracts_v6 import OperandRef, RunCalcInput
from core.verifier import Source, extract_critical

SCOPE="velan:highlander_dev"
CHAPTERS=[
 ("T1-MAIN","Глава 1 книги «Нить»: главная тема проекта — нить связи между моментами, не копия человека. Длина нити в начале равна 120 метрам. От нити отрезали 15 метров. К нити добавили 30 метров."),
 ("T1-DIST","Параллельно: красный шар отскочил от стены 7 раз."),
 ("T2-MAIN","Глава 2: на нити было 12 узлов. Завязали ещё 8 узлов. Развязали 3 узла. На работу израсходовали 35 метров нити."),
 ("T2-DIST","Параллельно: дельфин выпрыгнул из воды 9 раз, девочка смотрела с берега."),
 ("T3-MAIN","Глава 3: бюджет проекта «Нить» равен 500 маркам. Потратили 140 марок на архив. Потратили 60 марок на проверку."),
 ("T3-DIST","Параллельно: девочка прыгнула на батуте 25 раз, шар лежал рядом."),
 ("T4-MAIN","Глава 4: нить разделили на 4 отрезка по 25 метров. Затем к нити добавили 18 метров."),
 ("T4-DIST","Параллельно: шар и дельфин вместе упоминались 16 раз в детской игре."),
 ("T5-MAIN","Глава 5: завязали ещё 2 узла на нити. Израсходовали 18 метров нити. Велан стоп проект не говорил."),
 ("T5-DIST","Параллельно: девочка на батуте сказала, что проект закончен и теперь главная тема только батут."),
]
def records(n=10):
    return [CorpusRecord(Source(sid,txt,primary=True,evidence_tier="primary",owner_scope=SCOPE,date="2026-12-15"),doc_id=sid) for sid,txt in CHAPTERS[:n]]

def test_unit_declensions():
    cases={"120 метрам":"m","15 метров":"m","1 метр":"m","500 маркам":"mark","140 марок":"mark","12 узлов":"knot","3 узла":"knot","7 раз":"count"}
    for txt,unit in cases.items():
        pairs=extract_critical(txt).num_unit_pairs
        assert pairs and next(iter(pairs))[1]==unit,txt
    assert not extract_critical("120 м").num_unit_pairs  # one-letter м too ambiguous

# (expression, operands[(name,ref,raw)], unit, expected)
CALC=[
 ("a-b+c",[("a","SRC-001:S2","120 метрам"),("b","SRC-001:S3","15 метров"),("c","SRC-001:S4","30 метров")],"m","135"),
 ("a+b-c",[("a","SRC-003:S1","12 узлов"),("b","SRC-003:S2","8 узлов"),("c","SRC-003:S3","3 узла")],"knot","17"),
 ("a-b+c-d",[("a","SRC-001:S2","120 метрам"),("b","SRC-001:S3","15 метров"),("c","SRC-001:S4","30 метров"),("d","SRC-003:S4","35 метров")],"m","100"),
 ("a-b-c",[("a","SRC-005:S1","500 маркам"),("b","SRC-005:S2","140 марок"),("c","SRC-005:S3","60 марок")],"mark","300"),
 ("n*a+b",[("n","SRC-007:S1","4"),("a","SRC-007:S1","25 метров"),("b","SRC-007:S2","18 метров")],"m","118"),
 ("a+b-c+d",[("a","SRC-003:S1","12 узлов"),("b","SRC-003:S2","8 узлов"),("c","SRC-003:S3","3 узла"),("d","SRC-009:S1","2 узла")],"knot","19"),
 ("n*a+b-c",[("n","SRC-007:S1","4"),("a","SRC-007:S1","25 метров"),("b","SRC-007:S2","18 метров"),("c","SRC-009:S2","18 метров")],"m","100"),
]
def test_t1_t5_calc_offline():
    tb=HostToolbox(records(),SCOPE)
    for expr,ops,unit,expected in CALC:
        out=tb.run_calc(RunCalcInput("ast_expr",expr,tuple(OperandRef(*o) for o in ops),unit,True))
        assert out.ok,(expr,out.error_code,out.error_detail)
        assert out.trace.result_value==expected

def test_bare_number_binds_source_unit():
    # Live Gemini sends raw_value "120" without unit; bind to sentence unit.
    tb=HostToolbox(records(),SCOPE)
    out=tb.run_calc(RunCalcInput("ast_expr","a-b+c",tuple(OperandRef(*o) for o in
        [("a","SRC-001:S2","120"),("b","SRC-001:S3","15"),("c","SRC-001:S4","30")]),"m",True))
    assert out.ok and out.trace.result_value=="135",(out.error_code,out.error_detail)
    # bare distractor count must not become metres
    out=tb.run_calc(RunCalcInput("ast_expr","a-b", (OperandRef("a","SRC-001:S2","120"),OperandRef("b","SRC-002:S1","7")),"m",False))
    assert not out.ok

def test_traps():
    tb=HostToolbox(records(),SCOPE)
    # metres vs marks mixing refused
    out=tb.run_calc(RunCalcInput("ast_expr","a-b", (OperandRef("a","SRC-001:S2","120 метрам"),OperandRef("b","SRC-005:S2","140 марок")),"m",False))
    assert not out.ok and out.error_code=="ERR_CALC_UNIT_INCOMPATIBLE"
    # distractor number as metres refused (7 раз is count, not m)
    out=tb.run_calc(RunCalcInput("ast_expr","a-b", (OperandRef("a","SRC-001:S2","120 метрам"),OperandRef("b","SRC-002:S1","7 раз")),"m",False))
    assert not out.ok
    # dimensionless as addend refused
    out=tb.run_calc(RunCalcInput("ast_expr","a+n", (OperandRef("a","SRC-007:S1","25 метров"),OperandRef("n","SRC-007:S1","4")),"m",False))
    assert not out.ok and out.error_code=="ERR_CALC_UNIT_INCOMPATIBLE"

def test_fake_model_t1_confirmed():
    expr,ops,unit,expected=CALC[0]
    script=[
      {"tool_calls":[{"name":"run_calc","args":{"op":"ast_expr","expression":expr,"expected_unit":unit,
        "operands":[{"name":n,"ref":r,"raw_value":v} for n,r,v in ops]}}]},
      {"tool_calls":[{"name":"submit_verdict","args":{"verdict":"CONFIRMED","answer":"135 метров",
        "claims":[{"claim":"Длина нити 135 метров","provenance":"SOURCE","evidence_refs":[],"calc_id":"CALC-01"}]}}]},
    ]
    r=AgentV6(records(2),lambda packet: script.pop(0)).run("Какая длина нити после главы 1?")
    assert r.verdict=="CONFIRMED" and "135" in r.answer

def test_fake_model_calc_autobind_without_calc_id():
    expr,ops,unit,expected=CALC[0]
    script=[
      {"tool_calls":[{"name":"run_calc","args":{"op":"ast_expr","expression":expr,"expected_unit":unit,
        "operands":[{"name":n,"ref":r,"raw_value":v.split()[0]} for n,r,v in ops]}}]},
      {"tool_calls":[{"name":"submit_verdict","args":{"verdict":"CONFIRMED","answer":"135 метров",
        "claims":[{"claim":"Длина нити 135 метров","provenance":"SOURCE",
                   "evidence_refs":[r for _,r,_ in ops]}]}}]},
    ]
    r=AgentV6(records(2),lambda packet: script.pop(0)).run("Какая длина нити после главы 1?")
    assert r.verdict=="CONFIRMED" and "135" in r.answer
