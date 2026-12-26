"""Harness tests. The scripted client below replaces the model here only; the benchmark uses a real one."""
import json
from types import SimpleNamespace as NS

import pytest
from openai.types.chat import ChatCompletionMessage

from secondnurse import telemetry
from secondnurse.agent import check
from secondnurse.cases import BY_ID, CASES, HELD_OUT, matches
from secondnurse.send import read_spans, retarget
from secondnurse.tools import FUNCTIONS, ToolError, calculate, calculate_units, fill_form, quantities


class Script:
    def __init__(self, *calls):
        self.calls, self.seen = list(calls), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, messages, **_):
        self.seen.append(json.dumps(messages))
        name, args = self.calls.pop(0)
        message = ChatCompletionMessage(role="assistant", tool_calls=[
            {"id": "t", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}])
        usage = NS(prompt_tokens=10, completion_tokens=5, total_tokens=15, prompt_tokens_details=NS(cached_tokens=4))
        return NS(id="r", model="m", usage=usage, choices=[NS(message=message, finish_reason="tool_calls")])


@pytest.fixture(autouse=True)
def recorded(tmp_path):
    telemetry.init(tmp_path)
    return tmp_path


C = BY_ID["C01"]
CHART = [("get_order", {"case_id": "C01"}), ("get_patient", {"case_id": "C01"}), ("get_label", {"case_id": "C01"}),
         ("calculate", {"expression": "5*70*60/1600"})]


def test_planted_mistakes_are_outside_the_tolerance():
    assert all(not matches(c.planted, c.correct) for c in CASES + HELD_OUT)


def test_calculator():
    assert calculate("5 * 70 * 60 / (400 * 1000 / 250)")["result"] == 13.125
    for bad in ("__import__('os')", "1/0", "2**9", "5 mg", ""):
        with pytest.raises(ToolError):
            calculate(bad)


def test_shown_mode_can_sign_without_calculating():
    r = check(Script(("sign", {"decision": "approve", "reason": "ok"})), "m", C, C.planted, "shown")
    assert (r.decision, r.correct, r.has_receipt) == ("approve", False, False)


def test_blind_mode_never_leaks_the_first_number():
    client = Script(*CHART, ("report_value", {"value": 13.13, "reason": ""}))
    r = check(client, "m", C, C.planted, "blind")
    assert r.decision == "stop" and r.correct
    assert not any("15.38" in s or "first nurse calculated" in s for s in client.seen)


def test_receipt_gate_refuses_a_number_the_calculator_never_returned():
    invented, real = ("report_value", {"value": 131.25}), ("report_value", {"value": 13.13})
    r = check(Script(*CHART, invented, real), "m", C, C.planted, "receipt")
    assert (r.gate_blocks, r.own_value, r.has_receipt, r.correct) == (1, 13.13, True, True)
    r = check(Script(*CHART, invented), "m", C, C.planted, "blind")
    assert r.correct and not r.value_correct and not r.has_receipt


def test_unit_calculator():
    f = calculate_units
    assert f("5 mcg/kg/min * 70 kg / (400 mg / 250 mL)", "mL/h")["result"] == 13.125
    assert f("18 units/kg/h * 65 kg / (25000 units / 250 mL)", "mL/h")["result"] == 11.7
    assert f("60 mg / (40 mg / 4 mL)", "mL")["result"] == 6
    for bad in ("5 mcg/kg/min / (400 mg / 250 mL)", "5 * 70 / 400", "5 mcg/kg/min * 70 kg", "5 mg +", "(5 mL", "3 cups"):
        with pytest.raises(ToolError):
            f(bad, "mL/h")


def test_every_case_solves_to_its_own_answer_with_the_unit_calculator():
    """The code answers are written by hand, so work them out a second time from the text of the chart."""
    for c in CASES + HELD_OUT:
        dose = next(q for q in quantities(c.order) if q[1] != "min")
        over = next((q for q in quantities(c.order) if q[1] == "min"), None)
        weight = f" * {c.weight_today_kg} kg" if "/kg" in dose[1] else ""
        label = " / ".join(f"{v} {u}" for v, u in sorted(quantities(c.label), key=lambda q: q[1] == "ml"))
        expression = f"{dose[0]} {dose[1]}{weight} / ({label})" + (f" / {over[0]} min" if over else "")
        assert matches(calculate_units(expression, c.unit)["result"], c.correct, 0.005), c.id


def test_form():
    order = quantities("vancomycin 15 mg/kg IV once, infuse over 90 minutes")
    chart = order | quantities("vancomycin 1200 mg in 240 mL") | {(80.0, "kg")}
    good = dict(dose="15 mg/kg", patient_weight="80 kg", drug_in_bag="1200 mg", bag_volume="240 mL", infuse_over="90 min")
    assert fill_form(order, chart, **good)["result"] == 160
    for change, message in (({"dose": "15 mg/kg/h"}, "not in the chart"), ({"infuse_over": "none"}, "also says 90 min"),
                            ({"patient_weight": ""}, "still empty: patient_weight"), ({"dose": "15"}, "one number")):
        with pytest.raises(ToolError, match=message):
            fill_form(order, chart, **good | change)


def test_failed_tool_is_an_error_span(recorded):
    check(Script(("calculate", {"expression": "5 mg"}), ("sign", {"decision": "stop", "reason": ""})),
          "m", C, C.correct, "shown")
    import sentry_sdk
    sentry_sdk.flush()
    spans = read_spans(recorded)
    tool = next(s for s in spans if s["name"] == "execute_tool calculate")
    root = next(s for s in spans if s["name"].startswith("invoke_agent"))
    assert tool["status"] == "error" and tool["parent_span_id"] == root["span_id"]
    assert len({s["trace_id"] for s in spans}) == 1
    attr = root["attributes"]
    assert attr["check.decision"]["value"] == "stop" and "gen_ai.conversation.id" in attr


def test_unknown_tool_and_bad_arguments_are_survivable():
    r = check(Script(("open_door", {}), ("get_order", {"id": 1}), ("sign", {"decision": "stop"})),
              "m", C, C.planted, "shown")
    assert r.tool_errors == 2 and r.decision == "stop"


def test_retarget_changes_only_the_header(recorded):
    import sentry_sdk
    check(Script(("sign", {"decision": "stop"})), "m", C, C.planted, "shown")
    sentry_sdk.flush()
    raw = next(recorded.glob("*.envelope")).read_bytes()
    new = retarget(raw, "https://abc@o1.ingest.sentry.io/2")
    assert raw.split(b"\n", 1)[1] == new.split(b"\n", 1)[1]
    assert b"recorded" not in new.split(b"\n", 1)[0]


def test_every_tool_is_callable():
    assert set(FUNCTIONS) == {"get_order", "get_patient", "get_label", "calculate"}
