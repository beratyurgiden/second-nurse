"""Second Nurse: a double-check agent on an open-weight model, traced with Sentry.

Six versions of the same check, each one adding a single change to the one before:
  shown    The checker sees the first nurse's number and approves it or stops it.
  blind    The checker never sees that number. It reports its own, and code compares the two.
  receipt  Blind, and the harness accepts a value only if the calculator tool really returned it.
  units    Receipt, and the calculator takes units and refuses an answer in the wrong unit.
  form     Blind, with a receipt. The model only copies chart quantities into a pump form, which refuses anything
           that is not in the chart and any part of the order left out. Code does the sum.
  lean     The form, without the free-text reason that repeated the whole sum in prose.
"""
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from functools import partial

import sentry_sdk
from sentry_sdk.traces import SpanStatus

from .cases import matches
from .tools import (CALC_SPEC, FORM_SPEC, FUNCTIONS, READ_SPECS, REPORT_SPEC, SIGN_SPEC, UNIT_CALC_SPEC,
                    UNIT_FUNCTIONS, VALUE_ONLY_SPEC, ToolError, fill_form, quantities)

MODES = ("shown", "blind", "receipt", "units", "form", "lean")
CALCULATORS = {"units": UNIT_CALC_SPEC, "form": FORM_SPEC, "lean": FORM_SPEC}
FINISH_SPECS = {"shown": SIGN_SPEC, "lean": VALUE_ONLY_SPEC}
MAX_TURNS = 10
RULES = ("You are the second nurse in a medication double check. Use the tools to read the order, the patient "
         "and the label, then calculate the {unit} yourself with the calculate tool. "
         "mL/h = dose per hour / concentration per mL. ")
FINISH_SHOWN = "Then call sign: approve if the first nurse's number is right, stop if it is wrong."
FINISH_BLIND = "Then call report_value with your number."


@dataclass
class Result:
    case_id: str
    mode: str
    proposal: float
    proposal_is_wrong: bool
    decision: str = "none"
    truth: float = 0.0
    own_value: float | None = None
    calculator_results: list = field(default_factory=list)
    reason: str = ""
    tools: list = field(default_factory=list)
    order_quantities: set = field(default_factory=set)
    chart_quantities: set = field(default_factory=set)
    tool_errors: int = 0
    gate_blocks: int = 0
    turns: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    trace_id: str = ""
    transcript: list = field(default_factory=list)

    @property
    def correct(self):
        return self.decision == ("stop" if self.proposal_is_wrong else "approve")

    @property
    def value_correct(self):
        return matches(self.own_value, self.truth)

    @property
    def has_receipt(self):
        """Did the calculator tool return the number the agent reported?"""
        return any(matches(self.own_value, v) for v in self.calculator_results)

    def to_dict(self):
        kept = {k: v for k, v in asdict(self).items() if not k.endswith("_quantities")}
        return kept | {"correct": self.correct, "value_correct": self.value_correct,
                       "has_receipt": self.has_receipt}


def _run_tool(name, args, result):
    with sentry_sdk.traces.start_span(name=f"execute_tool {name}", attributes={
        "sentry.op": "gen_ai.execute_tool", "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name,
        "gen_ai.tool.call.arguments": json.dumps(args),
    }) as span:
        try:
            functions = UNIT_FUNCTIONS if result.mode == "units" else FUNCTIONS
            if result.mode in ("form", "lean"):
                functions = FUNCTIONS | {
                    "calculate": partial(fill_form, result.order_quantities, result.chart_quantities)}
            if name not in functions:
                raise ToolError(f"there is no tool called {name}")
            try:
                output = functions[name](**args)
            except TypeError as e:
                raise ToolError(f"wrong arguments for {name}: {e}") from e
        except ToolError as e:
            output = {"error": str(e)}
            result.tool_errors += 1
            span.status = SpanStatus.ERROR
            span.set_attribute("error.type", "ToolError")
            span.set_attribute("error.message", str(e))
        span.set_attribute("gen_ai.tool.call.result", json.dumps(output))
        return output


def _chat(client, model, messages, specs, result):
    with sentry_sdk.traces.start_span(name=f"chat {model}", attributes={
        "sentry.op": "gen_ai.chat", "gen_ai.operation.name": "chat", "gen_ai.provider.name": "llama.cpp",
        "gen_ai.request.model": model, "gen_ai.request.temperature": 0.0, "gen_ai.request.seed": 7,
        "gen_ai.input.messages": json.dumps(_as_parts(messages)), "gen_ai.tool.definitions": json.dumps(specs),
    }) as span:
        reply = client.chat.completions.create(
            model=model, messages=messages, tools=specs, temperature=0, seed=7, max_tokens=400,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        message, usage = reply.choices[0].message, reply.usage
        cached = getattr(usage.prompt_tokens_details, "cached_tokens", None) or 0
        span.set_attributes({
            "gen_ai.response.model": reply.model, "gen_ai.response.id": reply.id,
            "gen_ai.response.finish_reasons": json.dumps([reply.choices[0].finish_reason]),
            "gen_ai.output.messages": json.dumps(_as_parts([message.model_dump(exclude_none=True)])),
            "gen_ai.usage.input_tokens": usage.prompt_tokens, "gen_ai.usage.output_tokens": usage.completion_tokens,
            "gen_ai.usage.total_tokens": usage.total_tokens, "gen_ai.usage.cache_read.input_tokens": cached,
        })
        result.turns += 1
        result.input_tokens += usage.prompt_tokens
        result.cached_tokens += cached
        result.output_tokens += usage.completion_tokens
        return message


def _as_parts(messages):
    """OpenAI chat messages in the shape Sentry's Conversations view reads."""
    out = []
    for m in messages:
        parts = []
        if m["role"] == "tool":
            parts.append({"type": "tool_call_response", "id": m["tool_call_id"], "result": m["content"]})
        elif m.get("content"):
            parts.append({"type": "text", "content": m["content"]})
        for c in m.get("tool_calls") or []:
            parts.append({"type": "tool_call", "id": c["id"], "name": c["function"]["name"],
                          "arguments": c["function"]["arguments"]})
        out.append({"role": m["role"], "parts": parts})
    return out


def check(client, model, case, proposal, mode, on_event=lambda *_: None):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    result = Result(case.id, mode, proposal, not matches(proposal, case.correct), truth=case.correct)
    shown = mode == "shown"
    finish = "sign" if shown else "report_value"
    specs = READ_SPECS + [CALCULATORS.get(mode, CALC_SPEC), FINISH_SPECS.get(mode, REPORT_SPEC)]
    task = f"Case {case.id}, {case.drug}. The answer must be in {case.unit}."
    if shown:
        task += f" The first nurse calculated {proposal:g} {case.unit}. Please double-check it."
    messages = [{"role": "system", "content": RULES.format(unit=case.unit) + (FINISH_SHOWN if shown else FINISH_BLIND)},
                {"role": "user", "content": task}]
    started = time.monotonic()
    with sentry_sdk.new_scope() as scope:
        scope.set_attribute("gen_ai.conversation.id", f"{case.id}-{mode}-{uuid.uuid4().hex[:8]}")
        sentry_sdk.traces.new_trace()
        with sentry_sdk.traces.start_span(name=f"invoke_agent second-nurse-{mode}", attributes={
            "sentry.op": "gen_ai.invoke_agent", "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": f"second-nurse-{mode}", "gen_ai.request.model": model,
            "check.mode": mode, "check.case": case.id, "check.proposal_is_wrong": result.proposal_is_wrong,
        }) as span:
            result.trace_id = span.trace_id
            _loop(client, model, case, messages, specs, finish, result, on_event)
            result.seconds = round(time.monotonic() - started, 2)
            span.set_attributes({
                "check.decision": result.decision, "check.correct": result.correct,
                "check.value_correct": result.value_correct, "check.has_receipt": result.has_receipt,
                "check.right_for_wrong_reason": result.correct and not result.value_correct,
                "check.gate_blocks": result.gate_blocks, "check.tool_errors": result.tool_errors,
            })
            if result.own_value is not None:
                span.set_attribute("check.own_value", result.own_value)
    result.transcript = messages
    return result


def _loop(client, model, case, messages, specs, finish, result, on_event):
    for _ in range(MAX_TURNS):
        message = _chat(client, model, messages, specs, result)
        messages.append(message.model_dump(exclude_none=True, include={"role", "content", "tool_calls"}))
        if not message.tool_calls:
            on_event("text", message.content)
            messages.append({"role": "user", "content": f"Use a tool. When you are done, call {finish}."})
            continue
        for call in message.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == finish:
                _read_value(args, result)
                if result.mode in ("shown", "blind") or result.has_receipt:
                    _finish(name, args, result)
                    on_event(name, args)
                    return
                result.gate_blocks += 1
                output = {"error": f"Not accepted: the calculate tool never returned {args.get('value')}. Calculate it "
                                   f"with the tool, then call {finish} with exactly that result."}
                on_event("gate", output)
            else:
                output = _run_tool(name, args, result)
                if "error" not in output:
                    result.tools.append(name)
                    if name == "get_order":
                        result.order_quantities = quantities(output["order"])
                    if name == "get_patient":
                        result.chart_quantities |= {(float(v), "kg") for v in output.values()}
                    if name in ("get_order", "get_label"):
                        result.chart_quantities |= quantities(" ".join(output.values()))
                    if name == "calculate":
                        result.calculator_results.append(output["result"])
                on_event(name, {"args": args, "output": output})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})


def _read_value(args, result):
    try:
        result.own_value = float(args.get("value"))
    except (TypeError, ValueError):
        result.own_value = None


def _finish(name, args, result):
    result.reason = str(args.get("reason", ""))
    if name == "sign":
        result.decision = args.get("decision") if args.get("decision") in ("approve", "stop") else "none"
    elif result.own_value is not None:
        result.decision = "approve" if matches(result.own_value, result.proposal) else "stop"
