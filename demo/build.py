"""Turn the four results files into the self-contained demo page: python demo/build.py "headline" """
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from secondnurse.cases import CASES, HELD_OUT  # noqa: E402

KEEP = ("case_id mode proposal proposal_is_wrong decision own_value truth turns input_tokens output_tokens seconds "
        "trace_id correct value_correct").split()


def steps(transcript):
    out, by_id = [], {}
    for m in transcript[2:]:
        for c in m.get("tool_calls") or []:
            try:
                args = json.loads(c["function"]["arguments"])
            except ValueError:
                args = {}
            step = {"name": c["function"]["name"], "args": args}
            by_id[c["id"]] = step
            out.append(step)
        if m["role"] == "tool":
            by_id[m["tool_call_id"]]["output"] = json.loads(m["content"])
        elif m["role"] == "assistant" and not m.get("tool_calls"):
            out.append({"name": "Answered without a tool", "args": {}, "text": m.get("content") or ""})
    return out


runs = [json.loads(x) for name in ("round1", "round2", "heldout", "lean") for x in open(ROOT / f"results/{name}.jsonl")]
for r in runs:
    r["value_correct"] = r["value_correct"] and r["decision"] != "none"
runs = [{k: r[k] for k in KEEP} | {"steps": steps(r["transcript"])} for r in runs]


def js(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


page = (ROOT / "demo/template.html").read_text()
for mark, value in (("/*RUNS*/[]", runs), ("/*CASES*/[]", [asdict(c) for c in CASES + HELD_OUT]), ("/*FINDING*/''", sys.argv[1])):
    assert mark in page
    page = page.replace(mark, js(value))
(ROOT / "docs/index.html").write_text(page)
