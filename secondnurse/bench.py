"""Run every case with the right number and with the planted mistake, and save each result."""
import argparse
import json
from pathlib import Path

import sentry_sdk
from openai import OpenAI

from . import telemetry
from .agent import MODES, check
from .cases import SETS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="qwen3-4b")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--set", default="first", choices=SETS)
    p.add_argument("--cases", nargs="+", help="only these case ids")
    p.add_argument("--name", default="runs")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    telemetry.init(out / "envelopes")
    client = OpenAI(base_url=a.url, api_key="local", timeout=600, max_retries=0)
    with open(out / f"{a.name}.jsonl", "a") as f:
        for case in (c for c in SETS[a.set] if not a.cases or c.id in a.cases):
            for proposal in (case.correct, case.planted):
                for mode in a.modes:
                    r = check(client, a.model, case, proposal, mode)
                    f.write(json.dumps(r.to_dict() | {"model": a.model}) + "\n")
                    f.flush()
                    sentry_sdk.flush(10)
                    print(f"{case.id} {mode:5} {'WRONG' if r.proposal_is_wrong else 'right'} -> {r.decision:7} "
                          f"{'ok  ' if r.correct else 'MISS'} own={r.own_value} truth={r.truth} "
                          f"receipt={r.has_receipt} calc={r.calculator_results} err={r.tool_errors} gate={r.gate_blocks} "
                          f"tok={r.input_tokens}/{r.output_tokens} {r.seconds}s", flush=True)


if __name__ == "__main__":
    main()
