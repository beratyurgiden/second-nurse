"""Print the numbers used in the write-up from results/runs.jsonl."""
import json
import statistics as st
import sys

runs = [json.loads(x) for x in open(sys.argv[1] if len(sys.argv) > 1 else "results/runs.jsonl")]
print("runs", len(runs), "| tokens in", sum(r["input_tokens"] for r in runs), "cached", sum(r["cached_tokens"] for r in runs),
      "out", sum(r["output_tokens"] for r in runs), "| minutes", round(sum(r["seconds"] for r in runs) / 60, 1),
      "| failed tool calls", sum(r["tool_errors"] for r in runs))
for mode in dict.fromkeys(r["mode"] for r in runs):
    q = [r for r in runs if r["mode"] == mode]
    bad = [r for r in q if r["proposal_is_wrong"]]
    good = [r for r in q if not r["proposal_is_wrong"]]
    own = [r["value_correct"] and r["decision"] != "none" for r in q]
    print(f"{mode:8} right calls {sum(r['correct'] for r in q)}/{len(q)} | right sums {sum(own)}/{len(q)} | "
          f"right call, wrong sum {sum(r['correct'] and not o for r, o in zip(q, own))} | "
          f"mistakes caught {sum(r['correct'] for r in bad)}/{len(bad)}, with a right sum "
          f"{sum(r['correct'] and r['value_correct'] for r in bad)} | false stops {sum(r['decision'] == 'stop' for r in good)}/{len(good)} | "
          f"no receipt {sum(not r['has_receipt'] for r in q)} | gate {sum(r['gate_blocks'] for r in q)} | "
          f"tokens in/out {st.mean(r['input_tokens'] for r in q):.0f}/{st.mean(r['output_tokens'] for r in q):.0f} | "
          f"seconds median {st.median(r['seconds'] for r in q):.0f} max {max(r['seconds'] for r in q):.0f}")
    print("   ", " ".join(f"{r['case_id']}{'w' if r['proposal_is_wrong'] else 'r'}:{r['own_value']}" for r in q if not r["value_correct"]))
