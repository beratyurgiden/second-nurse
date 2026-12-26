# Second Nurse

An agent that does the second check on a medication dose, built on an open-weight model (Qwen3 4B) and traced with
Sentry Agent Tracing. All patients, orders and mistakes are invented. It is a debugging demo, not a medical device.

[Demo: replay the recorded runs](https://beratyurgiden.github.io/second-nurse/)

![Replay of two recorded runs](docs/replay.gif)

## The six versions

| Version | What changes | Right calls | Right sums |
|---|---|---|---|
| `shown` | Sees the first nurse's number, then signs or stops | 40 of 48 | 32 of 48 |
| `blind` | Never sees it; code compares | 19 of 24 | 15 of 24 |
| `receipt` | Its number must come from the calculator tool | 18 of 24 | 14 of 24 |
| `units` | The calculator also checks units | 38 of 48 | 34 of 48 |
| `form` | The model copies chart quantities into a pump form; code does the sum | 48 of 48 | 48 of 48 |
| `lean` | The form, without the free-text reason | 48 of 48 | 48 of 48 |

Each version checks an order twice: once against the right number and once against a planted mistake. `blind` and
`receipt` ran on the first 12 orders only. The others also ran on 12 orders written after the first round. Except in
`shown`, the model's input is the same in both checks, so 48 runs are 24 different inputs.

## Run it

1. Serve the model with [llama.cpp](https://github.com/ggml-org/llama.cpp):
   `llama-server -m Qwen3-4B-UD-Q4_K_XL.gguf --alias qwen3-4b --port 8080 -c 8192 -np 1 --jinja`
2. `pip install -r requirements.txt`
3. `SENTRY_DSN=... python -m secondnurse.bench --modes shown lean --cases C01 C03`

Without `SENTRY_DSN`, the same envelopes are written to `results/envelopes`, and
`SENTRY_DSN=... python -m secondnurse.send results/envelopes` delivers them later.

`python -m pytest` runs the harness tests, which need no model. `python analyze.py results/lean.jsonl` prints the
numbers for one results file. `results/` holds every recorded run, transcripts included.
