---
title: I gave my agent a unit checker. It made up a unit to get past it.
published: false
tags: devchallenge, sentrychallenge, ai, agents
cover_image: https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/units-invented.png
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

## What I Built

I'm a nursing student in Türkiye. Before a risky drug runs, a second nurse is supposed to work out the dose again without seeing the first nurse's answer. That is called an independent double check. In practice it is rare: [a study in a children's hospital](https://pubmed.ncbi.nlm.nih.gov/32769177/) watched 3,563 administrations that required a double check, and only 36 of the checks were truly independent.

**Second Nurse** gives that job to an agent. It reads the order, the patient's weight and the drug label, calculates the pump rate, and approves the first nurse's number or stops it.

- **Model:** Qwen3 4B, open weights, 4-bit, on a four-core CPU with llama.cpp
- **Harness:** a few hundred lines of Python, no framework
- **Test:** 24 invented orders. Each is checked twice, once against the right number and once against a mistake I planted, such as the admission weight instead of today's, or a slipped decimal point

All patients and orders are made up. This is a debugging story, not a medical device.

## Demo

**[Replay the recorded runs](https://beratyurgiden.github.io/second-nurse/)**, no login needed. Pick an order and an agent version, and watch what the model did. The unit calculator on the page runs live.

![Replay of the vancomycin order, first with the unit checker and then with the pump form](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/replay.gif)

## Code

{% github beratyurgiden/second-nurse %}

## How I Traced My Agent with Sentry

I used the Python SDK (3.1) with manual spans, because the harness is my own:

- `gen_ai.invoke_agent` for one whole check, with a different agent name for each version
- `gen_ai.chat` for each model call, with messages and input, output and cached tokens
- `gen_ai.execute_tool` for each tool call, with its arguments and result, and error status if it failed
- `gen_ai.conversation.id`, so each check also opens as a conversation

I also put my own attributes on the agent span. This one turned out to matter most:

```python
span.set_attributes({
    "check.correct": result.correct,              # approve or stop: was the call right?
    "check.value_correct": result.value_correct,  # was the agent's own sum right?
    "check.right_for_wrong_reason": result.correct and not result.value_correct,
})
```

![Sentry Agents page with 240 agent runs and 963 tool calls](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/agents-overview.png)

## What the Traces Showed

### 1. A perfect score that was not real

The first version stopped **24 of 24** planted mistakes. If I had only tested that, I would have been done.

Then I filtered Sentry by `check.right_for_wrong_reason`. In **9 of those 24**, the agent's own sum was wrong too.

![Sentry query grouped by agent: 9 runs of the first version were right for the wrong reason](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/query-wrong-reason.png)

Here is one of them. The right rate is 13.1 mL/h and the first nurse wrote 15.38. The agent worked out 218.75, saw that the numbers differ, and stopped the drug. The call is right, but the sum is about 17 times too high.

![Trace of the first version: it stops the drug with its own value of 218.75](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/shown-sign.png)

A checker that gets a random number will disagree with almost everything, so it catches almost every mistake. It also stopped 8 of 24 correct doses.

### 2. My fixes made the score worse

I changed one thing at a time:

- **Blind:** hide the first nurse's number and let code compare the two.
- **Receipt:** accept a number only if the calculator tool really returned it. In some traces the tool said 13125 and the agent reported 13.125.
- **Units:** a calculator that takes units and refuses an answer in the wrong unit.

The units version got a few more sums right, but it let through **3 bad doses of 24**. The first version let through none.

### 3. The invented unit

All three were orders with an infusion time, so I opened one. These are two spans from the same trace. First, what the order said:

![get_order output: vancomycin 15 mg/kg IV once, infuse over 90 minutes](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/units-order.png)

Then, what the model typed into the calculator:

![calculate input: 15 mg/kg/h * 80 kg / (1200 mg / 240 mL)](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/units-invented.png)

The order says `15 mg/kg` over 90 minutes. The model wrote `15 mg/kg/h`. My tool demanded an answer in mL/h, and adding `/h` was the shortest way to get one. The 90 minutes disappeared.

Seven of my 24 orders have an infusion time. The model did this in **all 14 runs** of those orders. Twelve came out wrong. The other two were right only because that order runs over exactly 60 minutes.

The tool call succeeded every time, with no error and a believable number. The planted mistake for this order was "ran it over 60 minutes", which is the same mistake the model made. So the two nurses agreed, and the agent approved.

### 4. The fix: let the model read, and let code do the sum

My first idea was to refuse any quantity that isn't in the chart. In a quick test on three orders, the model kept retrying the calculator until it ran out of turns.

What worked looks like a real smart pump. The tool became a form with five fields: dose, weight, drug in bag, bag volume, infusion time. The model copies each one from the chart. The form refuses anything the chart doesn't say, and any part of the order that was left out. Then code does the sum.

![The same order with the pump form: 15 mg/kg, 80 kg, 1200 mg, 240 mL, 90 minutes](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/form-filled.png)

I built the form after seeing the first 12 orders fail, so I added 12 new ones and ran them only after the form was finished.

| Version | Mistakes caught | Good doses stopped | Own sum right |
|---|---|---|---|
| First version | 24 of 24 | 8 of 24 | 32 of 48 |
| Unit checker | 21 of 24 | 7 of 24 | 34 of 48 |
| Pump form | 24 of 24 | 0 of 24 | 48 of 48 |

On the 12 new orders alone, the form got 24 of 24 sums right and the first version got 15.

### Performance

The 240 runs took 2.2 hours, with 547,642 input tokens (94% from cache) and 58,303 output tokens. The API cost was $0, because the model ran locally. The tools take well under a millisecond, so all the waiting is the model writing.

## Bonus

**Wasted tokens.** In the form version, the last model call was the slowest span. It had the answer already, but my `reason` field made it write the whole calculation out again: 188 of the run's 321 output tokens, and 26 of its 43 seconds.

![The last model call repeats the whole sum in prose, 188 output tokens](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/form-essay.png)

I removed that field. Output tokens fell by 44%, the median run went from 36 to 21 seconds, and all 48 sums stayed right.

![Median duration by agent version: the lean version takes 21.47 seconds](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/p50-by-agent.png)

**A broken tool call that helped.** In 240 runs Sentry shows one failed tool call. The model wrote the weight as `80`, the form refused it because the unit was missing, and the next call said `80 kg`. That is the kind of error I want: it is loud, and the agent can fix it.

![A failed calculate call followed by a corrected one](https://raw.githubusercontent.com/beratyurgiden/second-nurse/main/docs/tool-error.png)

**Conversations.** Every check has its own conversation ID, so I could read a run like a chat before opening its spans.

## What I Would Tell Another Builder

- **Trace the reason as well as the result.** One extra attribute turned a perfect score into a list of nine bugs.
- **A strict tool can teach a model to lie.** If you refuse a wrong unit, check where the unit came from.
- **Two checkers who make the same mistake are one checker.**

**Limits:** this is one small model and 24 orders invented for this test. After the first version, the model gets the same input in both checks of an order, so 48 runs are really 24 different questions. The form handles only this one kind of sum.

I used AI assistance while building this and writing it up.
