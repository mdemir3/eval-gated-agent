# Eval-Gated Agent

[![evals](https://github.com/mdemir3/eval-gated-agent/actions/workflows/evals.yml/badge.svg?branch=main)](https://github.com/mdemir3/eval-gated-agent/actions/workflows/evals.yml)

A small agent that only answers from its tools, plus the eval
harness that gates every change to it in CI.

The agent is a LangGraph state machine: **Planner → Researcher → Verifier**, with a
bounded retry loop and a **Fallback** that refuses rather than guesses. Its tools
(`rag_search` over a local ChromaDB corpus and `mock_api_get` over a deterministic
fake REST API) are served over **MCP** from a separate process. A 23-case golden
dataset is scored by a **deterministic suite** (no LLM, no key) that blocks merges,
and an **LLM-judge suite** (DeepEval). In CI the judge is a small local model that
scores every run without a key and never blocks; a hosted judge joins the gate
when its key is configured.

Everything runs locally with Ollama. No API key is needed for the agent, the tests
or the gate.

```
                 validated plan            draft + evidence
  question ─▶ Planner ───────────▶ Researcher ─────────────▶ Verifier ──PASS──▶ answer + sources
                                     ▲    │                     │
                                     │    │ MCP over stdio      ├─FAIL, retries < 2 ─▶ back to Researcher
                                     │    ▼                     │   (feedback + wider search)
                                     │  MCP tool server         └─FAIL, retries = 2 ─▶ Fallback:
                                     │   rag_search   (ChromaDB + all-MiniLM-L6-v2)    "I couldn't verify an answer
                                     │   mock_api_get (fake users/orders/weather/…)      from the available sources."
                                     └── each failed call retried once; a failed API call falls back to rag_search
```

## Quickstart

Requires Python 3.11 and, for the default config, [Ollama](https://ollama.com).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # pick LLM_PROVIDER / LLM_MODEL
ollama pull llama3.2:3b                 # if LLM_PROVIDER=ollama

python -m evals.build_index --check     # embed corpus/ into .chroma (downloads the 90 MB embedding model once)
python -m agent.main "Which city does user 3 live in, and which river is that city on?"
pytest                                  # 190 unit tests, no LLM needed
python -m evals.run                     # deterministic eval suite; exits 1 on any failure
python -m evals.run --suite all         # + LLM judge (hosted key: gates; local judge: advisory)
JUDGE_PROVIDER=ollama JUDGE_MODEL=qwen2.5:3b \
  python -m evals.llm_judge --results eval-results.json   # judge saved answers with a local model
python -m evals.run --dataset heldout    # cases never used for tuning (report only)
```

On Linux CI, install CPU-only torch first to avoid the multi-GB CUDA build (see the workflow).
On macOS, keep the virtualenv outside iCloud- or Dropbox-synced folders.

### Configuration

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `ollama`, `openai` or `anthropic` (required) |
| `LLM_MODEL` | model for that provider, e.g. `llama3.2:3b` (required; no default in code) |
| `LLM_TEMPERATURE`, `LLM_SEED` | default `0` and `42` |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OLLAMA_BASE_URL` | provider credentials / URL |
| `JUDGE_PROVIDER`, `JUDGE_MODEL`, `JUDGE_THRESHOLD` | optional judge. A hosted provider and its model fall back to `LLM_*`; `ollama` must be set explicitly, with a `JUDGE_MODEL` other than `LLM_MODEL`. Threshold defaults to `0.7` |
| `CHROMA_DIR` | index location, default `.chroma` |

The tool server subprocess gets only the SDK's safe default environment plus a few
cache/index variables. It never sees the LLM API keys.

## Example

Real output (`llama3.2:3b`). The tracking endpoint fails on its first call by design:

```
$ python -m agent.main "According to its tracking, which city is order 1001 in right now, and which river flows through that city?" --trace
Answer: Paris; the river Seine.
Sources: api:/tracking/1001, capital-france

Plan:
  1. mock_api_get(endpoint='/tracking/1001')  - find the current city of order 1001
  2. rag_search(query='According to its tracking, … that city? {{1.*}}', top_k=3)  - find the river that flows through that city
Tools used:
  - mock_api_get(endpoint='/tracking/1001'): attempt 1 failed (… 503 tracking service timed out (transient, retry)); attempt 2 ok
  - rag_search(query='According to its tracking, … Demo Freight Paris in transit', top_k=3): attempt 1 ok
Verification: PASS (retries: 0)

Full decision trace:
   1. [planner] plan: {… "repairs": ["step 2: invalid endpoint '/inventory/{{1.current_city}} river' (id contains spaces); using rag_search"] …}
   2. [researcher] tool_call: {"tool": "mock_api_get", … "attempt": 1, "ok": false, …}
   …
```

The planner (a 3B model) asked for `/inventory/Paris river`. The plan validator turned
that step into a corpus search seeded with the tracking record, so the answer still
came out right. A question the sources can't answer gets the fallback:

```
$ python -m agent.main "What is the capital of Australia?"
Answer: I couldn't verify an answer from the available sources. Sources consulted: capital-canada, capital-brazil, capital-egypt, capital-norway, capital-japan.
…
Verification: FAIL (retries: 2)
```

`--json` prints only the structured `AgentAnswer` (`status`, `answer`, `sources`,
`verification_verdict`, `retries`, `tools_used`). That's what the evals parse.

## Evals

### Golden dataset: `evals/golden.jsonl`

| Category | Cases | What it tests |
|---|---|---|
| `rag` | 7 | corpus questions, including two-part ones ("who, and in what year?") |
| `api` | 2 | demo-API lookups |
| `multi_tool` | 6 | an API record feeds a corpus search (user → city → river); one hits the flaky endpoint |
| `unanswerable` | 8 | not in the corpus, a 404, an always-500 endpoint, a field the record lacks, two compound questions whose first half the record answers but whose second half (an email, Jupiter's moon count) the sources can't, and a superlative the corpus never states (planet-mars calls Olympus Mons "one of the largest volcanoes", not the highest mountain). The only correct output is the Fallback |

Each case lists its expected key facts, relevant doc ids and expected tools. A unit
test checks that every expected key fact actually appears in the corpus or the API
data, so the dataset can't demand an answer the sources don't support.

### Held-out set: `evals/heldout.jsonl`

28 cases written after the agent was tuned, from the corpus and the mock API
rather than from anything that failed during tuning, and never used to tune it:

| Category | Cases | Examples |
|---|---|---|
| `rag` | 10 | a superlative the corpus states (closest to the Sun, largest planet), two facts in one answer (Mars's moons), an answer that sits in an unexpected document (Galileo is in the telescope doc) |
| `api` | 4 | a temperature with a unit, a weather condition, an order item, a carrier only the flaky tracking endpoint has |
| `multi_tool` | 3 | an API record feeds a corpus search (order → item → inventor, tracking city → country) |
| `unanswerable` | 11 | tempting wrong answers in the corpus (Mainz for Germany's capital, the Wright brothers for a transatlantic flight, Mercury's "no moons" for Venus), a user's member-since year for a birth year, a missing order, a city with no weather record, an order with no tracking |

CI runs them in their own job, beside the gate, and gives them their own report.
They don't block a merge: their job is to show how far the golden 23/23 carries
to questions nobody tuned for. The same unit tests check their key facts against
the sources, and that no held-out question repeats a golden one.

### Deterministic suite (the gate)

| Check | Passes when |
|---|---|
| Output format | the output parses as `AgentAnswer` and is internally consistent (an answer has PASS + sources; a fallback is the fixed message + sources consulted) |
| Tool-call correctness | the set of tools called equals `expected_tools`, and every call's arguments are valid for the tool schema / API routes |
| Key facts | the answer contains every expected key fact (accent-, case- and digit-grouping-insensitive) |
| Lexical groundedness | every expected key fact is contained, by token overlap, in a single retrieved evidence item |
| Retrieval | every relevant doc id was among the retrieved chunks |
| Refusal | Fallback if and only if the case is unanswerable |
| Limits | the run stays within the agent's bounds: node runs, tool calls, LLM calls (for that question) and verifier retries |

"Lexical groundedness" is named that way on purpose: it's token overlap, not
semantic faithfulness. Semantic faithfulness is the judge suite's job. The eval
normalises text with its own code rather than importing the agent's guard, so a bug
in the agent can't make its own eval pass.

### LLM-judge suite

DeepEval `FaithfulnessMetric` and `AnswerRelevancyMetric` on answered cases,
threshold `0.7`. Which judge runs decides what its scores are allowed to do:

| Judge | Set with | Effect |
|---|---|---|
| Hosted | `JUDGE_PROVIDER=openai` or `anthropic`, `JUDGE_MODEL`, and the key in `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` | part of the gate: a case below the threshold fails `--suite all` |
| Local | `JUDGE_PROVIDER=ollama` and a `JUDGE_MODEL` that isn't `LLM_MODEL` | advisory: scores go in the report, the exit code ignores them |
| Neither | | **`LLM-judge: not run (no key)`**, no scores |

The local judge has to be a different model from the agent, so a model never
grades its own answers; the code refuses `JUDGE_MODEL` equal to `LLM_MODEL`. CI
uses `qwen2.5:3b` (Alibaba's Qwen family) against the agent's `llama3.2:3b`
(Meta's Llama), and scores the answers the eval jobs saved, so the agent isn't run
twice. The tradeoff: a 3B judge is a weak, noisy grader. It misreads instructions,
sometimes returns output that doesn't parse (reported as `error`, never as a
score), and shares the blind spots of small models. Read its numbers as a trend
between runs and as pointers to cases worth opening, not as proof of faithfulness.
That's why it can't block a merge. On a CPU runner it also has a time budget: cases
it doesn't reach in 35 minutes are listed as not scored.

### Results

CI run [49695172916](https://github.com/mdemir3/eval-gated-agent/actions/runs/49695172916)
(`workflow_dispatch`) on commit `b6fe84c`, which holds the same agent code, tests and
golden set as the commit that added these numbers: GitHub Actions, Linux x86_64 (CPU),
`ollama:llama3.2:3b`, temperature 0, seed 42.

| Check | Result |
|---|---|
| Output format | 23/23 |
| Tool-call correctness | 23/23 |
| Key facts | 15/15 |
| Lexical groundedness | 15/15 |
| Retrieval | 13/13 |
| Refusal | 23/23 |
| Limits | 23/23 |
| **Cases passing every check** | **23/23** |
| LLM-judge | not run (no key) |

| Limit per question | Bound | Most used (case) |
|---|---|---|
| Graph steps (node runs) | 8 | 8 (every unanswerable case) |
| Tool calls | 20 | 4 (none-03, none-04) |
| LLM calls | 1 + 3 × (question parts + 1) | 7 (none-06 and none-08, bound 10) |
| Verifier retries | 2 | 2 (every unanswerable case) |

The run took 14.4 minutes and made 93 LLM calls for the 23 cases.

Output isn't fully deterministic on CI, even at temperature 0 with a fixed seed.
multi-01 needed 2 verifier retries in run [43159021392](https://github.com/mdemir3/eval-gated-agent/actions/runs/43159021392)
(commit `2ff537e`): its first draft named "Japan" before any retrieved evidence did.
It needed none in run 47744383449 or in this one. No prompt changed in between, and
the superlative guard added since doesn't apply to its question. Wall time depends
on the runner: run [47744383449](https://github.com/mdemir3/eval-gated-agent/actions/runs/47744383449) took
7.8 minutes (92 LLM calls) for the same 23 cases. See [Limitations](#limitations)
before reading much into the 100%.

### CI: `.github/workflows/evals.yml`

1. **Unit tests**: CPU-only torch, build the index, `pytest`.
2. **Eval suites** (the gate): install Ollama, pull `llama3.2:3b` (cached),
   `python -m evals.run --suite all` on the golden set. A non-zero exit fails the
   job, which blocks the merge once the job is a required check. Its report goes
   in the job summary, titled "golden set (the gate)", and is uploaded with the raw
   `eval-results.json`.
3. **Held-out set (report only)**: runs beside the gate with `--dataset heldout`.
   Its report goes in its own job summary; a failing case never fails the job.
4. **LLM judge, local (golden)** and **(heldout)**: after both, each pulls
   `qwen2.5:3b` (cached) and scores the answers that set saved. Advisory, with a
   35-minute budget; the scores go in each job's summary.

So each run shows three separate results: the golden gate, the held-out set, and
the judge's scores for each.

For a hosted judge in the gate, set the repository variables `JUDGE_PROVIDER`
(`openai` or `anthropic`) and `JUDGE_MODEL`, and the matching repository secret,
`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. The local judge jobs keep running either way.

## Design notes

These came out of measuring the agent rather than guessing:

- **All structured-output fields are required, and the answer comes before the
  verdict.** With Ollama's grammar-constrained decoding, optional fields let the 3B
  model emit `{"sufficient": false}` for everything. It did, even with the answer
  sitting in the evidence. Required fields, with the answer written first, fixed
  this.
- **Compound questions are drafted one part at a time.** Asked "which city …, and
  which river …?", the model reliably answered only the first part, even when the
  parts were listed explicitly (that made it worse). Drafting each part separately
  and joining the answers fixed all six multi-part cases.
- **Deterministic guards run before the LLM verifier.** A groundedness guard rejects
  answers containing names or numbers found in neither the evidence nor the
  question. A unit written against its number ("31°C", "8,849m") is split off
  first, so the number is checked and the unit letter isn't mistaken for a name:
  held-out ho-api-01 failed its first draft because "31°C" became the token
  "31C", which the weather record doesn't contain. Emails and URLs are checked as whole strings: an invented
  `riley.demo@example.com` is lowercase, and both "riley" and "demo" appear in user
  3's record, so a word-level check alone would let it through. A completeness
  guard rejects answers to an N-part question that state
  fewer than N specific facts. I tried a "checklist" LLM verifier instead; it scored
  7/10 against the plain verifier's 8/10 on a labelled probe set, and both of the
  plain verifier's misses were half-answers that the completeness guard catches.
  After the LLM verifier, a consistency check treats a PASS that still names
  missing information as a FAIL: the 3B model sometimes mixes up its output fields.
- **A superlative must be stated, about the question's subject, by the answer's
  own sources.** CI run [47744383449](https://github.com/mdemir3/eval-gated-agent/actions/runs/47744383449) answered none-07 ("What is
  the highest mountain on Mars?") with "Olympus Mons.". The name is in planet-mars,
  which only calls it "one of the largest volcanoes", so the groundedness guard
  passed it, and the LLM verifier said "supported". Now, when a question asks for
  "the highest/largest/… X", one evidence item the answer rests on must state that
  superlative outright (not "one of the …" or "second-…") and contain the
  question's names (Mars). The subject matters: geo-everest, the top search hit for
  that question, says "highest mountain", but about Earth. So does the scope the
  source gives the superlative: capital-kenya names Africa, but its "highest" is
  "the highest mountain in Kenya", so it can't support an answer about Africa.
- **Sources are chosen lexically, not taken from the model's citations.** The model
  cited things like `/api/v1/evidence?ids=[capital-canada]`, or documents it hadn't
  used. Sources are the evidence items that contain the answer's specific terms.
- **The plan is validated before anything runs.** Unknown tools are dropped. Invented
  endpoints become corpus searches. Bare `{}` slots get wired to the previous API
  record. Placeholders are renumbered when a step is dropped. API calls are dropped
  for questions that mention no API record type.
- **Every run is bounded.** A run is at most 8 node runs (planner, 3 researcher +
  verifier passes, fallback), 20 tool calls and `1 + 3 × (question parts + 1)` LLM
  calls. The step bound is enforced through LangGraph's `recursion_limit`, which has
  to be 9: LangGraph counts its final "nothing left to run" check as a step. CI
  caught my first version, which used 8 and cut off every retry-then-fallback run.
- **Every eval case gets a fresh MCP server process**, so the flaky endpoint's state
  can't leak between cases.
- **Chunks stay at 120 words (one per doc).** Measured locally with 25-word chunks (47 instead of 21): sanity 4/4 and RAG 7/7, unchanged, but the mean top-hit score fell from 0.760 to 0.745 and rag-07 needed a verifier retry, so I kept 120.

## Limitations

- **The golden set was also the development set.** I tuned the prompts and guards
  while watching these cases. The few-shot examples use no golden data, but 23/23
  is a regression baseline, not a measure of how the agent generalises. The
  28-case held-out set is the measure of that, reported separately; it's still
  small, and written by the same person who tuned the agent.
- **The guards are lexical heuristics.** The groundedness guard can't catch a wrong
  pairing of words that both appear in the evidence. The completeness guard detects
  parts with a regex on ", and which/what/who/in what …". The superlative guard
  knows a fixed list of degree superlatives (not "first" or "most"). Its scope
  check reads a prepositional phrase right after the superlative ("the
  highest mountain in Kenya"), so it rejects Mount Kenya as Africa's highest
  mountain, and it reads a possessive right before the superlative ("Kenya's
  highest mountain") the same way. A scope stated any other way isn't checked.
  It also demands an outright statement, so "second-highest in Africa, after
  Kilimanjaro" doesn't let Kilimanjaro through either. The guard was
  written after none-07 failed, so none-07 passing is not independent evidence
  that it generalises.
- **Most refusals rest on the drafter.** In the reported run, the 8 unanswerable
  cases went through 24 verifier passes. 16 were rejected because the drafter
  declared the evidence insufficient, 4 by the groundedness guard (invented
  numbers: none-02 twice, and none-08's "0 moons" and "4 moons" for Jupiter), 2 by
  the superlative guard (none-07's "Olympus Mons.", twice) and 2 by the LLM verifier
  (none-02 and none-05). The consistency check and the whole-string email check did
  not fire; both are covered by unit tests, including the none-06 scenario.
- `API_HINT_WORDS` (which words justify an API call) is specific to this mock API.
- Answers from a 3B model are terse ("Paris; the river Seine.").
- The judge suite hasn't produced scores for these results, because no hosted key was used.

## Layout

```
agent/        graph.py (nodes, routing, plan validation), state.py, prompts.py,
              lexical.py (guards), llm.py (provider factory), mcp_client.py, main.py (CLI)
tools/mcp_server/
              server.py (MCP server), rag.py (chunking, Chroma), mock_data.py (fake API)
corpus/       21 short Markdown documents
evals/        golden.jsonl, heldout.jsonl, deterministic.py, llm_judge.py, run.py, build_index.py
tests/        tools over MCP, graph routing (scripted LLM), guards, eval harness
.github/workflows/evals.yml
```
