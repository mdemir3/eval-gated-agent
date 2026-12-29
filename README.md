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
pytest                                  # 220 unit tests, no LLM needed
python -m evals.run                     # deterministic eval suite; exits 1 on any failure
python -m evals.run --suite all         # + LLM judge (hosted key: gates; local judge: advisory)
JUDGE_PROVIDER=ollama JUDGE_MODEL=qwen2.5:7b \
  python -m evals.llm_judge --results eval-results.json   # judge saved answers with a local model
python -m evals.run --dataset heldout    # cases never used for tuning (report only)
python -m evals.run --dataset dev        # the first held-out set, now used for fixes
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

24 cases written before the fixes they could have shaped, and never used to tune
the agent:

| Category | Cases | Examples |
|---|---|---|
| `rag` | 10 | a stated ordinal superlative ("second-highest in Africa"), a possessive superlative ("Saturn's largest moon"), a duration, a direction, a name that sits next to a more famous one (Swan beside Edison, Watson beside Bell) |
| `api` | 3 | an order status, a member-since year, a two-word weather condition |
| `multi_tool` | 3 | user → city → that country's highest mountain, order → item → inventor, a temperature plus a corpus fact |
| `unanswerable` | 8 | tempting wrong answers in the corpus (Hillary and Norgay for Kilimanjaro, Bell's 1847 for Galileo's birth year), a ring count the corpus never gives, a city with no weather record, an address the order record lacks, a population nobody states |

CI runs them in their own job, beside the gate, and gives them their own report.
They don't block a merge: their job is to show how far the golden 23/23 carries
to questions nobody tuned for. The same unit tests check their key facts against
the sources, and that no question repeats one from another set.

### Dev set: `evals/dev.jsonl`

The first held-out set, 28 cases. Its misses were studied and fixed (see
[Results](#results)), so it no longer measures anything unseen. CI still runs it
beside the held-out set, so a later change that breaks one of those fixes shows up.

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
uses `qwen2.5:7b` (Alibaba's Qwen family) against the agent's `llama3.2:3b`
(Meta's Llama), and scores the answers the eval jobs saved, so the agent isn't run
twice.

The tradeoff is that a small local judge is a weak grader. I tried `qwen2.5:3b`
first ([run 52449546273](https://github.com/mdemir3/eval-gated-agent/actions/runs/52449546273)): it gave correct answers like "Ottawa" a
faithfulness of 0 and most answers a relevancy of 0, so its scores couldn't tell a
right answer from a wrong one. The 7B model separates them much better (see
Results), but it still misses wrong answers whose words are all in the evidence,
and it rates some short correct two-part answers (multi-02, multi-04) low on relevancy.
Output it can't parse is shown as `error`, never as a score. Read its numbers as a
trend between runs and as pointers to cases worth opening, not as proof of
faithfulness. That's why it can't block a merge. On a CPU runner it also has a
time budget: cases it doesn't reach in 35 minutes are listed as not scored. In the
reported run it needed 12 minutes for the golden set and 20 for the held-out set.

### Results

CI run [52584151796](https://github.com/mdemir3/eval-gated-agent/actions/runs/52584151796) on commit `8fcd2bd`: GitHub Actions, Linux x86_64 (CPU),
`ollama:llama3.2:3b`, temperature 0, seed 42. The baseline is run
[52580185469](https://github.com/mdemir3/eval-gated-agent/actions/runs/52580185469) on commit `fe64008`, which added the new held-out cases before any fix.

| Cases passing every check | Before the fixes | After |
|---|---|---|
| Golden (the gate) | 23/23 | **23/23** |
| Held-out (never used for tuning) | 20/24 | **23/24** |
| Dev (the first held-out set) | 22/28 | **28/28** |

The local judge (`qwen2.5:7b`, advisory) scored the run after the fixes at mean
faithfulness 0.98 and relevancy 0.87 on the golden set (15 answered), and 0.88 and
0.81 on the held-out set (16 answered). It gave the one wrong held-out answer,
h2-rag-06, 1.00 on both, and gave three correct ones 0.00 on one metric, which is
why it stays advisory.

The dev set is where the fixes came from, so its 28/28 says the fixes work on the
cases they were written for, nothing more. The held-out set is the honest number:
three of its four misses were the same kind of mistake and the fixes caught them
without being written for them.

What changed:

- **Answers taken from evidence about another subject.** "Venus has no moons." (the
  corpus says it of Mercury), "1847." for user 2's birth year (Bell's, from the
  telephone doc), the Wright brothers for a transatlantic flight. Every word was in
  some evidence item, so the groundedness guard passed them. A new subject guard
  (see [Design notes](#design-notes)) now rejects them. On the held-out set it
  caught Hillary and Norgay for Kilimanjaro, Bell's 1847 for Galileo's birth year,
  and "Riley Demo" as the inventor of the light bulb.
- **A part the plan never searched.** "Telescope; Riley Demo." answered the second
  part from an API record. The subject guard rejects it, and the retry searches the
  corpus for that part and finds Galileo.
- **A superlative guard false alarm.** "Its deepest known point is the Challenger
  Deep" now counts as a superlative about the Pacific.
- **A grader false alarm.** The weather record says "snow" and "It is snowing in
  Oslo." was graded as missing it. A one-word key fact now matches its plain
  inflections.

Still open: held-out h2-rag-06 ("Who received the first successful telephone
call?") answers "Alexander Graham Bell." where the corpus says Bell called Thomas
Watson. The words are right and the roles are swapped, which no lexical guard can
see. Dev ho-api-02 has also needed a verifier retry in some runs that adds a corpus
search the case doesn't expect; it passed in this one.

| Limit per question (golden) | Bound | Most used (case) |
|---|---|---|
| Graph steps (node runs) | 8 | 8 (every unanswerable case) |
| Tool calls | 20 | 4 (multi-01) |
| LLM calls | 1 + 3 × (question parts + 1) | 8 (multi-01, bound 10) |
| Verifier retries | 2 | 2 (every unanswerable case, and multi-01) |

Output isn't fully deterministic on CI, even at temperature 0 with a fixed seed.
multi-01 needed 2 verifier retries in this run and in run [43159021392](https://github.com/mdemir3/eval-gated-agent/actions/runs/43159021392)
(its first draft named "Japan" before any retrieved evidence did), and none in run
[49695172916](https://github.com/mdemir3/eval-gated-agent/actions/runs/49695172916), with no prompt change in between. Wall time depends on the
runner: the same 23 golden cases have taken from 7.8 to 17.3 minutes. See
[Limitations](#limitations) before reading much into the 100%.

### CI: `.github/workflows/evals.yml`

1. **Unit tests**: CPU-only torch, build the index, `pytest`.
2. **Eval suites** (the gate): install Ollama, pull `llama3.2:3b` (cached),
   `python -m evals.run --suite all` on the golden set. A non-zero exit fails the
   job, which blocks the merge once the job is a required check. Its report goes
   in the job summary, titled "golden set (the gate)", and is uploaded with the raw
   `eval-results.json`.
3. **Held-out set (report only)** and **Dev set (report only)**: run beside the
   gate with `--dataset heldout` and `--dataset dev`. Each report goes in its own
   job summary; a failing case never fails the job.
4. **LLM judge, local (golden)** and **(heldout)**: after both, each pulls
   `qwen2.5:7b` (cached) and scores the answers that set saved. Advisory, with a
   35-minute budget; the scores go in each job's summary. These two jobs run on
   pushes to `main` and on manual runs (Actions, evals, Run workflow, which also
   works on a PR's branch), but are skipped on pull requests: they add 15 to 20
   minutes and can't block a merge.

So a run on `main` shows three separate results: the golden gate, the held-out
set, and the judge's scores for each. A pull request shows the first two.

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
- **An answer has to come from evidence about the question's subject.** The first
  held-out set had three wrong answers whose every word was in the evidence:
  "Venus has no moons." took Mercury's "It has no moons", "1847." for user 2's birth
  year took Bell's. The subject guard reads each question part's subjects (its
  names and numbers, and "user N" or "order N" as API records) and needs at least
  one word the answer adds to be in an evidence item that mentions one of them.
  Any one subject is enough, so "English inventor ... as Edison" is anchored by
  Edison even though the text says "England". A part with no subject ("which
  river is that city on?") isn't checked.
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
  24-case held-out set is the measure of that, reported separately. It's small,
  and it was written by the same person who then wrote the fixes, so even though
  the cases were committed first, they aren't fully independent of them.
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
  that it generalises. The subject guard only checks that the answer's words sit
  next to the subject somewhere: "Mainz" for Germany's capital passes it, because
  the printing-press text says "Mainz, Germany".
- **Most refusals rest on the drafter.** In an earlier golden run, the 8 unanswerable
  cases went through 24 verifier passes. 16 were rejected because the drafter
  declared the evidence insufficient, 4 by the groundedness guard (invented
  numbers: none-02 twice, and none-08's "0 moons" and "4 moons" for Jupiter), 2 by
  the superlative guard (none-07's "Olympus Mons.", twice) and 2 by the LLM verifier
  (none-02 and none-05). The consistency check and the whole-string email check did
  not fire; both are covered by unit tests, including the none-06 scenario.
- `API_HINT_WORDS` (which words justify an API call) is specific to this mock API.
- Answers from a 3B model are terse ("Paris; the river Seine.").
- The judge scores come from a local 7B model, not a hosted one, so they're advisory
  (see [LLM-judge suite](#llm-judge-suite)). No hosted key has been used yet.

## Layout

```
agent/        graph.py (nodes, routing, plan validation), state.py, prompts.py,
              lexical.py (guards), llm.py (provider factory), mcp_client.py, main.py (CLI)
tools/mcp_server/
              server.py (MCP server), rag.py (chunking, Chroma), mock_data.py (fake API)
corpus/       21 short Markdown documents
evals/        golden.jsonl, heldout.jsonl, dev.jsonl, deterministic.py, llm_judge.py, run.py, build_index.py
tests/        tools over MCP, graph routing (scripted LLM), guards, eval harness
.github/workflows/evals.yml
```
