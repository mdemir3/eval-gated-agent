"""LLM-judge suite: DeepEval faithfulness + answer relevancy.

Two kinds of judge:

* Hosted (openai/anthropic, with its key set): part of the gate. A case below
  the threshold fails `evals.run --suite all`.
* Local (JUDGE_PROVIDER=ollama, set explicitly): advisory. It scores, but never
  changes an exit code, because a small local model is a noisy grader. It must
  be a different model from the agent's (JUDGE_MODEL set and not equal to
  LLM_MODEL), so a model never grades its own answers.

Anything else reports `LLM-judge: not run (no key)` and scores nothing; the
suite never fabricates a score and never fails CI for a missing key.

Judge config: JUDGE_PROVIDER / JUDGE_MODEL (a hosted provider falls back to
LLM_PROVIDER / LLM_MODEL), threshold JUDGE_THRESHOLD or --judge-threshold
(default 0.7).

`python -m evals.llm_judge --results eval-results.json` scores the answers saved
by an earlier `evals.run`, without running the agent again (CI's judge job).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from agent.llm import LangChainLLM, LLMConfigError, get_chat_model, has_api_key, resolve_config

NOT_RUN_NO_KEY = "LLM-judge: not run (no key)"
HOSTED_JUDGES = ("openai", "anthropic")
LOCAL_JUDGES = ("ollama",)
DEFAULT_THRESHOLD = 0.7


@dataclass
class JudgeCaseResult:
    case_id: str
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    passed: bool = False
    reasons: dict[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass
class JudgeReport:
    ran: bool
    status: str  # human-readable: "ran with ..." or why it didn't run
    threshold: float
    judge_model: str = ""
    advisory: bool = False  # a local judge: reported, never a gate
    results: list[JudgeCaseResult] = field(default_factory=list)
    skipped: int = 0  # answered cases left unscored because the time budget ran out

    @property
    def passed(self) -> bool:
        return not self.ran or all(r.passed for r in self.results)

    @property
    def gate_passed(self) -> bool:
        """What the eval gate goes by: an advisory judge never fails it."""
        return self.advisory or self.passed


def judge_availability() -> tuple[bool, str]:
    """(can run, why not). A local judge needs its own model, never the agent's."""
    explicit = os.getenv("JUDGE_PROVIDER", "").strip().lower()
    provider = explicit or os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit in LOCAL_JUDGES:  # a local judge is opt-in: never inferred from LLM_PROVIDER
        judge_model = os.getenv("JUDGE_MODEL", "").strip()
        agent_model = os.getenv("LLM_MODEL", "").strip()
        if not judge_model:
            return False, "LLM-judge: not run (a local judge needs JUDGE_MODEL set to a model other than the agent's)"
        if judge_model == agent_model:
            return False, f"LLM-judge: not run (the judge can't be the agent's own model, {agent_model})"
    elif provider not in HOSTED_JUDGES or not has_api_key(provider):
        return False, NOT_RUN_NO_KEY
    try:
        resolve_config("JUDGE")
    except LLMConfigError as exc:
        return False, f"LLM-judge: not run ({exc})"
    return True, ""


def _judge_model():
    """A DeepEval judge backed by our env-configured LangChain chat model."""
    from deepeval.models import DeepEvalBaseLLM

    provider, model = resolve_config("JUDGE")
    chat = get_chat_model("JUDGE")
    method = LangChainLLM._METHOD[provider]

    class LangChainJudge(DeepEvalBaseLLM):
        def __init__(self) -> None:
            super().__init__(model=model)

        def load_model(self, *args: Any, **kwargs: Any):
            return chat

        def generate(self, prompt: str, schema: Any = None, **kwargs: Any):
            if schema is not None:
                return chat.with_structured_output(schema, method=method).invoke(prompt)
            return chat.invoke(prompt).content

        async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any):
            if schema is not None:
                return await chat.with_structured_output(schema, method=method).ainvoke(prompt)
            return (await chat.ainvoke(prompt)).content

        def get_model_name(self, *args: Any, **kwargs: Any) -> str:
            return f"{provider}:{model}"

    return LangChainJudge()


def run_judge(
    items: list[tuple[str, dict[str, Any]]], threshold: float, budget_seconds: float | None = None
) -> JudgeReport:
    """`items` = (case_id, final agent state) for answered cases.

    With `budget_seconds`, no new case starts once the budget is spent; the rest
    are counted in `skipped` rather than scored.
    """
    available, reason = judge_availability()
    if not available:
        return JudgeReport(ran=False, status=reason, threshold=threshold)

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    judge = _judge_model()
    advisory = resolve_config("JUDGE")[0] in LOCAL_JUDGES
    report = JudgeReport(ran=True, status=f"ran with {judge.get_model_name()}", threshold=threshold,
                         judge_model=judge.get_model_name(), advisory=advisory)
    # Reasons cost an extra call per metric; the report doesn't show them, so a
    # slow local judge skips them.
    include_reason = not advisory
    started = time.monotonic()
    for i, (case_id, state) in enumerate(items):
        if budget_seconds is not None and time.monotonic() - started > budget_seconds:
            report.skipped = len(items) - i
            print(f"Time budget spent: {report.skipped} case(s) left unscored.", flush=True)
            break
        case_started = time.monotonic()
        result = JudgeCaseResult(case_id)
        test_case = LLMTestCase(
            input=state["question"],
            actual_output=state["final"]["answer"],
            retrieval_context=[e["text"] for e in state.get("retrieved_chunks", [])],
        )
        try:
            faith = FaithfulnessMetric(threshold=threshold, model=judge, async_mode=False, verbose_mode=False,
                                       include_reason=include_reason)
            relevancy = AnswerRelevancyMetric(threshold=threshold, model=judge, async_mode=False, verbose_mode=False,
                                              include_reason=include_reason)
            faith.measure(test_case)
            relevancy.measure(test_case)
            result.faithfulness, result.answer_relevancy = faith.score, relevancy.score
            result.reasons = {"faithfulness": faith.reason or "", "answer_relevancy": relevancy.reason or ""}
            result.passed = faith.score >= threshold and relevancy.score >= threshold
        except Exception as exc:  # report the failure; never invent a score
            result.error = f"{type(exc).__name__}: {exc}"
        report.results.append(result)
        # One line per case, so a long run shows progress in the job log rather than looking hung.
        scores = (f"error ({result.error[:80]})" if result.error
                  else f"faithfulness {result.faithfulness:.2f}, relevancy {result.answer_relevancy:.2f}")
        print(f"[{i + 1:>2}/{len(items)}] {case_id:<11} {scores}  {time.monotonic() - case_started:5.1f}s", flush=True)
    return report


def answered_items(states: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    """The (case_id, state) pairs the judge scores: cases the agent answered."""
    return [(case_id, st) for case_id, st in states if (st.get("final") or {}).get("status") == "answered"]


def render_judge(judge: JudgeReport | None) -> list[str]:
    """The report's judge section (without its heading)."""
    if judge is None:
        return ["Not requested (`--suite deterministic`)."]
    if not judge.ran:
        return [judge.status]
    scored = [jr for jr in judge.results if not jr.error]
    verdict = ("PASS" if judge.passed else "FAIL") if scored else "NO SCORES"
    lines = [
        f"Judge `{judge.judge_model}`, threshold {judge.threshold}. **{verdict}**"
        + (" (advisory: a local judge scores but doesn't gate)" if judge.advisory else ""),
        "",
        "| Case | Faithfulness | Answer relevancy | Pass |",
        "|---|---|---|---|",
    ]
    for jr in judge.results:
        f = "error" if jr.error else f"{jr.faithfulness:.2f}"
        a = "error" if jr.error else f"{jr.answer_relevancy:.2f}"
        lines.append(f"| {jr.case_id} | {f} | {a} | {'yes' if jr.passed else 'no'} |")
    if scored:
        mean_f = sum(jr.faithfulness for jr in scored) / len(scored)
        mean_a = sum(jr.answer_relevancy for jr in scored) / len(scored)
        lines += ["", f"Mean faithfulness {mean_f:.2f}, mean answer relevancy {mean_a:.2f} over {len(scored)} answered case(s)."]
    errors = len(judge.results) - len(scored)
    if errors:
        lines += ["", f"{errors} case(s) could not be scored (the judge's output didn't parse or the call failed)."]
    if judge.skipped:
        lines += ["", f"{judge.skipped} answered case(s) were not scored: the time budget ran out."]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the answers saved by evals.run with the LLM judge.")
    parser.add_argument("--results", required=True, help="a results file written by evals.run")
    parser.add_argument("--title", default="LLM-judge", help="heading for the report")
    parser.add_argument("--report", default="judge-report.md")
    parser.add_argument("--judge-threshold", type=float, default=None)
    parser.add_argument("--budget-minutes", type=float, default=None,
                        help="start no new case after this long (the rest are reported as not scored)")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()
    threshold = args.judge_threshold or float(os.getenv("JUDGE_THRESHOLD") or DEFAULT_THRESHOLD)
    saved = json.loads(open(args.results, encoding="utf-8").read())
    items = answered_items([(row["case"], row.get("state") or {}) for row in saved])
    budget = args.budget_minutes * 60 if args.budget_minutes else None
    print(f"Judging {len(items)} answered case(s) of {len(saved)} from {args.results} ...", flush=True)
    judge = run_judge(items, threshold, budget_seconds=budget)
    lines = [f"# {args.title}", "", f"Answered cases scored from `{args.results}`: {len(judge.results)} of {len(items)}.", ""]
    text = "\n".join(lines + render_judge(judge)).rstrip() + "\n"
    with open(args.report, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text, flush=True)  # also in the job log, for readers who can't open the summary or artifacts
    print(judge.status if not judge.ran else f"LLM-judge: {judge.status}, {'PASS' if judge.passed else 'FAIL'}")
    return 0 if judge.gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
