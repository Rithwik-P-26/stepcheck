"""Typed-steps pipeline (`verify_steps`): statuses, anchoring, diagnosis, hints, fallbacks, speed.

Every model call goes to a FakeProvider; nothing here touches Ollama.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator

import pytest

from stepcheck import pipeline
from stepcheck.hints import hint as hint_mod
from stepcheck.mathcore import equivalence
from stepcheck.providers import FakeProvider, ProviderError, clear_provider_cache, set_provider_override
from stepcheck.schemas import BBox, Report, StepIn

GOOD_HINT = {"hint": "Look again at what happened to the 3 when it moved across the equals sign in your step."}


@pytest.fixture(autouse=True)
def _isolated_providers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("STEPCHECK_MAX_STEPS", "STEPCHECK_LLM_TIMEOUT_S", "STEPCHECK_LOW_CONF", "STEPCHECK_MOCK"):
        monkeypatch.delenv(name, raising=False)
    clear_provider_cache()
    yield
    clear_provider_cache()


@pytest.fixture(scope="module", autouse=True)
def _warm_worker() -> None:
    """Hard steps (radicals) need the equivalence worker; start it once like the app's lifespan does."""
    equivalence.warm_up()


def text_fake(*responses: object, **kw: object) -> FakeProvider:
    fake = FakeProvider(list(responses), default=kw.pop("default", GOOD_HINT), **kw)  # type: ignore[arg-type]
    set_provider_override("text", fake)
    return fake


def steps(*texts: str) -> list[StepIn]:
    return [StepIn(text=t) for t in texts]


def valid(report: Report) -> Report:
    """Every report must survive a JSON round trip through the wire schema."""
    assert isinstance(report, Report)
    return Report.model_validate_json(report.model_dump_json())


async def check(*texts: str, **kw: object) -> Report:
    return valid(await pipeline.verify_steps(steps(*texts), **kw))  # type: ignore[arg-type]


# ---- verdicts --------------------------------------------------------------------------------


async def test_correct_solution_is_verified() -> None:
    fake = text_fake()
    rep = await check("2x+3=7", "2x=4", "x=2")
    assert rep.status == "verified_correct"
    assert [s.status for s in rep.steps] == ["given", "ok", "ok"]
    assert rep.first_error_index is None and rep.diagnosis is None and rep.hint is None and rep.error is None
    assert all(s.detail and s.method and s.relation == "equivalent" for s in rep.steps[1:])
    assert rep.problem_text == "2x+3=7"
    assert "verify" in rep.timings_ms and "hint" not in rep.timings_ms
    assert fake.calls == []  # no hint is asked for a correct solution


async def test_wrong_step_gets_diagnosis_and_llm_hint() -> None:
    fake = text_fake()
    rep = await check("2x+3=7", "2x=10", "x=5", problem="Solve 2x+3=7")
    assert rep.status == "error_found" and rep.first_error_index == 1
    assert [s.status for s in rep.steps] == ["given", "error", "ok"]
    assert rep.diagnosis is not None and rep.diagnosis.error_type == "sign_error"
    assert rep.hint is not None and rep.hint.source == "llm" and rep.hint.level == 1
    assert rep.problem_text == "Solve 2x+3=7"
    assert len(fake.calls) == 1 and "2x=10" in fake.calls[0].prompt
    assert [m.role for m in rep.models] == ["text"] and rep.models[0].provider == "fake"
    assert set(rep.timings_ms) == {"verify", "hint"}
    # the step after the error is checked against the student's own wrong line
    assert rep.steps[2].detail.startswith("Follows from your step 2")
    assert not any(w.code == "hint_fallback_template" for w in rep.warnings)


async def test_want_hint_false_skips_the_text_model() -> None:
    fake = text_fake()
    rep = await check("2x+3=7", "2x=10", "x=5", want_hint=False)
    assert rep.status == "error_found" and rep.diagnosis is not None and rep.hint is None
    assert fake.calls == [] and rep.models == []


async def test_hint_level_3_shows_corrected_step() -> None:
    text_fake(default={"hint": "Moving a term across the equals sign changes its sign."})
    rep = await check("2x+3=7", "2x=10", "x=5", hint_level=3)
    assert rep.hint is not None and rep.hint.level == 3
    assert "2x=4" in rep.hint.text.replace(" ", "")


@pytest.mark.parametrize(
    ("texts", "code", "message_part"),
    [
        (("A train leaves at 3pm going 60 mph", "d=60t"), "unsupported_problem_type", "word problem"),
        (("sin(x)=1", "x=pi/2"), "unsupported_problem_type", "Trigonometry"),
        (("x+y=3, x-y=1", "x=2"), "unsupported_problem_type", "system"),
        (("2x+3=7",), "too_few_steps", "at least one more step"),
        ((), "too_few_steps", "at least one more step"),
        (("A bakery sells muffins for 2 dollars each",), "unsupported_problem_type", "word problem"),
    ],
)
async def test_cannot_verify_cases_return_steps(texts: tuple[str, ...], code: str, message_part: str) -> None:
    rep = await check(*texts)
    assert rep.status == "cannot_verify"
    assert rep.error is not None and rep.error.code == code and rep.error.user_action
    assert message_part in rep.error.message
    assert [s.raw for s in rep.steps] == list(texts)  # still editable
    if texts:
        assert rep.steps[0].status == "given"
        assert all(s.status == "unknown" for s in rep.steps[1:])


async def test_many_unparsable_lines_is_parse_failed_with_reasons() -> None:
    rep = await check("2x+3=7", "2x=??", "x=", "x=)(", "x=2")
    assert rep.status == "cannot_verify" and rep.error is not None and rep.error.code == "parse_failed"
    assert [s.status for s in rep.steps] == ["given", "unknown", "unknown", "unknown", "ok"]
    assert [s.parse_ok for s in rep.steps] == [True, False, False, False, True]
    assert all(s.detail for s in rep.steps[1:4])  # each unreadable line says why
    assert "ends with '='" in rep.steps[2].detail


async def test_many_out_of_scope_lines_is_unsupported() -> None:
    rep = await check("2x+3=7", "sin(x)=1", "cos(x)=2", "x=2")
    assert rep.status == "cannot_verify"
    assert rep.error is not None and rep.error.code == "unsupported_problem_type"


async def test_exactly_half_unknown_is_not_verified() -> None:
    rep = await check("2x+3=7", "2x=?", "x=2")
    assert rep.status == "cannot_verify" and rep.error is not None and rep.error.code == "parse_failed"
    assert rep.steps[2].status == "ok"


async def test_fewer_than_half_unknown_is_verified_with_warning() -> None:
    rep = await check("2x+3=7", "2x=?", "2x=4", "x=2")
    assert rep.status == "verified_correct"
    assert rep.steps[2].detail.startswith("Compared with step 1, because step 2 couldn't be checked.")
    assert any(w.code == "steps_not_checked" for w in rep.warnings)


# ---- anchoring -------------------------------------------------------------------------------


async def test_error_after_unknown_is_compared_with_last_good_step() -> None:
    text_fake()
    rep = await check("2x+3=7", "2x=", "2x=10", "x=5")
    assert rep.status == "error_found" and rep.first_error_index == 2
    assert [s.status for s in rep.steps] == ["given", "unknown", "error", "ok"]
    detail = rep.steps[2].detail
    assert detail.startswith("Compared with step 1, because step 2 couldn't be checked.")
    assert "the line above" not in detail and "step 1" in detail
    assert rep.diagnosis is not None and rep.diagnosis.error_type == "sign_error"  # diagnosed against step 0


async def test_further_slip_after_first_error_keeps_first_index() -> None:
    rep = await check("2x+3=7", "2x=10", "x=5", "x=6", want_hint=False)
    assert rep.status == "error_found" and rep.first_error_index == 1
    assert [s.status for s in rep.steps] == ["given", "error", "ok", "error"]
    assert rep.steps[2].detail == "Follows from your step 2, so that step's mistake carries through to here."
    assert rep.steps[3].detail.startswith("Another slip: this doesn't follow from your step 3 either.")
    assert "your step 3" in rep.steps[3].detail


async def test_unreadable_first_line_moves_the_start() -> None:
    rep = await check("", "2x+3=7", "2x=4", "x=2", "x=2")
    assert rep.steps[0].status == "given" and rep.steps[0].parse_ok is False
    assert rep.steps[0].detail == pipeline.READ_FAIL
    assert rep.steps[1].status == "unknown" and rep.steps[1].method == "no_previous_line"
    assert [s.status for s in rep.steps[2:]] == ["ok", "ok", "ok"]
    assert rep.status == "verified_correct"  # 1 of 4 pairs unknown


async def test_empty_line_keeps_bbox_and_plain_detail() -> None:
    box = BBox(x=0.1, y=0.4, w=0.5, h=0.08)
    rep = valid(await pipeline.verify_steps(
        [StepIn(text="3x-5=10"), StepIn(text="   ", bbox=box, confidence=0.0), StepIn(text="3x=15"),
         StepIn(text="x=5")], want_hint=False))
    s = rep.steps[1]
    assert s.status == "unknown" and s.detail == "I couldn't read this line." and s.bbox == box
    assert s.parse_ok is False and s.low_confidence is True
    # v2.1 (patch after the held-out run): an unread line on a photo page (machine-read lines present) is unchecked,
    # and a page with an unchecked step is no longer passed as correct (typed pages keep the warning-only behaviour)
    assert rep.status == "cannot_verify" and rep.error is not None and rep.error.code == "parse_failed"
    assert "step 2" in rep.error.message


# ---- confidence, warnings, limits ------------------------------------------------------------


async def test_low_confidence_is_flagged() -> None:
    rep = valid(await pipeline.verify_steps(
        [StepIn(text="2x+3=7", confidence=0.95), StepIn(text="2x=4", confidence=0.59),
         StepIn(text="x=2", confidence=0.6), StepIn(text="x=2")], want_hint=False))
    assert [s.low_confidence for s in rep.steps] == [False, True, False, False]
    assert [s.confidence for s in rep.steps] == [0.95, 0.59, 0.6, None]
    lows = [w for w in rep.warnings if w.code == "low_confidence_step"]
    assert [w.step_index for w in lows] == [1] and "step 2" in lows[0].message


async def test_max_steps_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_MAX_STEPS", "3")
    rep = await check("2x+3=7", "2x=4", "x=2", "x=2", "x=2")
    assert len(rep.steps) == 3 and rep.status == "verified_correct"
    assert any(w.code == "too_many_steps" for w in rep.warnings)


async def test_squaring_step_warns_about_extra_solutions() -> None:
    rep = await check(r"\sqrt{x+3}=x-3", "x+3=(x-3)^2", "x^2-7x+6=0", r"x=1 \text{ or } x=6")
    assert rep.steps[1].status == "ok" and rep.steps[1].relation == "gains_solutions"
    assert any(w.code == "may_add_solutions" and w.step_index == 1 for w in rep.warnings)


async def test_parser_assumption_is_reported() -> None:
    rep = await check("1/2x=3", "x=6", want_hint=False)
    assert any(w.code == "read_assumption" and w.step_index == 0 for w in rep.warnings)


@pytest.mark.parametrize(
    "texts",
    [
        ("9^9^9^9", "1"),
        ("x" * 600, "x"),
        ("__import__('os').system('ls')", "x=1"),
        (r"\frac{", "}"),
        ("2x+3=7", "2x=4", "", "", "", "x=2"),
        ("1/0", "2"),
        ("x=2", "x=2 or x=-2", "x^2=4"),
    ],
)
async def test_odd_input_never_raises(texts: tuple[str, ...]) -> None:
    rep = await check(*texts, want_hint=False)
    assert rep.status in {"verified_correct", "error_found", "cannot_verify"}
    assert len(rep.steps) == len(texts)
    if rep.status == "cannot_verify":
        assert rep.error is not None and rep.error.message


# ---- hint failures never lose the verification ---------------------------------------------


def _assert_error_kept(rep: Report) -> None:
    assert rep.status == "error_found" and rep.first_error_index == 1
    assert rep.diagnosis is not None and rep.hint is not None


@pytest.mark.parametrize(
    ("script", "reason"),
    [
        (ProviderError("model_unavailable", "down"), "model_unavailable"),
        (ProviderError("model_timeout", "slow"), "model_timeout"),
        ("%%% I cannot do that %%%", "bad_output"),
    ],
)
async def test_hint_provider_failures_fall_back_to_template(script: object, reason: str) -> None:
    text_fake(default=script)
    rep = await check("2x+3=7", "2x=10", "x=5")
    _assert_error_kept(rep)
    assert rep.hint is not None and rep.hint.source == "template"
    fallback = [w for w in rep.warnings if w.code == "hint_fallback_template"]
    assert len(fallback) == 1 and reason in fallback[0].message


async def test_leaking_hint_is_replaced() -> None:
    leak = "The answer is x = 2, so write x = 2."
    text_fake(default={"hint": leak})
    rep = await check("2x+3=7", "2x=10", "x=5")
    _assert_error_kept(rep)
    assert rep.hint is not None and rep.hint.source == "template"
    assert "x=2" not in rep.hint.text.replace(" ", "") and "2x=4" not in rep.hint.text.replace(" ", "")
    msg = next(w.message for w in rep.warnings if w.code == "hint_fallback_template")
    assert "(rejected:leak)" in msg and "x = 2" not in msg  # the rejected text is never echoed


async def test_slow_hint_times_out_and_keeps_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "0.3")
    text_fake(latency_s=30.0)
    t0 = time.perf_counter()
    rep = await check("2x+3=7", "2x=10", "x=5")
    assert time.perf_counter() - t0 < 5
    _assert_error_kept(rep)
    assert rep.hint is not None and rep.hint.source == "template"


async def test_hint_crash_is_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(**_: object) -> None:
        raise RuntimeError("hint module broke")

    monkeypatch.setattr(pipeline, "generate_hint_detailed", boom)
    rep = await check("2x+3=7", "2x=10", "x=5")
    _assert_error_kept(rep)
    assert rep.hint is not None and rep.hint.source == "template"
    assert any(w.code == "hint_fallback_template" for w in rep.warnings)


async def test_hint_that_hangs_past_its_own_cap_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "0.1")
    monkeypatch.setattr(pipeline, "HINT_GRACE_S", 0.2)

    async def hang(**_: object) -> None:
        await asyncio.sleep(60)

    monkeypatch.setattr(pipeline, "generate_hint_detailed", hang)
    t0 = time.perf_counter()
    rep = await check("2x+3=7", "2x=10", "x=5")
    assert time.perf_counter() - t0 < 3
    _assert_error_kept(rep)
    assert "timeout" in next(w.message for w in rep.warnings if w.code == "hint_fallback_template")


def test_hint_module_contract_used_by_pipeline() -> None:
    """The pipeline relies on generate_hint_detailed returning fallback_reason / attempts / latency_s."""
    outcome_fields = set(hint_mod.HintOutcome.__dataclass_fields__)
    assert {"hint", "attempts", "fallback_reason", "latency_s"} <= outcome_fields


# ---- lifecycle and speed ---------------------------------------------------------------------


async def test_startup_and_shutdown_hooks() -> None:
    await pipeline.shutdown()
    await pipeline.startup()
    t0 = time.perf_counter()
    rep = await check(r"\sqrt{2x+1}=3", "2x+1=9", "x=4", want_hint=False)
    assert time.perf_counter() - t0 < 3
    assert rep.status == "verified_correct"
    assert all(s.method != "timeout" for s in rep.steps)


async def test_ten_steps_under_three_seconds() -> None:
    texts = ["3(x-2)+4=2(x+1)+5", "3x-6+4=2x+2+5", "3x-2=2x+7", "3x-2x-2=7", "x-2=7", "x=7+2", "x=9",
             "x=9", "9=x", "x=9"]
    t0 = time.perf_counter()
    rep = await check(*texts, want_hint=False)
    elapsed = time.perf_counter() - t0
    assert rep.status == "verified_correct", [s.detail for s in rep.steps]
    assert elapsed < 3.0, elapsed


async def test_ten_steps_with_error_under_three_seconds() -> None:
    texts = ["x^2-5x+6=0", "(x-2)(x-3)=0", r"x=2 \text{ or } x=3", "x=2", "x=2", "x=2", "x=2", "x=2", "x=2",
             "x=2"]
    texts[1] = "(x-1)(x-6)=0"
    t0 = time.perf_counter()
    rep = await check(*texts, want_hint=False)
    assert time.perf_counter() - t0 < 3.0
    assert rep.status == "error_found" and rep.first_error_index == 1 and rep.diagnosis is not None
