"""generate_hint: LLM path, leak rejection + retry, fallbacks, level 3, limits (FakeProvider only)."""

from __future__ import annotations

import asyncio
import time

import pytest
from hintcases import diag, step

from stepcheck.hints import generate_hint, generate_hint_detailed
from stepcheck.hints import templates
from stepcheck.hints.hint import MAX_CHARS
from stepcheck.providers.base import ProviderError
from stepcheck.providers.fake import FakeProvider
from stepcheck.providers.registry import set_provider_override

PREV, NXT = step("2x+3=7"), step("2x=10")  # correct next step: 2x=4, final answer x=2
D = diag()
GOOD = "Look again at $2x=10$: what do you get when you take 3 away from 7?"

LEAKS = [
    "Nice try! It should be $2x = 4$.",  # LaTeX, verbatim
    "Close: the right side should give 2x = 4.",  # plain text
    "Check this: $4 = 2x$.",  # equivalent, sides swapped
    "Think of it as `2x - 4 = 0`.",  # equivalent, rewritten
    "Remember, \\(x = 2\\) at the end.",  # solved final value
    "So x equals 2 here.",  # final value in words
    "The answer is that the right side becomes smaller.",  # answer-giving phrase
    "You should end up with 4 on the right side.",  # the corrected side's value
    "Try $\\frac{8}{2} = x + 2$... wait, 7 - 3 = 4.",  # arithmetic statement revealing the result
]


async def _run(responses, level=1, diagnosis=D, prev=PREV, nxt=NXT, **kw):
    fake = FakeProvider(responses, **kw)
    out = await generate_hint_detailed(problem="Solve 2x+3=7", prev=prev, nxt=nxt,
                                       diagnosis=diagnosis, level=level, provider=fake)
    return out, fake


@pytest.mark.parametrize("level", [1, 2])
async def test_good_hint_is_kept(level):
    out, fake = await _run([{"hint": GOOD}], level=level)
    assert out.hint.source == "llm" and out.hint.text == GOOD
    assert out.hint.leak_check_passed and out.hint.level == level
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call.kwargs["json_schema"]["required"] == ["hint"] and call.kwargs["think"] is False


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("leak", LEAKS)
async def test_leaking_hint_rejected_and_replaced(leak, level):
    out, fake = await _run([{"hint": leak}, {"hint": leak}], level=level)
    assert out.hint.source == "template"
    assert out.hint.text == templates.render_template(D, PREV, NXT, level)
    assert out.hint.leak_check_passed
    assert "2x=4" not in out.hint.text.replace(" ", "")
    assert len(fake.calls) == 2, "must retry exactly once with a stricter instruction"
    assert "rejected" in fake.calls[1].prompt and "rejected" not in fake.calls[0].prompt
    assert [a.ok for a in out.attempts] == [False, False]
    assert out.fallback_reason.startswith("rejected:")


async def test_leak_then_good_retry_is_kept():
    out, fake = await _run([{"hint": LEAKS[0]}, {"hint": GOOD}])
    assert out.hint.source == "llm" and out.hint.text == GOOD
    assert [a.kind for a in out.attempts] == ["leak", "ok"]


async def test_corrected_step_never_sent_to_model():
    out, fake = await _run([{"hint": GOOD}], level=3)
    for call in fake.calls:
        assert "2x=4" not in call.prompt.replace(" ", "") and "2x=4" not in (call.system or "")


@pytest.mark.parametrize("bad", ["not json at all", '{"answer": "x"}', '{"hint": ""}', "[1, 2]"])
async def test_invalid_json_twice_falls_back(bad):
    out, fake = await _run([bad, bad])
    assert out.hint.source == "template" and len(fake.calls) == 2


async def test_invalid_json_then_good_is_kept():
    out, _ = await _run(["oops", {"hint": GOOD}])
    assert out.hint.source == "llm"


@pytest.mark.parametrize("exc", [
    ProviderError("model_unavailable", "down"),
    ProviderError("model_timeout", "slow"),
    RuntimeError("boom"),
    ConnectionError,
])
async def test_provider_errors_fall_back_without_retry(exc):
    out, fake = await _run([exc])
    assert out.hint.source == "template" and out.hint.leak_check_passed
    assert len(fake.calls) == 1
    assert out.fallback_reason.startswith("provider_error")


async def test_timeout_respects_budget(monkeypatch):
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "0.3")
    t0 = time.monotonic()
    out, _ = await _run([{"hint": GOOD}], latency_s=10)
    assert time.monotonic() - t0 < 1.5
    assert out.hint.source == "template"


class _IgnoresTimeout:
    """A misbehaving provider that ignores timeout_s; generate_hint must still return in time."""

    name, model = "slow", "slow"

    async def generate(self, prompt, **kw):
        await asyncio.sleep(10)


async def test_timeout_even_if_provider_ignores_it(monkeypatch):
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "0.3")
    t0 = time.monotonic()
    hint = await generate_hint(problem=None, prev=PREV, nxt=NXT, diagnosis=D, level=2,
                               provider=_IgnoresTimeout())
    assert time.monotonic() - t0 < 1.5
    assert hint.source == "template" and hint.level == 2


async def test_uses_registry_text_provider_when_none_given():
    fake = FakeProvider([{"hint": GOOD}])
    set_provider_override("text", fake)
    hint = await generate_hint(problem=None, prev=PREV, nxt=NXT, diagnosis=D)
    assert hint.source == "llm" and len(fake.calls) == 1


async def test_level3_appends_exact_corrected_step():
    sentence = "Re-check the subtraction you did on the right side."
    out, _ = await _run([{"hint": sentence}], level=3)
    assert out.hint.source == "llm" and out.hint.level == 3
    assert out.hint.text.startswith(sentence)
    assert "$2x=4$" in out.hint.text and "$2x=10$" in out.hint.text


async def test_level3_llm_may_not_write_math_itself():
    out, _ = await _run([{"hint": "It is 2x = 4."}, {"hint": "x = 2."}], level=3)
    assert out.hint.source == "template"
    assert out.hint.text == templates.render_template(D, PREV, NXT, 3)
    assert "$2x=4$" in out.hint.text


@pytest.mark.parametrize("source", ["llm", "template"])
async def test_level3_without_corrected_step_says_so(source):
    d = diag(corrected=None)
    responses = [{"hint": "Re-check the subtraction on the right side."}] if source == "llm" else [
        ProviderError("model_unavailable", "down")]
    out, _ = await _run(responses, level=3, diagnosis=d)
    assert out.hint.source == source
    assert templates.NO_CORRECTED in out.hint.text


async def test_long_hint_trimmed_to_two_sentences():
    text = ("Look at $2x=10$. Which number did you subtract? Check the right side. Then try again.")
    out, _ = await _run([{"hint": text}])
    assert out.hint.source == "llm"
    assert out.hint.text == "Look at $2x=10$. Which number did you subtract?"


async def test_overlong_hint_rejected():
    text = "Look carefully at the right side of your line " + "and think about it again " * 20 + "."
    out, fake = await _run([{"hint": text}, {"hint": text}])
    assert out.hint.source == "template" and len(fake.calls) == 2
    assert len(out.hint.text) <= 400


@pytest.mark.parametrize("bad", [
    "Your step looks correct, nice work!",  # contradicts the verified diagnosis
    "Did you distribute the brackets correctly in $2x=10$?",  # wrong kind of mistake
    "Try 5 instead and see what happens.",  # new math claim
])
async def test_inconsistent_or_new_math_rejected(bad):
    out, _ = await _run([{"hint": bad}, {"hint": bad}])
    assert out.hint.source == "template"


@pytest.mark.parametrize("level", [0, -3, 7, "2"])
async def test_level_is_clamped(level):
    out, _ = await _run([{"hint": GOOD}], level=level)
    assert 1 <= out.hint.level <= 3


async def test_never_raises_on_odd_inputs():
    from stepcheck.mathcore.types import ParsedStep

    weird = ParsedStep(raw="", normalized="", kind="unsupported")
    hint = await generate_hint(problem=None, prev=weird, nxt=weird,
                               diagnosis=diag("other", corrected="\\int x dx"), level=1,
                               provider=FakeProvider([{"hint": "Look at this line again carefully."}]))
    assert hint.text and hint.level == 1


async def test_default_registry_provider_down_gives_template():
    hint = await generate_hint(problem=None, prev=PREV, nxt=NXT, diagnosis=D, level=1)
    assert hint.source == "template" and hint.leak_check_passed
    assert len(hint.text) <= MAX_CHARS + 100


async def test_single_backslash_latex_in_json_is_repaired():
    """Regression from a live gemma4:12b reply: "\\times" inside JSON decoded as TAB + "imes"."""
    raw = ('{"hint": "When multiplying terms with the same base, like $x^3 \\times x^2$, '
           'what rule applies to the exponents?"}')
    d = diag("exponent_rule", "x^5", "Exponents multiplied instead of added",
             "When multiplying powers with the same base, the exponents are added.")
    out, _ = await _run([raw], level=3, diagnosis=d, prev=step("x^3 \\cdot x^2"), nxt=step("x^6"))
    assert out.hint.source == "llm", out.attempts
    assert "$x^3 \\times x^2$" in out.hint.text and "\t" not in out.hint.text
    assert out.hint.text.endswith("Compare it with your line $x^6$ to see what changed.")
