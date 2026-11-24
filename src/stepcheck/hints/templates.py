"""Hand-written hint templates for every ErrorType x level (the safe fallback).

Level 1 = where to look (no rule named), level 2 = which idea to re-check (no result),
level 3 = the corrected step itself, taken verbatim from the verified diagnosis.
Templates only ever quote the student's own lines, so they cannot leak the corrected step.
Inline math is wrapped in ``$...$`` for KaTeX.
"""

from __future__ import annotations

import re
from typing import Optional

from stepcheck.mathcore.types import ParsedStep
from stepcheck.schemas import ErrorDiagnosis

# error_type -> (level 1, level 2 idea sentence, level 2 follow-up question)
TEMPLATES: dict[str, tuple[str, str, str]] = {
    "sign_error": (
        "Look closely at the signs in {step}. Compare each term with the matching term in {prev}: "
        "did a plus or minus change along the way?",
        "Re-check the sign rule: a term that moves to the other side changes sign, and a minus in "
        "front of brackets changes the sign of every term inside.",
        "Which term in {step} broke that rule?",
    ),
    "distribution_error": (
        "Look at the brackets you expanded on the way to {step}. Did every term inside get its share?",
        "Re-check the distributive law: the factor in front of the brackets multiplies every term "
        "inside, not just the first one.",
        "Try applying it term by term to {prev}.",
    ),
    "arithmetic_error": (
        "One calculation on the way to {step} is off. Redo the arithmetic from {prev} slowly, one "
        "operation at a time.",
        "Your method is fine here; the slip is in the arithmetic itself.",
        "Recompute each number in {step} from {prev} and compare.",
    ),
    "dropped_term": (
        "Count the terms in {prev} and in {step}. Has something gone missing along the way?",
        "Every term has to be carried along unless it really cancels or you move it on purpose.",
        "Find the term from {prev} that is not in {step} and decide where it should go.",
    ),
    "combine_like_terms": (
        "Look at where you combined terms in {step}. Were the terms you put together really alike?",
        "Only like terms can be combined: the same variable raised to the same power.",
        "Group the like terms in {prev} first, then add their coefficients.",
    ),
    "exponent_rule": (
        "Check the powers in {step} and compare them with the powers in {prev}.",
        "Re-check the exponent rules: multiplying powers of the same base adds the exponents, a "
        "power of a power multiplies them, and a power of a sum is not the sum of the powers.",
        "Which of these rules fits the move from {prev} to {step}?",
    ),
    "fraction_error": (
        "Look at the fractions in {step}. Compare the numerators and denominators with {prev}.",
        "Re-check the fraction rule: adding or subtracting fractions needs a common denominator, and "
        "anything you do to a fraction must keep its value the same.",
        "Which part of {step} breaks that?",
    ),
    "one_side_only": (
        "Compare the left side and the right side of {step} with {prev}. Did both sides change in "
        "the same way?",
        "An equation stays balanced only if you do exactly the same thing to both sides.",
        "Which operation did you apply to just one side going from {prev} to {step}?",
    ),
    "factoring_error": (
        "Look at the factored form in {step}. Try multiplying it back out and compare with {prev}.",
        "Re-check the factoring: the factors must multiply back to exactly the original expression, "
        "including the middle term and the signs.",
        "Do the numbers you chose multiply and add to the right values?",
    ),
    "root_error": (
        "Look at the step where a root is taken in {step}, and compare it with {prev}.",
        "Re-check the root rule: the square root of a sum is not the sum of the square roots, and "
        "taking a square root of both sides gives a positive and a negative answer.",
        "Which of these applies to {step}?",
    ),
    "inequality_direction": (
        "Look at the inequality sign in {step}. Compare its direction with the one in {prev}.",
        "Re-check the inequality rule: multiplying or dividing both sides by a negative number flips "
        "the inequality sign.",
        "Did that happen in this step?",
    ),
    "other": (
        "Something changes between {prev} and {step} that makes the two lines disagree. Go through "
        "the step one operation at a time.",
        "What went wrong: {title}.",
        "Try plugging a simple number into {prev} and into {step}; if the results differ, find the "
        "operation that changed the value.",
    ),
}

GENERIC_L1 = "Take another careful look at this line and compare it with the line before it."
GENERIC_L2 = ("Try plugging a simple number into the line before and into this line; if the results "
              "differ, look for the operation that changed the value.")
NO_CORRECTED = "I can't show the corrected step for this one, so try the idea above and check again."


def math_inline(text: str) -> str:
    """Wrap a student's line for display; '' if there is nothing usable."""
    s = re.sub(r"\s+", " ", (text or "").replace("$", "")).strip()
    return f"${s}$" if s else ""


def _line(step: Optional[ParsedStep], fallback: str) -> str:
    if step is None:
        return fallback
    return math_inline(step.raw) or math_inline(step.latex) or fallback


def _title(diagnosis: ErrorDiagnosis) -> str:
    t = (diagnosis.title or "").strip().rstrip(".")
    return (t[0].lower() + t[1:]) if t else "this step changes the value of the line"


def render_template(diagnosis: ErrorDiagnosis, prev: Optional[ParsedStep], nxt: Optional[ParsedStep],
                    level: int) -> str:
    """Render the template for (error_type, level). Level 3 shows the corrected step if known."""
    l1, idea, question = TEMPLATES.get(diagnosis.error_type, TEMPLATES["other"])
    fields = {"step": _line(nxt, "this line"), "prev": _line(prev, "the line before"),
              "title": _title(diagnosis)}
    if level <= 1:
        return l1.format(**fields)
    if level == 2:
        return f"{idea} {question}".format(**fields)
    corrected = math_inline(diagnosis.corrected_step_latex or "")
    if not corrected:
        return f"{idea} {question} {NO_CORRECTED}".format(**fields)
    return idea.format(**fields) + " " + corrected_sentence(corrected, _line(nxt, ""))


def corrected_sentence(corrected_inline: str, step_inline: str) -> str:
    """The level-3 reveal: exactly the verified corrected step, never an LLM rewrite."""
    yours = f"your line {step_inline}" if step_inline else "your line"
    return f"Here is how this step should look: {corrected_inline}. Compare it with {yours} to see what changed."
