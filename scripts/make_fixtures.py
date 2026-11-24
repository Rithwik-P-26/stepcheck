"""Generate mock Report fixtures (schema-valid) + a sample 'notebook' image for UI development.

Run: uv run python scripts/make_fixtures.py
Writes tests/fixtures/report_{error_photo,correct_typed,cannot_verify_word_problem,unreadable_blurry}.json
and tests/fixtures/sample_homework.jpg
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from stepcheck.schemas import (
    AppError, BBox, ErrorDiagnosis, Hint, ImageInfo, ImageQuality, ModelInfo, Report, ReportWarning,
    StepResult,
)

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 900, 700
LINES = ["2(x+3)=14", "2x+3=14", "2x=11", "x=11/2"]  # error at index 1: forgot to distribute to 3
LATEX = ["2(x+3)=14", "2x+3=14", "2x=11", "x=\\frac{11}{2}"]


def make_image() -> tuple[bytes, list[BBox]]:
    img = Image.new("RGB", (W, H), (250, 247, 238))
    d = ImageDraw.Draw(img)
    for y in range(90, H, 60):  # ruled lines
        d.line([(0, y), (W, y)], fill=(190, 205, 230), width=2)
    d.line([(110, 0), (110, H)], fill=(235, 150, 150), width=2)
    try:
        font = ImageFont.load_default(size=44)
    except TypeError:
        font = ImageFont.load_default()
    boxes: list[BBox] = []
    y = 105
    for text in LINES:
        d.text((150, y), text, fill=(30, 40, 90), font=font)
        l, t, r, b = d.textbbox((150, y), text, font=font)
        pad = 10
        boxes.append(BBox(x=(l - pad) / W, y=(t - pad) / H, w=(r - l + 2 * pad) / W, h=(b - t + 2 * pad) / H))
        y += 120
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue(), boxes


def data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def main() -> None:
    jpeg, boxes = make_image()
    (OUT / "sample_homework.jpg").write_bytes(jpeg)
    quality = ImageQuality(blur_score=412.0, brightness=221.0, contrast=48.0, width=W, height=H, ok=True)
    info = ImageInfo(width=W, height=H, data_url=data_url(jpeg), quality=quality)
    models = [ModelInfo(role="vision", provider="ollama", model="gemma4:12b", latency_s=9.4),
              ModelInfo(role="text", provider="ollama", model="gemma4:12b", latency_s=2.1)]

    steps = [
        StepResult(index=0, raw=LINES[0], latex=LATEX[0], status="given", bbox=boxes[0], confidence=0.97),
        StepResult(index=1, raw=LINES[1], latex=LATEX[1], status="error", relation="different",
                   method="symbolic", detail="Not the same equation: x = 4 solves the line above, but x = 5.5 solves this one.",
                   bbox=boxes[1], confidence=0.93),
        StepResult(index=2, raw=LINES[2], latex=LATEX[2], status="ok", relation="equivalent", method="solution_set",
                   detail="Follows from step 2 (same solution).", bbox=boxes[2], confidence=0.9),
        StepResult(index=3, raw=LINES[3], latex=LATEX[3], status="ok", relation="equivalent", method="solution_set",
                   detail="Follows from step 3 (same solution).", bbox=boxes[3], confidence=0.55, low_confidence=True),
    ]
    error_photo = Report(
        status="error_found", steps=steps, first_error_index=1, problem_text="2(x+3)=14",
        diagnosis=ErrorDiagnosis(error_type="distribution_error", title="The 2 wasn't multiplied into every term",
                                 explanation="In 2(x+3), the 2 has to multiply both x and 3.",
                                 corrected_step_latex="2x+6=14", confidence=0.86),
        hint=Hint(text="Look at how 2(x+3) turned into 2x+3. What happened to the 3?", level=1, source="llm"),
        warnings=[ReportWarning(code="low_confidence_step", message="I wasn't sure I read the last line correctly.", step_index=3)],
        image=info, models=models, timings_ms={"preprocess": 41.0, "segment": 63.0, "transcribe": 9400.0, "verify": 38.0, "hint": 2100.0},
    )
    (OUT / "report_error_photo.json").write_text(error_photo.model_dump_json(indent=2))

    typed_lines = [("3x-5=10", "3x-5=10"), ("3x=15", "3x=15"), ("x=5", "x=5")]
    correct = Report(
        status="verified_correct",
        steps=[StepResult(index=i, raw=r, latex=l, status="given" if i == 0 else "ok", relation=None if i == 0 else "equivalent",
                          method="" if i == 0 else "solution_set", detail="" if i == 0 else f"Follows from step {i} (same solution).")
               for i, (r, l) in enumerate(typed_lines)],
        problem_text="3x-5=10", timings_ms={"verify": 22.0},
    )
    (OUT / "report_correct_typed.json").write_text(correct.model_dump_json(indent=2))

    cannot = Report(
        status="cannot_verify",
        steps=[StepResult(index=0, raw="A train leaves at 3pm going 60 mph...", latex="", status="given", parse_ok=False),
               StepResult(index=1, raw="d = 60 * t", latex="d=60t", status="unknown", detail="Skipped: the line above is words, not math.")],
        error=AppError(code="unsupported_problem_type",
                       message="This looks like a word problem. StepCheck can only check steps written as algebra.",
                       recoverable=True, user_action="Write out the equation you set up, then check the steps from there."),
        image=info, models=models[:1], timings_ms={"transcribe": 8000.0},
    )
    (OUT / "report_cannot_verify_word_problem.json").write_text(cannot.model_dump_json(indent=2))

    blurry_q = ImageQuality(blur_score=7.2, brightness=120.0, contrast=22.0, width=W, height=H, ok=False, issues=["image_too_blurry"])
    unreadable = Report(
        status="unreadable",
        error=AppError(code="image_too_blurry", message="The photo is too blurry to read the handwriting.",
                       recoverable=True, user_action="Hold the phone steady, tap to focus, and retake the photo."),
        image=ImageInfo(width=W, height=H, data_url=data_url(jpeg), quality=blurry_q), timings_ms={"preprocess": 38.0},
    )
    (OUT / "report_unreadable_blurry.json").write_text(unreadable.model_dump_json(indent=2))
    print("wrote fixtures to", OUT)


if __name__ == "__main__":
    main()
