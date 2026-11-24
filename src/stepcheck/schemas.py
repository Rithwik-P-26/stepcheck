"""Wire/data contract shared by backend, frontend, eval harness. Owned by the lead: do not edit.

Step indexing: steps[0] is the *starting line* (the problem as the student wrote it) and always
has status "given". steps[i] for i >= 1 is checked against the nearest earlier step that parsed.
`first_error_index` is an index into `steps` (so it is always >= 1).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

ErrorCode = Literal[
    "image_unreadable",  # bytes are not a decodable image / corrupt
    "image_too_small",
    "image_too_blurry",
    "image_too_dark",
    "no_math_found",  # image decodes but no usable lines of math were found
    "unsupported_problem_type",  # outside the supported math scope (see SPEC.md)
    "too_few_steps",  # need the problem line + at least one more step
    "parse_failed",  # too many steps could not be parsed to verify anything
    "model_unavailable",  # LLM service down / model not pulled
    "model_timeout",
    "model_bad_output",  # LLM answered but not in the required shape, after retry
    "request_invalid",
    "internal_error",
]

StepStatus = Literal["given", "ok", "error", "unknown"]
# How a step relates to the step before it (for equations: solution-set relation).
Relation = Literal["equivalent", "gains_solutions", "loses_solutions", "different"]
ErrorType = Literal[
    "sign_error",
    "distribution_error",
    "arithmetic_error",
    "dropped_term",
    "combine_like_terms",
    "exponent_rule",
    "fraction_error",
    "one_side_only",  # did something to one side of an equation but not the other
    "factoring_error",
    "root_error",
    "inequality_direction",
    "other",
]
ReportStatus = Literal["verified_correct", "error_found", "cannot_verify", "unreadable"]


class BBox(BaseModel):
    """Normalized 0..1 coordinates relative to the *normalized* image the server returns."""

    x: float
    y: float
    w: float
    h: float


class AppError(BaseModel):
    code: ErrorCode
    message: str  # plain language, safe to show to a student
    recoverable: bool = True
    user_action: str = ""  # what the student can do next, e.g. "Retake the photo in better light"


class ImageQuality(BaseModel):
    blur_score: float  # edge sharpness = 100 / median stroke-edge width after lighting is flattened; higher = sharper
    brightness: float  # mean gray level 0..255
    contrast: float  # std of gray level
    width: int
    height: int
    ok: bool
    issues: list[ErrorCode] = Field(default_factory=list)


class ImageInfo(BaseModel):
    width: int
    height: int
    data_url: str  # downscaled JPEG, "data:image/jpeg;base64,..."
    quality: ImageQuality


class StepIn(BaseModel):
    text: str  # LaTeX-ish / unicode / ASCII math, one step
    bbox: Optional[BBox] = None
    confidence: Optional[float] = None  # transcription confidence 0..1 if known


class StepResult(BaseModel):
    index: int
    raw: str  # exactly what came in (transcription or typed)
    latex: str  # canonical LaTeX for display (from the parsed form; falls back to raw)
    status: StepStatus
    relation: Optional[Relation] = None
    method: str = ""  # how it was decided: "symbolic", "numeric_sampling", "solution_set", ...
    detail: str = ""  # one plain sentence, e.g. "Same value for every x tested"
    parse_ok: bool = True
    bbox: Optional[BBox] = None
    confidence: Optional[float] = None
    low_confidence: bool = False  # transcription was shaky: UI should invite the student to check it


class ErrorDiagnosis(BaseModel):
    error_type: ErrorType
    title: str  # short, e.g. "Sign error when moving a term"
    explanation: str  # 1-2 plain sentences about what went wrong (does not give the answer)
    corrected_step_latex: Optional[str] = None  # what this step should have been, if derivable
    confidence: float = 0.5


class Hint(BaseModel):
    text: str
    level: int = 1  # 1 = where to look, 2 = which rule/idea, 3 = shows the corrected step
    source: Literal["llm", "template"]
    leak_check_passed: bool = True  # levels 1-2 must not contain the corrected step / final answer


class ReportWarning(BaseModel):
    code: str  # free-form short slug, e.g. "low_confidence_step", "hint_fallback_template"
    message: str
    step_index: Optional[int] = None


class ModelInfo(BaseModel):
    role: Literal["vision", "text"]
    provider: str
    model: str
    latency_s: float


class Report(BaseModel):
    status: ReportStatus
    steps: list[StepResult] = Field(default_factory=list)
    first_error_index: Optional[int] = None
    diagnosis: Optional[ErrorDiagnosis] = None
    hint: Optional[Hint] = None
    problem_text: Optional[str] = None
    warnings: list[ReportWarning] = Field(default_factory=list)
    error: Optional[AppError] = None  # set when status is cannot_verify / unreadable
    image: Optional[ImageInfo] = None  # only for photo analysis
    models: list[ModelInfo] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


# ---- HTTP request bodies -------------------------------------------------------------------


class StepsRequest(BaseModel):
    steps: list[StepIn]
    problem: Optional[str] = None  # optional human-readable problem statement
    hint_level: int = 1  # 1..3
    want_hint: bool = True


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    mock: bool = False
    providers: dict[str, dict] = Field(default_factory=dict)  # role -> {available, model, detail}
