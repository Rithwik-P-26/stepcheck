"""transcribe_lines / transcribe_full_image behaviour with the scripted FakeProvider."""

from __future__ import annotations

import asyncio
import base64
import io
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from stepcheck.errors import StepCheckError
from stepcheck.providers.base import ProviderError
from stepcheck.providers.fake import FakeProvider
from stepcheck.providers.registry import set_provider_override
from stepcheck.transcribe import prompts
from stepcheck.transcribe import transcribe as tr
from stepcheck.transcribe.confidence import CERTAIN, FULL_IMAGE_CAP, PARSE_FAIL_CAP, UNCERTAIN
from stepcheck.transcribe.transcribe import transcribe_full_image, transcribe_lines


def reply(latex: str, is_math: bool = True, uncertain: bool = False) -> dict:
    return {"latex": latex, "is_math": is_math, "uncertain": uncertain}


def unavailable() -> ProviderError:
    return ProviderError("model_unavailable", "The AI model isn't running on this computer.")


async def test_reads_lines_in_order_with_bboxes(make_crop) -> None:
    crops = [make_crop(0), make_crop(1), make_crop(2)]
    fake = FakeProvider([reply("2(x+3)=14"), reply("$2x+3=14$"), reply("2x=11")])
    lines = await transcribe_lines(crops, fake)
    assert [line.text for line in lines] == ["2(x+3)=14", "2x+3=14", "2x=11"]
    assert [line.index for line in lines] == [0, 1, 2]
    assert [line.bbox for line in lines] == [c.bbox for c in crops]
    assert all(line.is_math and line.confidence == CERTAIN for line in lines)
    assert "delimiters" in lines[1].notes


async def test_one_image_per_call_sequential_json_temperature_zero(make_crop) -> None:
    fake = FakeProvider(default=reply("x=1"))
    await transcribe_lines([make_crop(0), make_crop(1)], fake)
    assert len(fake.calls) == 2
    for call in fake.calls:
        assert call.n_images == 1
        assert call.kwargs["json_schema"] == prompts.LINE_SCHEMA
        assert call.kwargs["temperature"] == 0.0
        assert call.kwargs["think"] is False
        assert call.kwargs["timeout_s"] and call.kwargs["timeout_s"] > 0
        assert "Never correct" in (call.system or "")


async def test_autocorrection_guard_prompt_keeps_mistakes(make_crop) -> None:
    # The model is told to copy mistakes; the post-processing must never "fix" them either.
    fake = FakeProvider([reply("2(x+3)=14"), reply("2x+3=14")])
    lines = await transcribe_lines([make_crop(0), make_crop(1)], fake)
    assert lines[1].text == "2x+3=14"
    # Each line is read on its own: the previous line is never sent as context.
    assert "2(x+3)" not in fake.calls[1].prompt


async def test_garbage_json_retries_then_succeeds(make_crop) -> None:
    fake = FakeProvider(["not json at all", reply("x=3")])
    lines = await transcribe_lines([make_crop(0)], fake)
    assert lines[0].text == "x=3"
    assert len(fake.calls) == 2
    assert "could not be used" in fake.calls[1].prompt


async def test_garbage_json_twice_gives_failure_line_and_continues(make_crop) -> None:
    fake = FakeProvider(["garbage", "{still not json", reply("x=4")])
    lines = await transcribe_lines([make_crop(0), make_crop(1)], fake)
    assert lines[0].text == ""
    assert lines[0].confidence == 0.0
    assert lines[0].is_math is False
    assert lines[0].notes.startswith("transcription failed: model_bad_output")
    assert lines[0].bbox is not None
    assert lines[1].text == "x=4"


async def test_partial_failure_preserved(make_crop) -> None:
    fake = FakeProvider([reply("x+1=2"), ProviderError("model_bad_output", "bad"),
                         ProviderError("model_bad_output", "bad"), reply("x=1")])
    lines = await transcribe_lines([make_crop(0), make_crop(1), make_crop(2)], fake)
    assert [line.text for line in lines] == ["x+1=2", "", "x=1"]
    assert "transcription failed" in lines[1].notes


async def test_unavailable_on_first_call_is_raised(make_crop) -> None:
    fake = FakeProvider([unavailable()])
    with pytest.raises(StepCheckError) as info:
        await transcribe_lines([make_crop(0), make_crop(1)], fake)
    assert info.value.code == "model_unavailable"
    assert len(fake.calls) == 1  # no retry against a model that is not there


async def test_unavailable_first_call_after_blank_crop_is_still_raised(make_crop) -> None:
    fake = FakeProvider([unavailable()])
    with pytest.raises(StepCheckError):
        await transcribe_lines([make_crop(0, ink_ratio=0.0), make_crop(1)], fake)


async def test_unavailable_later_keeps_earlier_lines_and_stops_calling(make_crop) -> None:
    fake = FakeProvider([reply("x+1=2"), unavailable()])
    lines = await transcribe_lines([make_crop(0), make_crop(1), make_crop(2)], fake)
    assert lines[0].text == "x+1=2"
    assert all("model_unavailable" in line.notes for line in lines[1:])
    assert len(fake.calls) == 2


async def test_timeout_then_retry_success(make_crop) -> None:
    fake = FakeProvider([ProviderError("model_timeout", "slow"), reply("x=5")])
    lines = await transcribe_lines([make_crop(0)], fake)
    assert lines[0].text == "x=5"


async def test_repeated_timeouts_stop_further_calls(make_crop, monkeypatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "0.05")
    fake = FakeProvider(default=reply("x=1"), latency_s=1.0)
    lines = await transcribe_lines([make_crop(i) for i in range(4)], fake)
    assert all(line.text == "" and line.confidence == 0.0 for line in lines)
    assert "model_timeout" in lines[0].notes
    assert "repeated model timeouts" in lines[3].notes
    assert len(fake.calls) == 2 * (1 + tr.LINE_RETRIES)


async def test_hard_timeout_when_provider_ignores_its_timeout(make_crop, monkeypatch) -> None:
    monkeypatch.setattr(tr, "_GRACE_S", 0.01)
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "0.05")

    async def hang(prompt, images):
        await asyncio.sleep(5)
        return reply("x=1")

    fake = FakeProvider([hang, hang, reply("x=2")])
    lines = await transcribe_lines([make_crop(0), make_crop(1)], fake)
    assert lines[0].notes.startswith("transcription failed: model_timeout")
    assert lines[1].text == "x=2"


async def test_blank_crops_are_skipped_without_a_call(make_crop) -> None:
    fake = FakeProvider([reply("x=1")])
    lines = await transcribe_lines([make_crop(0, ink_ratio=0.0005), make_crop(1)], fake)
    assert len(fake.calls) == 1
    assert lines[0].text == "" and lines[0].confidence == 0.0 and not lines[0].is_math
    assert lines[0].notes.startswith("skipped")
    assert lines[1].text == "x=1"


async def test_is_math_false_and_prose_filtering(make_crop) -> None:
    fake = FakeProvider([
        reply("Solve for x", is_math=False),
        reply("Homework due Monday", is_math=True),  # model mislabels prose as math
        reply("3", is_math=False),  # page number: model's verdict is kept
        reply("x = 2", is_math=True),
        reply("x=2 \\text{ or } x=3", is_math=False),  # seen live: "or" made the model say non-math
        reply("Name: Sam Date: 3/4", is_math=False),
        reply("2)", is_math=True),  # seen on dev: problem number marked as math
        reply("59", is_math=True),  # a bare number can be a final answer
    ])
    lines = await transcribe_lines([make_crop(i) for i in range(8)], fake)
    assert [line.is_math for line in lines] == [False, False, False, True, True, False, False, True]
    assert "problem label" in lines[6].notes
    assert "words" in lines[1].notes
    assert "treated as math" in lines[4].notes


async def test_confidence_rules(make_crop) -> None:
    fake = FakeProvider([
        reply("2x=4"),
        reply("2x=4", uncertain=True),
        reply("2x=UNPARSABLE"),
        reply("x=2 ∀ y"),
        reply(""),
    ])
    lines = await transcribe_lines([make_crop(i) for i in range(5)], fake)
    certain, unsure, unparsable, odd, empty = lines
    assert certain.confidence == CERTAIN
    assert unsure.confidence == UNCERTAIN and "unsure" in unsure.notes
    assert unparsable.confidence <= PARSE_FAIL_CAP and "parser" in unparsable.notes
    assert odd.confidence < 0.6 and "unusual symbols" in odd.notes
    assert empty.confidence == 0.0 and not empty.is_math
    assert all(0.0 <= line.confidence <= 1.0 for line in lines)


async def test_real_parser_integration_if_available(make_crop, monkeypatch) -> None:
    pytest.importorskip("stepcheck.mathcore.parse")
    monkeypatch.undo()  # drop the deterministic stand-in: use the real parser
    fake = FakeProvider([reply("2x+3=14"), reply("2x+=)("), reply("S-2x>9"), reply("x>>-2")])
    good, bad, lookalike, doubled = await transcribe_lines([make_crop(i) for i in range(4)], fake)
    assert good.confidence == CERTAIN
    assert bad.confidence <= PARSE_FAIL_CAP
    assert lookalike.confidence < 0.6 and "uppercase_variable" in lookalike.notes  # 5 misread as S
    assert doubled.confidence <= PARSE_FAIL_CAP


async def test_uses_registry_provider_when_none_given(make_crop) -> None:
    fake = FakeProvider([reply("x=7")])
    set_provider_override("vision", fake)
    try:
        lines = await transcribe_lines([make_crop(0)])
    finally:
        set_provider_override("vision", None)
    assert lines[0].text == "x=7"


async def test_empty_crop_list_makes_no_calls() -> None:
    fake = FakeProvider([])
    assert await transcribe_lines([], fake) == []
    assert fake.calls == []


@dataclass
class FakeImage:
    """Duck-typed stand-in for stepcheck.vision.preprocess.LoadedImage."""

    array: np.ndarray
    width: int = 40
    height: int = 30
    original_bytes: int = 0

    def to_jpeg_data_url(self, quality: int = 85) -> str:
        buf = io.BytesIO()
        Image.fromarray(self.array[:, :, ::-1]).save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def page() -> FakeImage:
    return FakeImage(np.full((30, 40, 3), 255, dtype=np.uint8))


async def test_full_image_path(page) -> None:
    fake = FakeProvider([{"lines": [
        {"latex": "Solve for x", "is_math": False},
        {"latex": "$2(x+3)=14$", "is_math": True},
        {"latex": "2x+3=14 \\\\ 2x=11", "is_math": True},  # two lines in one entry: split
        {"latex": "  ", "is_math": True},  # blank entry: dropped
    ]}])
    lines = await transcribe_full_image(page, fake)
    assert [line.text for line in lines] == ["Solve for x", "2(x+3)=14", "2x+3=14", "2x=11"]
    assert [line.index for line in lines] == [0, 1, 2, 3]
    assert [line.is_math for line in lines] == [False, True, True, True]
    assert all(line.bbox is None for line in lines)
    assert all(line.confidence <= FULL_IMAGE_CAP for line in lines)
    call = fake.calls[0]
    assert call.n_images == 1 and call.images[0][:2] == b"\xff\xd8"  # JPEG
    assert call.kwargs["json_schema"] == prompts.FULL_SCHEMA


async def test_full_image_retry_then_error(page) -> None:
    fake = FakeProvider(["nope", '{"wrong": 1}'])
    with pytest.raises(StepCheckError) as info:
        await transcribe_full_image(page, fake)
    assert info.value.code == "model_bad_output"
    assert len(fake.calls) == 2


async def test_full_image_unavailable_raises_immediately(page) -> None:
    fake = FakeProvider([unavailable()])
    with pytest.raises(StepCheckError) as info:
        await transcribe_full_image(page, fake)
    assert info.value.code == "model_unavailable"
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    ("raw_reply", "expected"),
    [
        ('{"latex": "3 \\times 4", "is_math": true, "uncertain": false}', "3 \\times 4"),
        ('{"latex": "x=\\frac{11}{2}", "is_math": true, "uncertain": false}', "x=\\frac{11}{2}"),
        ('{"latex": "x \\neq 2", "is_math": true, "uncertain": false}', "x \\neq 2"),
        ('{"latex": "\\sqrt{x+4}=3", "is_math": true, "uncertain": false}', "\\sqrt{x+4}=3"),
        ('{"latex": "x^{3} \\text{.} x^{2}", "is_math": true, "uncertain": false}', "x^{3} \\cdot x^{2}"),
        ('{"latex": "3 \\\\times 4", "is_math": true, "uncertain": false}', "3 \\times 4"),  # correctly escaped
    ],
)
async def test_single_backslash_latex_in_json_survives(make_crop, raw_reply: str, expected: str) -> None:
    # Regression: models write LaTeX with ONE backslash inside JSON; "\t" in "\times" must not become a TAB.
    fake = FakeProvider([raw_reply])
    [line] = await transcribe_lines([make_crop(0)], fake)
    assert line.text == expected
    assert len(fake.calls) == 1  # no retry needed


async def test_page_check_flags_letter_seen_on_no_other_line(make_crop) -> None:
    fake = FakeProvider([reply("5-2x>9"), reply("S-2x>9"), reply("-2x>4"), reply("x<-2")])
    lines = await transcribe_lines([make_crop(i) for i in range(4)], fake)
    assert lines[1].confidence < 0.6 and "letter S" in lines[1].notes
    assert [line.confidence for line in lines if line.index != 1] == [CERTAIN] * 3


async def test_page_check_ignores_words_in_text_and_short_pages(make_crop) -> None:
    fake = FakeProvider([reply("x^{2}+2x-35=0"), reply("(x+7)(x-5)=0"), reply("x=5 \\text{ or } x=-7"),
                         reply("y=2"), reply("y+1=3")])
    lines = await transcribe_lines([make_crop(i) for i in range(3)], fake)
    assert all(line.confidence == CERTAIN for line in lines)
    short = await transcribe_lines([make_crop(0), make_crop(1)], fake)  # 2 lines: not checked
    assert all(line.confidence == CERTAIN for line in short)
    # Arithmetic page with one stray letter: a misread digit (seen on dev: 59 read as 5q).
    fake.add(reply("9+2 \\cdot 25"), reply("9+50"), reply("5q"))
    arithmetic = await transcribe_lines([make_crop(i) for i in range(3)], fake)
    assert [line.confidence < 0.6 for line in arithmetic] == [False, False, True]
