"""Alignment rule: transcribed lines -> ground-truth steps (evals/harness/align.py)."""

from __future__ import annotations

from evals.harness.align import align_lines, align_to_steps, map_pred_index, similarity

GOLD = ["3(x-2)=12", "3x-6=12", "3x=18", "x=6"]


def test_identical_lines_map_one_to_one() -> None:
    al = align_lines(list(GOLD), GOLD)
    assert al.pairs == {0: 0, 1: 1, 2: 2, 3: 3}
    assert (al.extra, al.missing, al.positional) == ([], [], set())
    assert [map_pred_index(al, i) for i in range(4)] == [0, 1, 2, 3]


def test_formatting_differences_do_not_matter() -> None:
    pred = ["$3(x - 2) = 12$", "3x - 6 = 12", "3x=18", "X = 6"]
    assert align_lines(pred, GOLD).pairs == {0: 0, 1: 1, 2: 2, 3: 3}
    assert similarity("x = 6", "x=6") == 1.0


def test_header_line_is_extra_and_a_flag_on_it_is_misplaced() -> None:
    pred = ["Homework 3", *GOLD]
    al = align_lines(pred, GOLD)
    assert al.pairs == {1: 0, 2: 1, 3: 2, 4: 3}
    assert al.extra == [0]
    assert map_pred_index(al, 3) == 2  # flag on transcribed line 3 = ground-truth step 2
    assert map_pred_index(al, 0) is None  # header: misplaced


def test_misread_line_is_paired_by_gap_filling() -> None:
    pred = ["3(x-2)=12", "#@!&", "3x=18", "x=6"]
    al = align_lines(pred, GOLD)
    assert al.pairs[1] == 1
    assert al.positional == {1}
    assert map_pred_index(al, 1) == 1


def test_step_split_over_two_lines_maps_to_the_step_above() -> None:
    pred = ["3(x-2)=12", "3x-6", "=12", "3x=18", "x=6"]
    al = align_lines(pred, GOLD)
    assert al.extra == [2]
    assert map_pred_index(al, 2) == 1  # continuation of step 1


def test_missing_line_is_reported() -> None:
    pred = ["3(x-2)=12", "3x=18", "x=6"]
    al = align_lines(pred, GOLD)
    assert al.missing == [1]
    assert map_pred_index(al, 1) == 2


def test_nothing_similar_but_equal_counts_falls_back_to_position() -> None:
    al = align_lines(["aaaa", "bbbb"], ["1+1", "2"])
    assert al.pairs == {0: 0, 1: 1}
    assert al.positional == {0, 1}


def test_leading_gap_pairs_bottom_up_so_headers_stay_extra() -> None:
    pred = ["Name: Sam", "##garbled##", "3x-6=12", "3x=18", "x=6"]
    al = align_lines(pred, GOLD)
    assert al.pairs[1] == 0  # garbled line paired with step 0 (bottom-up)
    assert 0 in al.extra  # header unmatched
    assert map_pred_index(al, 0) is None


def test_empty_inputs() -> None:
    al = align_lines([], GOLD)
    assert al.pairs == {} and al.missing == [0, 1, 2, 3]
    assert map_pred_index(al, 0) is None


def test_page_lines_route_header_flags_to_no_step() -> None:
    page = ["Name: Sam", "Solve for x:", *GOLD]
    kinds = ["header", "header"] + ["math"] * len(GOLD)
    pred = ["Name Sam", "Solve for x", *GOLD]
    al = align_to_steps(pred, GOLD, page, kinds)
    assert al.pairs == {2: 0, 3: 1, 4: 2, 5: 3}
    assert al.non_step == {0, 1}
    assert map_pred_index(al, 1) is None  # flag on the instruction line: misplaced
    assert map_pred_index(al, 4) == 2


def test_unmatched_line_right_below_a_header_maps_to_no_step() -> None:
    page = ["Q3.", *GOLD]
    kinds = ["header"] + ["math"] * len(GOLD)
    pred = ["Q3.", "~~~~~~~~~~~~~~~~~~~~", *GOLD]
    al = align_to_steps(pred, GOLD, page, kinds)
    assert 1 in al.extra and al.non_step == {0}
    assert map_pred_index(al, 1) is None


def test_inconsistent_page_lines_fall_back_to_steps() -> None:
    al = align_to_steps(list(GOLD), GOLD, ["only one line"], ["math", "math"])
    assert al.pairs == {0: 0, 1: 1, 2: 2, 3: 3}
