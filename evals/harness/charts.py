"""PNG charts for REPORT.md (matplotlib, Agg). Every chart also writes its data as CSV next to it.

Style follows the project's dataviz rules: one opaque light chart surface (readable on light and
dark pages), recessive hairline grid, thin bars with a surface gap, sorted bars, accuracy axes from
0 to 100%, 95% CI whiskers, direct value labels, a legend only for two or more series, categorical
slots in fixed order (blue, orange; validated with the palette checker), one-hue sequential ramp
for heatmaps. No pies, no 3D, no dual axes.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = ("#2a78d6", "#eb6834")  # slot 1 blue, slot 2 orange
SEQ_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": INK_2,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


@dataclass(frozen=True)
class Bar:
    label: str
    value: float  # 0..1
    lo: float
    hi: float
    n: int


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _style_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _nan(v: float) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def metric_panels(
    path: Path, panels: Sequence[tuple[str, Sequence[Bar]]], *, title: str, note: str = ""
) -> None:
    """Small multiples: one horizontal bar panel per metric, same row order in every panel."""
    labels = [b.label for b in panels[0][1]]
    n_rows = len(labels)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels) + 1.6, 0.42 * n_rows + 1.5), sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    ys = list(range(n_rows))[::-1]
    csv_rows = []
    for ax, (ptitle, bars) in zip(axes, panels):
        vals = [0.0 if _nan(b.value) else b.value * 100 for b in bars]
        ax.barh(ys, vals, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
        for y, b in zip(ys, bars):
            if _nan(b.value):
                ax.text(1, y, "n/a", va="center", ha="left", color=MUTED, fontsize=8)
                continue
            if not _nan(b.lo) and not _nan(b.hi):
                ax.hlines(y, b.lo * 100, b.hi * 100, color=INK_2, linewidth=1)
                ax.vlines([b.lo * 100, b.hi * 100], y - 0.12, y + 0.12, color=INK_2, linewidth=1)
            x_lab = (b.hi if not _nan(b.hi) else b.value) * 100 + 1.5
            ax.text(min(x_lab, 101), y, f"{b.value * 100:.0f}%", va="center", ha="left", color=INK, fontsize=8)
            csv_rows.append([ptitle, b.label, f"{b.value:.4f}", f"{b.lo:.4f}", f"{b.hi:.4f}", b.n])
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"])
        ax.set_title(ptitle, loc="left", fontsize=9, color=INK)
        _style_axis(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    _write_csv(path.with_suffix(".csv"), ["metric", "config", "value", "ci_lo", "ci_hi", "n_den"], csv_rows)


def heatmap(
    path: Path,
    rows: Sequence[str],
    cols: Sequence[str],
    values: Sequence[Sequence[float]],
    counts: Sequence[Sequence[int]],
    *,
    title: str,
    note: str = "",
) -> None:
    """Accuracy heatmap (one-hue ramp, 0..100%) with the value and n in each cell."""
    fig, ax = plt.subplots(figsize=(1.5 * len(cols) + 2.6, 0.45 * len(rows) + 1.8))
    grid = [[float("nan") if _nan(v) else v for v in r] for r in values]
    im = ax.imshow(grid, cmap=_CMAP, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(grid):
        for j, v in enumerate(r):
            n = counts[i][j]
            if _nan(v):
                ax.text(j, i, "–", ha="center", va="center", color=MUTED, fontsize=8)
                continue
            color = "#ffffff" if v >= 0.67 else INK  # white only on the dark end of the ramp (>= 4.5:1)
            ax.text(j, i, f"{v * 100:.0f}%\nn={n}", ha="center", va="center", color=color, fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=20, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, colors=MUTED)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["0%", "50%", "100%"])
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    csv_rows = [[rows[i], cols[j], "" if _nan(values[i][j]) else f"{values[i][j]:.4f}", counts[i][j]]
                for i in range(len(rows)) for j in range(len(cols))]
    _write_csv(path.with_suffix(".csv"), ["row", "config", "value", "n"], csv_rows)


def latency_ranges(path: Path, items: Sequence[tuple[str, float, float, int]], *, title: str) -> None:
    """Per-config p50 and p95 latency as two dots joined by a hairline (log x axis)."""
    items = sorted([it for it in items if not _nan(it[1])], key=lambda it: it[1])
    if not items:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(items) + 1.5))
    ys = list(range(len(items)))
    for y, (_, p50, p95, _) in zip(ys, items):
        ax.hlines(y, p50, p95, color=BASELINE, linewidth=1.2)
    ax.scatter([it[1] for it in items], ys, s=44, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3,
               label="median (p50)")
    ax.scatter([it[2] for it in items], ys, s=44, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5, zorder=3,
               label="p95")
    for y, (_, p50, p95, _) in zip(ys, items):
        ax.text(p95 * 1.15, y, f"{p50:.2g}s / {p95:.2g}s", va="center", fontsize=8, color=INK_2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}s"))
    lo = min(it[1] for it in items)
    hi = max(it[2] for it in items)
    ax.set_xlim(lo / 2, hi * 6)
    ax.set_yticks(ys)
    ax.set_yticklabels([it[0] for it in items])
    ax.set_xlabel("seconds per case (log scale)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    _write_csv(path.with_suffix(".csv"), ["config", "p50_s", "p95_s", "n"],
               [[a, f"{b:.4f}", f"{c:.4f}", d] for a, b, c, d in items])


def accuracy_vs_latency(path: Path, points: Sequence[tuple[str, float, float, float, float, int]], *, title: str) -> None:
    """Model comparison: verdict accuracy (with CI) against median latency, one labelled point per config."""
    points = [p for p in points if not _nan(p[1]) and not _nan(p[4])]
    if len(points) < 2:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, acc, lo, hi, p50, _ in points:
        if not _nan(lo) and not _nan(hi):
            ax.vlines(p50, lo * 100, hi * 100, color=INK_2, linewidth=1)
        ax.scatter([p50], [acc * 100], s=48, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.annotate(label, (p50, acc * 100), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}s"))
    ax.set_ylim(0, 105)
    ax.set_ylabel("verdict accuracy (%)")
    ax.set_xlabel("median seconds per case (log scale)")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style_axis(ax, grid_axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    _write_csv(path.with_suffix(".csv"), ["config", "verdict_accuracy", "ci_lo", "ci_hi", "p50_s", "n"],
               [[a, f"{b:.4f}", f"{c:.4f}", f"{d:.4f}", f"{e:.4f}", f] for a, b, c, d, e, f in points])
