"""Before/after tables for docs/devlog/photo-fix.md (all TUNED-ON data). No model calls.

    uv run python docs/experiments/photo-fix/final_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarize import HEADER, load_rows, metrics, paired, real_sources, table_row, use_sleep_log  # noqa: E402

R = REPO / "evals" / "results"
D = R / "dev_v2"

SETS = {
    "dev split, 45 primary pages (synthetic)": [
        ("v1 (frozen code)", D / "image_lines__dev__v1.jsonl"),
        ("v2 gate only", D / "image_lines__dev__v2gate.jsonl"),
        ("v2 gate + crop second read", D / "image_lines__dev__v2sr-crop.jsonl"),
        ("v2 gate + page second read (before scope check)", D / "image_lines__dev__v2sr-page.jsonl"),
        ("v2 final (gate + page second read + scope)", D / "image_lines__dev__v2final.jsonl"),
    ],
    "old test split, 90 primary pages (synthetic, seen)": [
        ("v1 (evaluation run)", R / "image_lines__test.jsonl"),
        ("v2 gate only", D / "image_lines__test__v2gate.jsonl"),
        ("v2 gate + page second read", D / "image_lines__test__v2sr-page.jsonl"),
    ],
    "18 real photos (AI-labelled, unverified)": [
        ("v1 (evaluation run)", R / "image_lines__real.jsonl"),
        ("v2 gate only", D / "image_lines__real__v2gate.jsonl"),
        ("v2 gate + page second read", D / "image_lines__real__v2sr-page.jsonl"),
    ],
}


def main() -> int:
    use_sleep_log()
    for title, runs in SETS.items():
        print(f"\n### {title}\n")
        print(HEADER)
        loaded = []
        for name, path in runs:
            if not path.is_file():
                print(f"| {name} | (missing {path.name}) |")
                continue
            rows = load_rows(path)
            clusters = None
            if rows and all(r.get("split") == "real" for r in rows):
                src = real_sources()
                clusters = [src.get(r["case_id"], r["case_id"]) for r in rows]
            print(table_row(name, metrics(rows, clusters=clusters)))
            loaded.append((name, rows))
        if len(loaded) >= 2:
            base_name, base = loaded[0]
            for name, rows in loaded[1:]:
                p = paired(base, rows)
                w, f = p["whole_case"], p["no_false_alarm"]
                print(f"\n- {base_name} vs {name} (n={p['n']}): whole case b={w.a_only} c={w.b_only} "
                      f"p={w.p_value:.3g}; false alarms on correct pages b={f.a_only} c={f.b_only} p={f.p_value:.3g}")
    print("\n### Page scope check on in-scope pages (false rejections)\n")
    for name, path in (("dev", D / "image_lines__dev__v2final.jsonl"), ("old test", D / "image_lines__test__v2sr-page.jsonl"),
                       ("real 18", D / "image_lines__real__v2sr-page.jsonl")):
        if path.is_file():
            rows = load_rows(path)
            rej = [r["key"] for r in rows if "out_of_scope_page" in ((r.get("report") or {}).get("warnings") or [])]
            print(f"- {name}: {len(rej)}/{len(rows)} in-scope pages refused by the page scope check {rej}")
    real_new = D / "image_lines__real__v2sr-page.jsonl"
    if real_new.is_file():
        print("\n### 18 real photos, per photo\n")
        old = {r["case_id"]: r for r in load_rows(R / "image_lines__real.jsonl")}
        gate_only = {r["case_id"]: r for r in load_rows(D / "image_lines__real__v2gate.jsonl")} \
            if (D / "image_lines__real__v2gate.jsonl").is_file() else {}
        src = real_sources()
        print("| photo | source | label | v1 | v2 gate only | v2 gate + page second read |\n|---|---|---|---|---|---|")
        for r in load_rows(real_new):
            o, g = old.get(r["case_id"], {}), gate_only.get(r["case_id"], {})
            label = f"error @{r['gold_first_error']}" if r["gold_has_error"] else "correct"

            def show(x: dict) -> str:
                if not x:
                    return "-"
                code = x.get("error_code") or (x.get("report") or {}).get("error_code")
                return f"{x['outcome']}" + (f" ({code})" if x["outcome"] == "abstain" and code else "")

            print(f"| {r['case_id']} | {src.get(r['case_id'])} | {label} | {show(o)} | {show(g)} | {show(r)} |")
    fail = D / "failures__real-failures__v2sr-page.jsonl"
    if fail.is_file():
        print("\n### 13 real failure photos\n")
        old = {r["case_id"]: r for r in load_rows(R / "failures__real-failures.jsonl", primary_only=False)}
        print("| photo | expected | v1 | v2 | v2 safe |\n|---|---|---|---|---|")
        for r in load_rows(fail, primary_only=False):
            o = old.get(r["case_id"], {})
            print(f"| {r['case_id']} | {r['expected_code']} | {o.get('got_status')} {o.get('got_code')} | "
                  f"{r['got_status']} {r['got_code']} | {r['safe']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
