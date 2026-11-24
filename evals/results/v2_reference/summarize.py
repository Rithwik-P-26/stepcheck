import json, sys
import numpy as np
from evals.harness.metrics import bootstrap_ratio_ci, cluster_bootstrap_ratio_ci
def load(p): return [json.loads(l) for l in open(p)]
def ci(t): return f"{t[0]*100:.1f}% [{t[1]*100:.1f}-{t[2]*100:.1f}]"
for name, p in (("v2", sys.argv[1]), ("v1", sys.argv[2])):
    rs = load(p)
    print(f"== {name}: {len(rs)} rows, answered {sum(r['answered'] for r in rs)}")
    for style in ("clean","messy","notebook","photo", None):
        sub = [r for r in rs if style is None or r["style"]==style]
        steps = [s for r in sub for s in r["per_step"]]
        km = [float(s["key_match"]) for s in steps]; st=[float(s["strict"]) for s in steps]
        cl = [r["key"] for r in sub for s in r["per_step"]]
        k = bootstrap_ratio_ci(km, n_boot=2000, seed=0)
        kc = cluster_bootstrap_ratio_ci(km, np.ones(len(km)), cl, n_boot=2000, seed=0) if style is None else None
        pages_all = sum(all(s["key_match"] for s in r["per_step"]) for r in sub)
        symc = sum(r["sympy"]["case_correct"] for r in sub)
        fa = sum(1 for r in sub if not r["gold_has_error"] and r["sympy"]["verdict"]!="correct")
        neg = sum(1 for r in sub if not r["gold_has_error"])
        pos = [r for r in sub if r["gold_has_error"]]
        det = sum(1 for r in pos if r["sympy"]["case_correct"])
        abst = sum(1 for r in sub if r["sympy"]["verdict"]=="abstain")
        extra = sum(r.get("n_extra_lines",0) for r in sub); miss = sum(r.get("n_missing_steps",0) for r in sub)
        hdr = sum(r.get("n_header_lines_read",0) for r in sub)
        print(f"{style or 'ALL'}: pages {len(sub)} steps {int(sum(km))}/{len(km)} normexact {ci(k)}"
              + (f" pagecluster {ci(kc)}" if kc else "")
              + f" strict {int(sum(st))}/{len(st)} pages_all_exact {pages_all}/{len(sub)} sympy_case {symc}/{len(sub)}"
              f" FA {fa}/{neg} errors_found_exact {det}/{len(pos)} abstain {abst} extra {extra} missing {miss} header {hdr}")
    if name == "v2":
        for r in rs:
            bad = [s for s in r["per_step"] if not s["key_match"]]
            if bad or not r["sympy"]["case_correct"]:
                print("  MISS", r["key"], r["blind_file"], r["gold_has_error"], r["gold_first_error"], r["sympy"], [(s["gold"], s["pred"]) for s in bad])
