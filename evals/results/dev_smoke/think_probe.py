import json, time, httpx
from evals.harness import prompts
from evals.harness.data import select_cases
c = [c for c in select_cases("dev") if c.id == "ari-0000"][0]
payload = {"model": "gemma4:12b", "stream": True, "think": True, "keep_alive": "30m",
           "messages": [{"role": "system", "content": prompts.SYSTEM_PROMPT},
                        {"role": "user", "content": prompts.build_prompt(c.steps, "cot")}],
           "format": prompts.SCHEMA_COT,
           "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 4096}}
t0 = time.time(); nthink = ncont = 0; first = None; last = {}
with httpx.stream("POST", "http://127.0.0.1:11434/api/chat", json=payload, timeout=420) as r:
    for line in r.iter_lines():
        if not line: continue
        d = json.loads(line); m = d.get("message", {})
        if m.get("thinking"): nthink += 1
        if m.get("content"):
            ncont += 1
            if first is None: first = time.time() - t0
        if d.get("done"): last = d; break
        if time.time() - t0 > 400: print("gave up at 400s"); break
el = time.time() - t0
print(f"elapsed {el:.1f}s think_chunks {nthink} content_chunks {ncont} first_content_at {first} done_reason {last.get('done_reason')} eval_count {last.get('eval_count')} eval_s {last.get('eval_duration', 0)/1e9:.1f}")
