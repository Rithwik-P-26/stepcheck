#!/bin/zsh
# StepCheck v2 evaluation driver (independent evaluator). One serial, resumable script: every suite runs
# with --resume, and a suite whose stamp file exists in run_state/ is skipped, so re-running this script
# continues where it stopped. Nothing here edits src/, pyproject.toml or uv.lock.
#
# Fresh held-out data: evals/data/heldout2 (test split). SEEN/tuned-on data: evals/data (failures, real photos).
# Log: evals/results/v2/run_all.log (UTC times, battery state, exit codes).
#
# Exit codes: 0 all done; 42 stopped because battery <= 20% and discharging (model unloaded);
#             43 another harness process was running; other = a suite failed (see log).

set -u
cd "$(dirname "$0")/../../.."          # repository root
V2=evals/results/v2
H2=evals/data/heldout2
STATE=$V2/run_state
LOG=$V2/run_all.log
mkdir -p "$STATE"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(ts) $*" | tee -a "$LOG"; }

battery_ok() {
  local b pct
  b=$(pmset -g batt)
  say "battery: $(echo "$b" | tail -1 | sed 's/^[[:space:]]*//')"
  pct=$(echo "$b" | grep -o '[0-9]*%' | head -1 | tr -d '%')
  if echo "$b" | grep -q 'discharging' && [ -n "$pct" ] && [ "$pct" -le 20 ]; then
    return 1
  fi
  return 0
}

no_other_harness() {
  # any other evals.harness process (this script's own children have finished when this runs)
  if pgrep -f "python -m evals.harness" >/dev/null; then
    say "another evals.harness process is running: $(pgrep -fl 'python -m evals.harness' | tr '\n' ';')"
    return 1
  fi
  return 0
}

stop_model() {
  ollama stop gemma4:12b >>"$LOG" 2>&1
  say "ollama stop gemma4:12b; /api/ps: $(curl -s http://127.0.0.1:11434/api/ps)"
}

# step NAME CMD...: run CMD once (resumable), stamp NAME when it exits 0
step() {
  local name=$1; shift
  if [ -f "$STATE/$name.done" ]; then
    say "skip $name (already done)"
    return 0
  fi
  if ! battery_ok; then
    say "STOP: battery <= 20% and discharging, before $name"
    stop_model
    exit 42
  fi
  if ! no_other_harness; then
    say "STOP: not starting $name while another harness run is active"
    exit 43
  fi
  say "START $name: $*"
  "$@" >>"$V2/logs/$name.log" 2>&1 &
  local pid=$!
  say "$name pid $pid"
  # watchdog: every 60 s, if battery <= 20% and discharging, interrupt this run by exact PID and stop
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    kill -0 $pid 2>/dev/null || break
    local b pct
    b=$(pmset -g batt); pct=$(echo "$b" | grep -o '[0-9]*%' | head -1 | tr -d '%')
    if echo "$b" | grep -q 'discharging' && [ -n "$pct" ] && [ "$pct" -le 20 ]; then
      say "STOP: battery ${pct}% discharging during $name; SIGINT to children of $pid and $pid"
      for c in $(pgrep -P $pid); do kill -INT $c 2>/dev/null; done
      kill -INT $pid 2>/dev/null
      wait $pid
      stop_model
      exit 42
    fi
  done
  wait $pid
  local rc=$?
  say "END $name exit=$rc"
  if [ $rc -ne 0 ]; then
    say "STOP: $name failed (exit $rc); see $V2/logs/$name.log"
    exit $rc
  fi
  echo "$(ts)" > "$STATE/$name.done"
}

mkdir -p "$V2/logs"
RUN=(uv run python -m evals.harness run)
T=(--split test --data-dir $H2)

say "=== run_all.sh start (pid $$) ==="

# a. typed verifier, 240 fresh test cases (no model)
step a_verifier         $RUN --suite verifier "${T[@]}" --out $V2/verifier__test__heldout2.jsonl --resume
# b. segmentation, all fresh test renders (90 primary + 30 style study; no model)
step b_segmentation     $RUN --suite segmentation "${T[@]}" --out $V2/segmentation__test__heldout2.jsonl --resume
# c. THE PRODUCT PATH: photo -> segmentation -> local reader -> verifier -> gate, 90 fresh test pages
step c_image_lines      $RUN --suite image_lines "${T[@]}" --out $V2/image_lines__test__heldout2.jsonl --resume
# e. failures: synthetic bad inputs (11), real out-of-scope photos (13, SEEN), injected faults (fake model)
step e1_failures_synth  $RUN --suite failures --out $V2/failures__failures.jsonl --resume
step e2_failures_real   $RUN --suite failures --failures-set real --out $V2/failures__real-failures.jsonl --resume
step e3_failures_inject $RUN --suite failures --inject-faults --out $V2/failures_injected__failures.jsonl --resume
# d. whole page in one call (ablation), same 90 fresh pages
step d_image_full       $RUN --suite image_full "${T[@]}" --out $V2/image_full__test__heldout2.jsonl --resume
# f. LLM-only judges on the 240 fresh typed cases (paired with a.)
step f1_llm_direct      $RUN --suite llm_only_direct "${T[@]}" --out $V2/llm_only_direct__test__heldout2.jsonl --resume
step f2_llm_cot         $RUN --suite llm_only_cot "${T[@]}" --out $V2/llm_only_cot__test__heldout2.jsonl --resume
# g. hint leak check, 20 fresh error cases, documented round-robin over categories
step g_hints            uv run python -m evals.harness.hint_quality --split test --data-dir $H2 --n 20 \
                          --order round-robin --out $V2/hints__test__heldout2.jsonl
# h. consistency: 10 stratified items (with mistakes) x 3
step h1_rep_verifier    $RUN --suite verifier "${T[@]}" --limit 10 --repeats 3 \
                          --out $V2/verifier__test__heldout2__limit10__x3.jsonl --resume
step h2_rep_llm_direct  $RUN --suite llm_only_direct "${T[@]}" --limit 10 --repeats 3 \
                          --out $V2/llm_only_direct__test__heldout2__limit10__x3.jsonl --resume
step h3_rep_image_lines $RUN --suite image_lines "${T[@]}" --limit 10 --repeats 3 \
                          --out $V2/image_lines__test__heldout2__limit10__x3.jsonl --resume
# i. the 18 real photos (SEEN / tuned-on by the photo fix), product path
step i_image_lines_real $RUN --suite image_lines --split real --out $V2/image_lines__real.jsonl --resume

stop_model
say "=== run_all.sh done ==="
exit 0
