# Devlog: demo video

**What the AI produced.** The demo video for the Devpost submission, made automatically from the real app on the
development laptop. Everything is in `demo-video/` (git-ignored): `stepcheck-demo.mp4` (narrated, captions burned in),
`stepcheck-demo-silent.mp4` (same picture, no voice, for a human voice-over), `narration.txt`, `captions.srt`,
`contact-sheet.png`, `NOTES.md` (scene table, every number and its source) and the build scripts in
`demo-video/build/`. Real-run screenshots: `docs/media/ui/real-run-*.png`. No file in `src/`, `web/`, `tests/`,
`evals/` or the submission docs was changed.

**How.** The real app (`uv run python -m stepcheck`, mock mode off, `gemma4:12b` in Ollama, port 8000) was driven by a
Node script over the Chrome DevTools Protocol in headless Chrome for Testing (`record.mjs`): real mouse and key events,
the photo chosen through the page's own file input (file chooser intercepted), steps typed one character at a time,
frames captured with `Page.startScreencast` at 2880x1620. A drawn pointer (an overlay `div` with
`pointer-events: none`) shows where the scripted mouse is. Cards were rendered from HTML with the app's own fonts and
colours; narration is macOS `say` (voice Samantha, the most natural English voice installed; no enhanced voices are
installed); `build.py` cuts each scene to its narration, burns captions and labels, and normalises loudness
(EBU R128, -16 LUFS, -1.5 dBTP) with ffmpeg.

**Real runs used (one at a time, on the final code).**
- Warm-up: `tests/fixtures/sample_homework.jpg` via curl: `error_found`, step 2 (index 1), `distribution_error`,
  model hint passed the guard, 26.1 s.
- Recorded: the same page through the UI: `error_found`, step 2, `distribution_error` ("Distribution applied to one
  term only"), level-1 model hint, 27.1 s (reading 16.0 s, whole-page second read 8.3 s, hint 2.8 s). Hint levels 2
  and 3 were two more model calls (about 3 s each).
- Typed README example: `error_found`, step 2, model hint, 3.6 s.
- `evals/data/heldout2/images/rad-0010__notebook.jpg` (synthetic, fresh split, correct page): `cannot_verify` with
  `possible_misread` on step 2 (`3\sqrt{49 \cdot 6}` read as `3\sqrt{49.6}`), 23.4 s, the same outcome as in the v2
  evaluation. Line 2 edited to `3sqrt(49*6)` and re-checked: `verified_correct` ("No mistakes found in the steps I
  could check", 3 of 3 steps), no model call.
- `evals/data/images/failures/blurry_heavy.jpg`: `unreadable` / `image_too_blurry`, no model call.
- App restarted with `OLLAMA_HOST=http://localhost:1`: the photo returned 503 `model_unavailable` (banner and
  "Type the steps instead"); the typed "Has a mistake" example returned `error_found` with a template hint
  (`hint_fallback_template`).
- One extra, unplanned run: in the first recording pass the blurry-photo step clicked a "Replace" link that was
  scrolled out of view, so the misread page was read a second time (24.3 s of model time, same result). That footage is not used;
  the blurry clip was re-recorded on a fresh page.

**What the checks found and changed.** A first headless recording came out at CSS-pixel size (1440x810), too soft
for 1080p; switched to `--force-device-scale-factor=2` with the window sized so the page is exactly 1440x810. The
minimum headless window width is 500 px, so the phone clip uses device-metrics emulation (390x844 at 2x). After a
photo flow the transcript stays on screen when switching to "Type steps", so the typed clip starts from a freshly
loaded page. The first full cut was 3:47 and several scenes cut off the end of their footage (the blurry result and
the level-3 hint were hidden); the narration was shortened and the segments tightened, and every remaining trim is about 1 s or less. The quality gate (frames read by eye, ffprobe, silence and peak checks) is recorded in `demo-video/NOTES.md`.

**Observed in the app (not changed).** On the model-down typed result the result header still says "Read by
gemma4:12b", because the failed hint call is listed in `report.models`; the hint itself is the built-in template.
