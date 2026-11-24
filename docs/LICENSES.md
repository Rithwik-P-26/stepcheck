# Third-party material in this repository

StepCheck's own code and docs are under the licence in [`../LICENSE`](../LICENSE). That licence does **not** cover
the third-party files listed here: each keeps its own licence, and its notice ships next to it.

Python packages (FastAPI, SymPy, OpenCV, ...) and the Gemma 4 model are **not** in the repository: `uv sync` and
`ollama pull` download them. They are credited in the README section "Credits and licences".

Inventory checked on 2026-11-23 against the files on disk. "Owner to confirm" means the right to publish could not be
established from what is in the repository and on this machine.

## Red flags first

1. **The design kit in `web/assets/` has no licence.** 130 of its files are byte-identical copies of the
   design-taste-frontend skill (tasteskill 2.5.1) that was installed locally for Claude Code at
   `~/.claude/skills/design-taste-frontend`. That folder has **no** LICENSE, COPYING, NOTICE, README or terms file,
   no `package.json`, and no copyright line in `SKILL.md`, `system.css`, `system.js` or the references. Nothing found
   grants or refuses redistribution. **Redistribution rights are unclear: the owner must decide** before the repo is
   public (options: get written permission or the skill's licence from its author/distributor and copy it into
   `web/assets/`; or replace the kit files with own CSS/JS). The other files in `web/assets/` are the three fonts
   with their OFL texts, `boot.js` (project code) and the eight icons in `web/assets/icons/` (rows below). Same question for the kit's tool state in
   `web/.taste-skill/*.json` (small JSON files written by the kit's checker; no kit code).
2. **Unused third-party brand logos ship with the kit.** `web/assets/ui/` (about 0.6 MB) holds the kit's sample UI
   "fragments" (chat, calendar, code, terminal ...) and `icons/` with the Visa, Mastercard, GitHub, Slack, Notion, Jira,
   WhatsApp ... marks (30 files). The StepCheck page uses none of them: `ui.js` fetches a fragment and its icons only
   for a `[data-ui]` element, and `web/index.html` has none. The drawings are CC0 (gilbarbara/logos, Simple Icons)
   or MIT (vscode-icons), listed in `web/assets/ui/icons/icons-credits.json`, but the marks are their owners'
   trademarks. Recommendation, as part of the kit decision: delete `web/assets/ui/icons/` and the fragment folders,
   but keep `web/assets/ui/ui.js` and `base.css`, because `web/assets/layout/layout.js` imports `ui.js` for its
   animation loops. Check the page in a browser afterwards.
3. **KaTeX fonts: one notice only.** `web/vendor/katex/` ships the npm package's MIT `LICENSE` (copyright Khan
   Academy and other contributors), which is how the npm package itself distributes the fonts. The upstream font
   sources (the separate katex-fonts project) may carry their own font licence; that was not checked (no network
   in this pass). Low risk; owner may add the upstream font notice for completeness.
4. **Real photos: all licences allow redistribution, but they were checked by an AI agent, not a person.** All 31
   files in `evals/data/real/` are CC0, CC BY or CC BY-SA, and `evals/data/real/ATTRIBUTION.md` gives the credit,
   licence link and changes for each, as those licences require. 8 Flickr photos (via Openverse) rely on the
   uploader's own licence declaration. Recommendation: keep them, since nothing found blocks publishing; the owner
   spot-checks the 8 Flickr pages before publishing; if any page no longer shows the listed licence, replace that
   file with a link-only row (source URL + sha256, as `sources.json` already records) rather than shipping the
   file. 8 files are CC BY-SA, so those adapted crops stay CC BY-SA, not the project licence.

No file was deleted or moved by this check.

## Table

| Item | Source | Licence | Where it ships | Redistribution OK? |
|---|---|---|---|---|
| Design kit: `system.css`, `system.js`, `backgrounds/`, `diagrams/`, `layout/`, `moments/`, `motion/`, `icons/icon.css`, `ui/` (130 files) | design-taste-frontend skill (tasteskill 2.5.1), copied from the local skill folder | **none found** | `web/assets/` | **Owner to confirm** (red flag 1) |
| Kit checker state | written by the kit's `gate.mjs` | none (generated data) | `web/.taste-skill/*.json` | Owner to confirm with the kit; screenshots and reports with local paths are git-ignored |
| Brand logos used by the kit's UI fragments (30 files) | gilbarbara/logos @ d6960edc1b73, simple-icons 16.30.0, vscode-icons | CC0-1.0 / MIT drawings; trademarks of their owners | `web/assets/ui/icons/` (credits in `icons-credits.json`) | Drawings yes; unused, recommend removal (red flag 2) |
| Ollama and Python logos | gilbarbara/logos @ d6960edc1b73 (via the kit's `icons.mjs`) | CC0-1.0 drawing; trademarks of Ollama and the Python Software Foundation | `web/assets/icons/ollama.svg`, `python.svg` | Yes (nominative use in the "how it works" diagram); notice in `web/assets/icons/LICENSE-lucide.txt` |
| Lucide interface icons: camera, file-lock, graduation-cap, image, laptop, lightbulb | @iconify-json/lucide 1.2.100 (Lucide) | ISC | `web/assets/icons/ui-*.svg` | Yes, with the notice: `web/assets/icons/LICENSE-lucide.txt` (added in this pass; compare with the upstream LICENSE once before publishing) |
| KaTeX 0.19.1 (JS, CSS, 20 woff2 fonts) | `npm pack katex` (see `VERSION.txt`) | MIT | `web/vendor/katex/` with `LICENSE` | Yes (red flag 3 is a completeness note) |
| Funnel Display (variable) | Funnel Project Authors, github.com/Dicotype/Funnel | SIL OFL 1.1 | `web/assets/fonts/FunnelDisplay-wght.ttf` + `OFL-FunnelDisplay.txt` (copyright line included) | Yes |
| Funnel Sans (variable) | Funnel Project Authors, github.com/Dicotype/Funnel | SIL OFL 1.1 | `web/assets/fonts/FunnelSans-wght.ttf` + `OFL-FunnelSans.txt` | Yes |
| DM Mono Regular | DM Mono Project Authors, github.com/googlefonts/dm-mono | SIL OFL 1.1 | `web/assets/fonts/DMMono-Regular.ttf` + `OFL-DMMono.txt` | Yes |
| 11 handwriting fonts: Architects Daughter, Caveat, Covered By Your Grace, Gaegu, Handlee, Indie Flower, Kalam, Nanum Pen Script, Patrick Hand, Reenie Beanie, Shadows Into Light | google/fonts repository (URLs and copyright lines in `evals/data/fonts/sources.json`) | SIL OFL 1.1 | `evals/data/fonts/<name>/` each with its `OFL.txt` | Yes. Used only to render the synthetic eval pages |
| Synthetic eval pages, failure images, previews, crops | generated by `evals/render` and `evals/gen` from the fonts above | project licence (rendered output; the OFL does not restrict it) | `evals/data/images/`, `evals/data/heldout2/`, `docs/experiments/` | Yes |
| Sample homework image and its copy | generated by `scripts/make_fixtures.py` with Pillow's built-in default font | project licence | `tests/fixtures/sample_homework.jpg`, `web/img/sample-homework.jpg` | Yes |
| Screenshots of the interface | own UI | project licence | `docs/media/ui/`, `web/img/share.jpg` | Yes. The photo in `result-real-photo-*.png` and `mobile-result-real-photo-dark.png` is the **synthetic** page `evals/data/images/exp-0004__notebook.jpg` (matched by eye), not an internet photo |
| 31 real photos of handwritten math | Wikimedia Commons (23) and Flickr via Openverse (8) | CC0 (18), CC BY-SA 4.0 (4), CC BY-SA 2.0 (4), CC BY 2.0 (4), CC BY 2.5 (1) | `evals/data/real/images/`, `evals/data/real/failures/`, credits in `ATTRIBUTION.md`, provenance in `sources.json` | Yes, with the credits already in `ATTRIBUTION.md` (red flag 4). Per file below |
| Text transcriptions of some real failure photos | written for the tests from the photos above | as the photos | `tests/mathcore/data/scope_real_failure_hand_reads.json` | Yes (short factual readings) |

## Real photos, per file

Generated from `evals/data/real/sources.json` (paths relative to `evals/data/real/`). Each file's sha256 in
`sources.json` matched the file on disk on 2026-11-23. Changes made to each file are listed in `ATTRIBUTION.md`.
At thumbnail size no faces, names or other personal details were visible in any of the 31 files.

| File | Source | Author | Licence | Redistribution OK? |
|---|---|---|---|---|
| `images/real-001.jpg` | [Mathematics 20180813.jpg](https://commons.wikimedia.org/wiki/File:Mathematics_20180813.jpg) (Wikimedia Commons) | Santeri Viinamäki | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | yes, with credit, licence link, changes noted, adaptations under the same licence |
| `images/real-002.jpg` | [Theory math IMG 20220509 121508.jpg](https://commons.wikimedia.org/wiki/File:Theory_math_IMG_20220509_121508.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-003.jpg` | [Theory math IMG 20220509 121508.jpg](https://commons.wikimedia.org/wiki/File:Theory_math_IMG_20220509_121508.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-004.jpg` | [Theory math IMG 20220509 121508.jpg](https://commons.wikimedia.org/wiki/File:Theory_math_IMG_20220509_121508.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-005.jpg` | [Theory math IMG 20220509 121508.jpg](https://commons.wikimedia.org/wiki/File:Theory_math_IMG_20220509_121508.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-006.jpg` | [Theory math IMG 20220509 121508.jpg](https://commons.wikimedia.org/wiki/File:Theory_math_IMG_20220509_121508.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-007.jpg` | [Theory math IMG 20220509 121508.jpg](https://commons.wikimedia.org/wiki/File:Theory_math_IMG_20220509_121508.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-008.jpg` | [Math IMG 20220524 165943.jpg](https://commons.wikimedia.org/wiki/File:Math_IMG_20220524_165943.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-009.jpg` | [Math IMG 20220524 165943.jpg](https://commons.wikimedia.org/wiki/File:Math_IMG_20220524_165943.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-010.jpg` | [Math IMG 20220524 165943.jpg](https://commons.wikimedia.org/wiki/File:Math_IMG_20220524_165943.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-011.jpg` | [Math IMG 20220524 173223.jpg](https://commons.wikimedia.org/wiki/File:Math_IMG_20220524_173223.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-012.jpg` | [Matematik Tingkatan 5 , Ubahan.jpg](https://commons.wikimedia.org/wiki/File:Matematik_Tingkatan_5_,_Ubahan.jpg) (Wikimedia Commons) | Qisyiee | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-013.jpg` | [Matematik Tingkatan 5 , Ubahan.jpg](https://commons.wikimedia.org/wiki/File:Matematik_Tingkatan_5_,_Ubahan.jpg) (Wikimedia Commons) | Qisyiee | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-014.jpg` | [I'm tired of studying](https://www.flickr.com/photos/24537406@N08/4889430432) (Flickr via Openverse) | ItalianCasual | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | yes, with credit, licence link, changes noted, adaptations under the same licence |
| `images/real-015.jpg` | [Math IMG 20220524 165943.jpg](https://commons.wikimedia.org/wiki/File:Math_IMG_20220524_165943.jpg) (Wikimedia Commons) | Tnadafwork | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-016.jpg` | [MATHS (linear equation (elimination) find x and y values).jpg](https://commons.wikimedia.org/wiki/File:MATHS_(linear_equation_(elimination)_find_x_and_y_values).jpg) (Wikimedia Commons) | Wanikkk | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-017.jpg` | [MATHS (linear equation (elimination) find x and y values).jpg](https://commons.wikimedia.org/wiki/File:MATHS_(linear_equation_(elimination)_find_x_and_y_values).jpg) (Wikimedia Commons) | Wanikkk | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `images/real-018.jpg` | [MATRIKS TINGKATAN 5 BAB 2.jpg](https://commons.wikimedia.org/wiki/File:MATRIKS_TINGKATAN_5_BAB_2.jpg) (Wikimedia Commons) | Amyramhmad | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `failures/real-fail-01.jpg` | [2013-02-06 Math](https://www.flickr.com/photos/56041749@N02/8452021940) (Flickr via Openverse) | mrsdkrebs | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | yes, with credit, licence link, changes noted |
| `failures/real-fail-02.jpg` | [Homework](https://www.flickr.com/photos/46097950@N02/8385784210) (Flickr via Openverse) | BarbaraLN | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | yes, with credit, licence link, changes noted, adaptations under the same licence |
| `failures/real-fail-03.jpg` | [Math](https://www.flickr.com/photos/14246531@N04/2797166473) (Flickr via Openverse) | bibendum84 | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | yes, with credit, licence link, changes noted, adaptations under the same licence |
| `failures/real-fail-04.jpg` | [Discussing 'elegant' math equations in IB Theory of Knowledge (ToK) class today. A HL Math student shared this equation she thought was elegant.](https://www.flickr.com/photos/69031678@N00/8161689801) (Flickr via Openverse) | ToGa Wanderings | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | yes, with credit, licence link, changes noted |
| `failures/real-fail-05.jpg` | [Algebra](https://www.flickr.com/photos/9467714@N03/8506345708) (Flickr via Openverse) | albastrica mititica | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | yes, with credit, licence link, changes noted |
| `failures/real-fail-06.jpg` | [Math Homework](https://www.flickr.com/photos/60588258@N00/4027742399) (Flickr via Openverse) | steakpinball | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | yes, with credit, licence link, changes noted |
| `failures/real-fail-07.jpg` | [Equation](https://www.flickr.com/photos/53326337@N00/4386380560) (Flickr via Openverse) | quinn.anya | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | yes, with credit, licence link, changes noted, adaptations under the same licence |
| `failures/real-fail-08.jpg` | [Algebra Homework and Review.jpg](https://commons.wikimedia.org/wiki/File:Algebra_Homework_and_Review.jpg) (Wikimedia Commons) | Kurt Kaiser | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `failures/real-fail-09.jpg` | [Math01.jpg](https://commons.wikimedia.org/wiki/File:Math01.jpg) (Wikimedia Commons) | MathKnight ✡ | [CC BY 2.5](https://creativecommons.org/licenses/by/2.5) | yes, with credit, licence link, changes noted |
| `failures/real-fail-10.jpg` | [MATHS (linear equation (elimination) find x and y values).jpg](https://commons.wikimedia.org/wiki/File:MATHS_(linear_equation_(elimination)_find_x_and_y_values).jpg) (Wikimedia Commons) | Wanikkk | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | yes (public domain dedication; credit kept anyway) |
| `failures/real-fail-11.jpg` | [Asjahjbsf.jpg](https://commons.wikimedia.org/wiki/File:Asjahjbsf.jpg) (Wikimedia Commons) | Artur Frederico Lagemann | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | yes, with credit, licence link, changes noted, adaptations under the same licence |
| `failures/real-fail-12.jpg` | [White board with math.jpg](https://commons.wikimedia.org/wiki/File:White_board_with_math.jpg) (Wikimedia Commons) | Skullovitch | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | yes, with credit, licence link, changes noted, adaptations under the same licence |
| `failures/real-fail-13.jpg` | [Calculation paper with the process of math problem.jpg](https://commons.wikimedia.org/wiki/File:Calculation_paper_with_the_process_of_math_problem.jpg) (Wikimedia Commons) | Jonathan5566 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | yes, with credit, licence link, changes noted, adaptations under the same licence |
