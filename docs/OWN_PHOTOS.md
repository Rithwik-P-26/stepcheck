# Testing StepCheck on your own handwriting

Until now StepCheck has been tested on computer-drawn "handwriting" and on a few photos found online. This test
uses real pages that you write and photograph yourself. It is the most honest check of how well StepCheck reads
real homework.

**Your photos never go into the repository.** Keep them in a folder outside it, for example
`~/stepcheck-photos/`. The tools read from whatever folder you name. Nothing is uploaded anywhere; everything runs
on your own computer.

Time needed: about 1.5 to 2 hours in total. Writing the pages takes 45 to 60 minutes, taking the photos about 10
minutes, filling in the labels file 30 to 40 minutes, and the check script under a minute.

## 1. What to write

Write **15 to 20 pages**, with one problem and its worked solution on each page.

- **About half of them correct, and about half with exactly ONE deliberate mistake.** Make the mistake look like a
  real slip: a sign error, forgetting to multiply every term in a bracket, adding 7 + 5 = 13, flipping an
  inequality the wrong way, and so on. After the mistake, keep solving correctly from the wrong line, as a student
  would.
- **Mix the problem types.** Use at least 4 of the types StepCheck supports (see `SPEC.md`):
  arithmetic, simplifying, combining like terms, expanding brackets, factoring, linear equations, linear
  inequalities, quadratic equations, rational expressions (fractions with x), exponent rules, and square roots.
- **Keep each solution to 3 to 8 lines.** The first line is the problem itself. Write one step per line, top to
  bottom.
- Write as you normally would. Messy is fine. Crossed-out bits are fine if you would cross things out anyway.
- **No personal details on the page:** no name, school, class, date of birth, or anything else that identifies
  you. Keep your face and hands out of the photo if you can.

Out of scope, so do not use them for the main pages: word problems, geometry, graphs, systems of equations,
trigonometry, and calculus.

Then make **3 or 4 deliberately bad photos**. StepCheck should refuse these politely instead of guessing:

| kind (`bad_photo`) | how to make it |
|---|---|
| `blurry` | move the phone while you take the picture, or photograph from too close so it cannot focus |
| `dark` | turn the lights off, or cover most of the lamp |
| `off_topic` | a page with no maths at all: a shopping list or a doodle (nothing personal) |
| `word_problem` (optional) | a word problem written out in sentences |

## 2. How to photograph

- Use daylight or a bright room. Avoid hard shadows, including the shadow of your phone.
- Lay the page **flat** on a table and hold the phone straight above it, parallel to the page.
- Get the **whole page in the frame**, with a little margin around it. Do not crop off any lines.
- Hold still, and tap the screen on the writing so it focuses.
- Save as **JPEG** (or PNG). iPhones save HEIC by default, which the check script cannot open. Either switch
  Settings > Camera > Formats > "Most Compatible" before you start, or export the photos as JPEG.
- Name the files simply: `page01.jpg`, `page02.jpg`, and so on, and `bad01.jpg` and so on for the bad photos.
  Do not put your name in the file names.

Put all the photos in one folder outside the repository, for example `~/stepcheck-photos/`.

## 3. Fill in the labels file

The labels file records what is really on each page. The tests compare StepCheck's answer against it.

Create a template in your folder (from the repository folder):

```
uv run python scripts/validate_own_photos.py ~/stepcheck-photos --init
```

This writes `~/stepcheck-photos/labels.csv`. Open it in a spreadsheet program or a text editor. Lines that start
with `#` are examples and help text; delete them, or leave them, since they are ignored. Add **one row per photo**:

```
file,kind,problem_type,steps,first_error_step,error_type,bad_photo,notes
page01.jpg,solution,linear_equation,2x + 3 = 11 | 2x = 8 | x = 4,none,,,
page02.jpg,solution,expand,3(x + 2) - 4 | 3x + 2 - 4 | 3x - 2,2,distribution_error,,only multiplied the x
page03.jpg,solution,linear_inequality,-2x + 1 > 7 | -2x > 6 | x > -3,3,inequality_direction,,
bad01.jpg,bad_photo,,,,,blurry,
bad02.jpg,bad_photo,,,,,dark,
bad03.jpg,bad_photo,,,,,off_topic,
```

What each column means:

| column | what to put |
|---|---|
| `file` | the photo's file name, exactly as in the folder |
| `kind` | `solution` for a worked problem, `bad_photo` for a deliberately bad photo |
| `problem_type` | one of: `arithmetic`, `simplify`, `combine_like_terms`, `expand`, `factoring`, `linear_equation`, `linear_inequality`, `quadratic_equation`, `rational_expressions`, `exponent_rules`, `radicals` |
| `steps` | every line you wrote, **top to bottom, starting with the problem**, separated by `\|`, typed as plain text: `x^2` for x squared, `sqrt(12)` for a square root, `1/2` or `(x+1)/3` for fractions, `<=` and `>=` for inequalities |
| `first_error_step` | the line number of the **first** wrong line, counting the problem as line 1 (so the earliest possible is 2), or `none` if the solution is correct |
| `error_type` | optional: `sign_error`, `distribution_error`, `arithmetic_error`, `dropped_term`, `combine_like_terms`, `exponent_rule`, `fraction_error`, `one_side_only`, `factoring_error`, `root_error`, `inequality_direction`, `other` |
| `bad_photo` | only for bad photos: `blurry`, `dark`, `off_topic` or `word_problem` |
| `notes` | optional, anything you want to remember (not used for scoring) |

Type the steps as you **wrote** them, even the wrong line. Do not type what the line should have been. If a
spreadsheet program asks, save as CSV (UTF-8).

If you prefer JSON, `labels.jsonl` with the same field names also works, one JSON object per line, and `steps` can
then be a list.

## 4. Check the folder and make clean copies

```
uv run python scripts/validate_own_photos.py ~/stepcheck-photos
```

It works offline. It checks that every row is filled in correctly and that every photo exists and opens. It
reports each photo's size, warns about photos that are too small, too few bad photos, or an unbalanced
correct/wrong mix, and lists photos that are not in the labels file. Fix any line marked `PROBLEM` and run it again.

When everything is fine it writes `~/stepcheck-photos/clean/`, which holds:

- `images/` with copies of your photos, turned upright, with all hidden metadata removed. Phone photos often
  carry the GPS location, the phone model and the time. The script checks that the copies have none.
- `labels.jsonl`, your labels converted to the format the evaluation uses.
- `VALIDATION.txt`, the check's report.

Your original photos are not changed.

## 5. Run the evaluation (only when the lead asks)

The local model is shared, so wait until the lead says it is free. Then, from the repository folder:

```
uv run python -m evals.harness run --suite image_lines --split own --data-dir ~/stepcheck-photos/clean
uv run python -m evals.harness run --suite failures    --split own --data-dir ~/stepcheck-photos/clean
uv run python -m evals.harness run --suite verifier    --split own --data-dir ~/stepcheck-photos/clean
uv run python -m evals.harness report --results-dir evals/results/v2 --headline-split own
```

- `image_lines` is the real product path: photo → reading → checking. It shows whether StepCheck finds your
  deliberate mistakes and leaves your correct pages alone.
- `failures` checks that the bad photos are refused with a clear message.
- `verifier` runs the same steps typed in (no reading), which shows how much of any problem comes from reading
  the handwriting rather than from the maths checking.

The result files go into `evals/results/v2/` and contain the steps as you typed them, StepCheck's readings and the
image **file names** (for example `page02.jpg`). They contain no pictures, no folder names and no metadata. Add
`--dry-run` to any `run` command to try it out without the model.

## Privacy checklist

- [ ] Photos are in a folder outside the repository.
- [ ] No names, faces or other personal details are visible on any page.
- [ ] File names are neutral (`page01.jpg`).
- [ ] You ran the check script and are using the `clean/` folder, which has no GPS or other metadata.
- [ ] Keep the photo folder until the lead says it is no longer needed. Then delete it if you like.
