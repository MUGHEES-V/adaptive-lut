# Protocol, written before any test picture was run

## Data and split

- Pictures: MIT-Adobe FiveK as packed in the RSFNet copy on Hugging Face (512 pixels on the long side, not 480p).
  Input is the `zeroed_as_shot` rendering. Target is expert C. Hashes are in `tools/fetch_data.py`.
- Test side: the 498 names in the copy's `test.txt`. Not read by any script until `tools/evaluate.py`.
- Train and tuning sides: the 4500 names in the copy's `train.txt`, sorted. Tuning is every 18th run of 25 consecutive
  names (250 pictures, `tools/_data.py`); the other 4250 are for training. Runs of neighbouring names are kept together
  because burst shots of one scene have neighbouring names. I could not check that scenes do not cross between the copy's
  train list and test list. The paper's own list was not available to me, so this is not the paper's split.
- Training copies are squashed to 256 x 256. Tuning and test pictures are read at full size (512 on the long side).

## Budget

- Two training runs (N = 3 basis tables, and N = 1 for the global table), each 30,000 steps of 16 pictures, Adam at 1e-4,
  mean squared error plus 1e-4 x smoothness plus 10 x monotonicity on the basis tables, last state kept.
- About 3.5 minutes each on the GPU. Ceiling for the whole repo including tuning: 1 GPU hour. No second attempt.
- The two short runs of 2,000 steps in `results/pilot.json` were made before this file, on the tuning side only. They count
  against the budget.

## What the pilot showed, and what I changed because of it

The first version of the banding score looked at the darkest 64 codes, the shadow limit clipped falling steps to zero, and
the synthetic gain table saturated above gain 4. On the tuning pictures the first version of the limit also cost accuracy
for no reason. I changed these before writing the marks: the score looks at the darkest 32 codes (the same corner the limit
works on), the limit only holds rising steps and leaves falling ones alone, and the synthetic table has its knee at 0.125.
`results/pilot.json` was made after those changes. It also shows that the learned tables are steep near black (median slope
2.2, largest 3.8), so there is something to limit.

## Tuning (tuning pictures only)

One thing is tuned: the cap G on the table's slope near black. The grid is 1.25, 1.5, 2, 3. Rule: the smallest G for which the
mean tuning PSNR is within 0.05 dB of no cap and the mean tuning CIEDE2000 is no more than 0.1 above no cap. If none
qualifies, no cap. `tools/tune.py` writes `results/tuning.json`, and the choice goes to `tools/frozen.json`, which is
committed before the held-out run.

## Baselines

1. The untouched input.
2. N = 1: one learned table for every photo, same steps and settings.
3. Grey-world white balance, then auto-levels (0.5 and 99.5 percentiles per channel).

## Pass marks (test side, 498 pictures unless said)

Accuracy (mean over pictures, 8-bit outputs against expert C):

1. N = 3 mean PSNR is at least 1.0 dB above the untouched input.
2. N = 3 mean CIEDE2000 is below the untouched input's.
3. N = 3 mean PSNR is above the grey-world and auto-levels baseline's, and so is mean CIEDE2000 lower.
4. N = 3 mean PSNR is above N = 1's by at least 0.1 dB.
5. N = 3 PSNR is above the input's on at least 80 percent of the 498 pictures.

Banding:

6. (Synthetic, deterministic, not a test-side result.) The banding score of gain tables 1, 2, 4, 8 rises strictly, and the
   gain-8 table capped at 2 scores at most a quarter of the uncapped one.
7. With the frozen cap, the mean banding score over the 498 predicted tables is at least 30 percent lower than with no cap.
8. With the frozen cap, mean PSNR falls by at most 0.1 dB and mean CIEDE2000 rises by at most 0.2.
9. With the frozen cap, the mean banding score of codes 33 to 64 (just above the corner) rises by at most 0.1.
10. At least 10 percent of the 498 predicted tables are changed by the cap. If fewer, I report that the cap is nearly
    irrelevant on this data.

Controls and robustness (498 pictures, real tables):

11. With every control at 0, the output equals the output with no controls, byte for byte, on 498 of 498.
12. With the old 0..200 scale remapped, the output is byte-identical to the signed controls on 498 of 498.
13. With exposure, contrast and saturation each at -100 and at +100, and with the cap, every output is finite 8-bit with the
    input's size on 498 of 498. Flat black, grey and white frames also pass.
14. The exported predictor's table matches the PyTorch one to within 1e-4 on the first 50 test pictures.

Measured and reported, not marked: SSIM, predictor time on a processor, time to apply the table to a 12-megapixel picture,
file size and parameter count, the paper's own figure (quoted from the paper, not comparable).

## One run

`tools/evaluate.py` writes `results/heldout.json` and refuses to run if it exists. `--rehearsal` runs the same code on the
tuning pictures and writes `results/rehearsal.json`. Nothing is changed after the held-out run.

## After tuning and the rehearsal (written before the held-out run)

- Training and tuning ran as planned (30,000 steps each, 3.8 and 2.4 minutes). The tuning rule chose a cap of 3.0
  (`results/tuning.json`, `tools/frozen.json`). Mean tuning PSNR with that cap was 0.03 dB below no cap. The cap of 2.0 missed
  the 0.05 dB allowance by 0.003 dB.
- The rehearsal (`results/rehearsal.json`, the 250 tuning pictures) found one fault in my own check for mark 11: it compared
  the output with a table that had not had its entries clamped to 0..1, so it reported 1 of 250. I fixed the check to
  compare against the clamped table and reran. Marks and code under test were not changed. The first attempt's output is
  not kept in the repository.
- The rehearsal also shows what to expect for marks 7 and 9: on tuning pictures the cap lowers the dark-corner banding score
  by about 13 percent (mark 7 asks for 30) and raises the score just above the corner by about 0.12 (mark 9 allows 0.1).
  I am not changing the marks or the cap. If the held-out run gives the same, those two are missed and reported as missed.

## Note at publication, 17 December 2026

- The command line loaded PyTorch through `thumbnail`, which lived in `predictor.py`. The function moved, unchanged, to
  `adaptivelut/thumb.py`, and a test checks that the command line's modules load without PyTorch. No figure changes.
- `tools/fetch_data.py` now names a fixed revision of the Hugging Face copy instead of `main`. The four files were hashed
  again against the values in the script and all match.
