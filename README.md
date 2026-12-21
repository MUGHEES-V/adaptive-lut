# adaptive-lut

Correct a photo's exposure and colour with a 3D lookup table that a small network predicts from the photo itself, then
adjust it with signed strength controls and a limit on how steeply the table lifts shadows.

![Three dull photos wiped to their corrected versions, then a good bathroom photo to a yellower one](media/clip.gif)

Made by [`tools/clip.py`](tools/clip.py) from the model's own outputs on the demonstration photos: the three dull
stand-ins of the first picture below, each wiped from the input to the corrected picture, then the well-exposed photo
that the table changes most when it is sent in as it is (the rule of `tools/demo.py`, the top row of the failure
picture), wiped from the published photo to the corrected one. The left side of a wipe is the result. The pace is set
for reading, not the speed of the tool.

![Three dull, dark stand-ins for raw renderings, the same pictures after the predicted table, and the published photos](media/before-after.jpg)

The middle column uses the frozen shadow cap of 3.0 (`--shadow-limit 3`). The command line applies no cap unless asked,
and on the test pictures the two differ by 0.017 dB on average.

This follows Zeng et al., "Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"
(TPAMI 2020). I wrote the trilinear interpolation, the tables, the predictor, the training loop, the controls and the
banding measure myself, in NumPy and PyTorch. On the 498 held-out FiveK pictures the predicted table beats the untouched
input by 5.7 dB and a one-table version by 2.3 dB. The part meant to stop banding did not work well, and I say so below.

## Results

One held-out run, made after the settings were frozen. The pass marks were written first, in [PROTOCOL.md](PROTOCOL.md).
Twelve of the fourteen were met and two were missed. Every table here is printed by `tools/tables.py` from
`results/heldout.json` (and `results/paper.json` for the paper's figures). The other figures in the text come from the
same files, `results/tuning.json`, the training logs and the scripts named.

**Accuracy.** 498 test pictures of MIT-Adobe FiveK, input against expert C, 8-bit outputs:

| Method | PSNR (dB) | SSIM | CIEDE2000 | Slope near black | Banding score, darkest codes |
|---|---|---|---|---|---|
| Untouched input | 17.78 | 0.778 | 12.85 | 1.00 | 0.000 |
| Grey-world and auto-levels | 20.50 | 0.847 | 10.93 | 1.00 | 0.000 |
| One learned table (N = 1) | 21.21 | 0.839 | 8.70 | 6.55 | 0.240 |
| Predicted table (N = 3) | 23.50 | 0.888 | 6.94 | 4.43 | 0.264 |
| Predicted table, slope near black capped at 3.0 | 23.48 | 0.887 | 6.99 | 2.99 | 0.234 |

| Predicted table (N = 3) against | Mean PSNR difference | Standard error | Pictures ahead |
|---|---|---|---|
| the untouched input | +5.72 dB | 0.23 | 428 of 498 |
| grey-world and auto-levels | +2.99 dB | 0.21 | 363 of 498 |
| one learned table | +2.29 dB | 0.20 | 345 of 498 |

CIEDE2000 is lower than the input's on 439 of 498 pictures and lower than grey-world's on 404 of 498. These are means
over pictures from one training run each, so I have no spread across seeds.

**The paper's own figure, not comparable.** The paper reports PSNR 25.21, SSIM 0.922 and a colour difference ΔE\* of 7.61
for N = 3 on FiveK at 480p, with 4,500 pairs to train and 500 to test (Table 3), and 20.37, 0.852 and 13.47 for one
table without the network (Table 2, the nearest to my N = 1). I copied these from an HTML copy of the paper, not the PDF.
My numbers use a different copy of FiveK (512 pixels on the long side, a rendering I could not check against theirs),
the copy's own split of 4,500 and 498 pictures (250 of the 4,500 kept for tuning, so 4,250 for training), 30,000 steps on 256 x 256 squashed training copies, and CIEDE2000, not
whichever ΔE\* the paper uses. My N = 3 is 1.7 dB below the paper's. I do not know how much of that is the data and how
much is my training.

**Banding, and the cap.** The learned tables are steep near black, because the expert lifts shadows: the median slope
of the 498 predicted tables is 3.85 (the identity is 1), the 5th to 95th percentile run from 2.94 to 8.11, and the
largest is 17.34. The banding score feeds every grey code through the table, rounds to 8 bits, and counts the output
levels skipped per input step over the darkest 32 codes. On drawn gain tables it behaves as it should: 0.00, 1.00, 3.00
and 6.97 for gains 1, 2, 4 and 8, and 1.28 for gain 8 capped at 2.

The cap limits the slope of the table in the dark corner (inputs up to 0.125). It was chosen on 250 tuning pictures
(3.0, the smallest cap that cost at most 0.05 dB). On the test pictures:

| Cap on the slope near black | Before | After |
|---|---|---|
| Banding score, darkest 32 codes | 0.264 | 0.234 |
| Banding score, codes 32 to 64 | 0.890 | 1.015 |
| Mean PSNR change | | -0.017 dB (standard error 0.010) |
| Mean CIEDE2000 change | | +0.048 (standard error 0.010) |

The cap lowers the dark-corner score by 11 percent (mark 7 asked for 30, missed), costs almost no accuracy (mark 8, met),
and raises the score just above the corner by 0.125 (mark 9 allowed 0.1, missed). Of the 498 tables, 461 had a slope above
3.0 before capping (the result file's own "changed" flag says 498, because it also counts rounding in the rebuild).

![Dark smooth sky run through the table with no cap and with two caps, with a grey ramp underneath](media/banding.jpg)

This picture is the reason I do not trust the cap. A dark, smooth sky (a credited photo, lowered by 5.5 stops) goes
through the same table three times. With no cap the tone is smooth. With the cap the
score falls, but the picture gets worse: the shadows are crushed to flat patches with hard edges, and the grey ramp
under each panel shows a green and a dark red band, because the cap holds each colour channel separately and so
shifts hue. The score only looks at the grey axis, so it rewards that. A better limit would work on luma and keep hue,
or would raise the table's slope gradually. I did not build it.

## Misses and limits

- Marks 7 and 9 were missed (above). The cap, as built, does not remove banding. It moves the steep part of the table up
  the tone scale and changes hue in the shadows.
- The banding score is a property of a table's grey axis. I did not measure banding in the pixels of the 498 test
  pictures. The picture above is one drawn case, not a result.
- The split is not the paper's. I could not get the paper's list, and I could not check whether scenes cross between
  the copy's train and test lists. Tuning pictures are runs of 25 neighbouring names from the train list, which keeps burst
  shots together but does not prove it.
- The copy of FiveK is a third party's repack, 512 pixels on the long side, with no licence card of its own, and I could not
  confirm how its "as shot" renderings were made.
- Everything was trained once, 30,000 steps, with no search over N, learning rate or width. N = 3 was taken from the paper.
- The predictor sees a 256 x 256 squash of the photo. Photos with unusual aspect ratios were not tested separately.
- The demonstration inputs are my own dull stand-ins made from published photos (1.5 stops down, colour washed out a
  little). They look like the training inputs; they are not FiveK pictures.
- It changes a good photo too. The failure picture shows two well-exposed photos sent in as they are (corrected with the
  cap of 3.0, as in the first picture), the two that the table changed most of the five. The bathroom gets a stronger yellow cast and the dining room goes darker and more orange.

![Two well-exposed photos sent in as they are, before and after](media/failure.jpg)

- The worst of the 498 test pictures against the input were a3007 (-9.6 dB), a4486 (-6.8) and a0104 (-4.9). In all the table lost to the
  input on 70 of the 498; the per-picture scores are in `results/heldout.json`.
- No timing on a graphics card. On a processor the predictor takes 1.3 ms per picture (thumbnail and network, one
  machine, median of five runs), and applying the table to a 4000 x 3000 picture with my NumPy code takes 2.7 s. The paper's
  speed claim is for a GPU and a different implementation. I did not test it.

## Use

```
pip install -e .
adaptive-lut photo.jpg --model predictor.onnx --out fixed.jpg
adaptive-lut photo.jpg --model predictor.onnx --out softer.jpg --strength 0.6 --exposure -20 --saturation 15
```

The trained weights are not in the repository. They were trained on FiveK, which is under a research-only licence, so
I have not published them. `tools/train.py` and `tools/export_model.py` make them in a few minutes on a graphics card.

- `--strength`: 0 leaves the photo alone, 1 is the predicted table.
- `--exposure`, `--contrast`, `--saturation`: signed, from -100 to 100, 0 is no change. Exposure of 100 is one stop in
  linear light, contrast scales distance from mid grey from x0.5 to x2, saturation scales distance from each colour's
  luma from grey to x2. They edit the table, not the picture, so the photo is interpolated once. Values beyond the range
  are clamped. The old 0 to 200 scale (100 for no change) maps to the signed one by subtracting 100
  (`legacy_to_signed`), and the output is byte-identical.
- `--shadow-limit G`: cap the table's slope near black at G. See the limits above before using it.

The output always has the input's size. The photo's orientation tag is applied and its colour profile kept.

## How it works

1. `trilinear.py`: the table is N = 33 points a side. A colour is placed inside its cell and the eight corners are blended.
   An input of exactly 1.0 uses the last cell. NumPy version in row chunks, PyTorch version with a gather, both tested
   against each other, against `torch.nn.functional.grid_sample` and against known cases (identity, grid points, an
   affine table, a cell's centre).
2. `luts.py`: N basis tables, the first the identity and the rest the identity plus a small smooth change.
3. `predictor.py`: five strided convolutions on a 256 x 256 copy of the photo, then a linear layer to N weights. The photo's
   table is the weighted sum of the basis tables. The tables are learned with the network. With N = 1 there is no network:
   one table is learned for every photo.
4. `regularisers.py` and `tools/train.py`: mean squared error against the retouched target, plus 1e-4 times a smoothness
   penalty and 10 times a monotonicity penalty on the basis tables, weights as in the paper. Adam at 1e-4, batches of 16.
5. `controls.py`, `render.py`: strength, then the signed controls, then the cap, so the cap holds whatever the controls did.
6. `export.py`: the predictor and the mixing of the basis tables go into one ONNX graph, thumbnail in, table out.

## Tests

```
pip install -e ".[dev]"
python -m pytest
python tools/mutants.py      # breaks the code in 54 ways and checks that the tests notice each one
```

75 tests, with no network, dataset or graphics card, and 54 of 54 deliberate mistakes caught. They include: the identity
table returns its input; grid points return their entry; NumPy against PyTorch against `grid_sample`; zero controls
return the table untouched; the old scale gives byte-identical output; extremes and flat black, grey and white frames never
give NaN or out-of-range values; the cap holds on 30 random tables; the command line on an exported untrained model;
the command line's modules load without PyTorch.

To repeat the measurements: `tools/fetch_data.py`, `tools/prepare.py`, `tools/train.py` (`--count 3` and `--count 1`),
`tools/export_model.py`, `tools/tune.py`, `tools/evaluate.py`, `tools/tables.py`. `tools/fetch_photos.py` and
`tools/demo.py` make the pictures above, and `tools/clip.py` (needs Pillow and ffmpeg) makes the clip.

## What was run, December 2026

- 75 tests and 54 of 54 mutants, on Windows with Python 3.12, and the same on GitHub's Linux machines with Python 3.11
  and 3.13 ([run 50107087689](https://github.com/MUGHEES-V/adaptive-lut/actions/runs/50107087689), 17 December 2026).
- After the held-out run, one fix that changes no figure: the command line loaded PyTorch through the thumbnail function,
  which the base install does not have. The function moved, unchanged, to `thumb.py`, and a test now checks that the
  command line's modules load without PyTorch. The command line was then run once by hand with the trained model and with
PyTorch blocked from loading, and it finished.
- Two short pilot runs (2,000 steps) on the tuning pictures before the marks were written; then two training runs of 30,000
  steps (3.8 and 2.4 minutes); tuning of one setting on 250 pictures (`results/tuning.json`); a rehearsal on those
  pictures (`results/rehearsal.json`) that caught a fault in my own check for mark 11; the held-out run once
  (`results/heldout.json`). The pilot changed how the banding score and the cap were built, and this is written in
  PROTOCOL.md.
- The command line, run on an exported untrained model in the tests, and with the trained model for the pictures.

Not run: more than one seed, any search over N or other settings, unpaired training, the paper's GPU timing, a check of
the split against the paper's list, the cap on real photos beyond the one drawn case.

## Where this comes from

I worked on photo correction for a property-media platform. This is a rebuild written from scratch on public data. It has
no code, pictures or figures from that work.

## Credits

- Method: Zeng, Cai, Li, Cao and Zhang, "Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement
  in Real-time", TPAMI 2020, [arXiv 2009.14468](https://arxiv.org/abs/2009.14468). Their reference code is Apache-2.0; this
  repo does not copy it.
- Data: MIT-Adobe FiveK, Bychkovsky, Paris, Chan and Durand, CVPR 2011, under the Adobe/MIT research licence (research use
  only, not commercial, copyright notice kept). Fetched from the repack
  [Vicky0522/MIT-Adobe5k-for-RSFNet](https://huggingface.co/datasets/Vicky0522/MIT-Adobe5k-for-RSFNet), which has no licence
  of its own. No FiveK pixels are in this repository.
- Photos, from Wikimedia Commons, full list in [tools/photos.json](tools/photos.json):
  `room-a` [Interior, Duncan House (53005322727)](https://commons.wikimedia.org/wiki/File%3AInterior%2C_Duncan_House%2C_Polymath_Park%2C_Acme%2C_PA_-_53005322727.jpg),
  `room-f` [Interior, Duncan House (53006287455)](https://commons.wikimedia.org/wiki/File%3AInterior%2C_Duncan_House%2C_Polymath_Park%2C_Acme%2C_PA_-_53006287455.jpg) and
  `house-a` [Camp-Schweller House](https://commons.wikimedia.org/wiki/File%3ACamp-Schweller_House%2C_Main_Street%2C_Wellington%2C_OH_-_54431365212.jpg) by w_lemay, CC BY-SA 2.0;
  `room-d` [Sustainable Kitchen](https://commons.wikimedia.org/wiki/File%3ASustainable_Kitchen_-_Flickr_-_Jeremy_Levine_Design.jpg) by Jeremy Levine, CC BY 2.0;
  `sky-a` [A dip in the road in Färlev](https://commons.wikimedia.org/wiki/File%3AA_dip_in_the_road_in_F%C3%A4rlev.jpg) by W.carter, CC0.
  The three pictures and the clip in `media/` are changed from these photos (changes: dulled, cropped, scaled, corrected,
  recompressed as JPEG or GIF, captions added). `before-after.jpg`, `failure.jpg` and `clip.gif` use CC BY-SA 2.0 and
  CC BY 2.0 photos and are under CC BY-SA 2.0; `banding.jpg` uses the CC0 photo.

The code is under the [MIT licence](LICENSE).
