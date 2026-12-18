# CONF1DENCE + W emulator

A self-contained copy of the CONF1DENCE package **with the W emulator added**, meant to be dropped onto another
machine. It does **not** modify the original CONF1DENCE working copy; this is a separate bundle.

W is the EEP-conditioned DSEE emulator, a conditional neural spline flow. It maps 22 stellar physics parameters + an EEP
(equivalent evolutionary point) + the initial mass to `log_Teff, log_g, log_L, log_R, central He4, He-core mass`.

## Two versions

| `version` | model | EEP tags / range | weights | age head |
|---|---|---|---|---|
| **`v14`** (default) | **W v1.4 ("DSEE v2"), checkpoint "W ext"**: the final model, ~541 GPU-h (2026-12-08) | pyeep 1.4, EEP 202–1055 (ZAMS → RGB tip) | `data/model/DSEE_W_v14/W_v14.pt` | **`age_head_v8.pt`** (v6, v7 kept) |
| `v12` | W on the pyeep-1.2 tags (October 2026) | pyeep 1.2, EEP 202–605 | `data/model/DSEE_W_eep/best_rmse.pt` | `age_head_v4.pt` |

The two use different EEP numbering, so a model always goes with its own format file and age head. `version=` does
that for you. Details, accuracy and caveats: `data/model/DSEE_W_v14/README.md` (v1.4) and
`data/model/DSEE_W_eep/README.md` (v1.2).

## What's here

```
predict_W.py                         stand-alone loader + predictor (only needs torch, zuko, numpy)
isochrone_W.py                       fixed-age isochrones, the exact production recipe
data/model/DSEE_W_v14/               W v1.4: W_v14.pt (W ext), age_head_v8.pt (default), _v7, _v6, config.json, README.md
data/model/DSEE_W_eep/               W (pyeep 1.2): best_rmse.pt, age_head_v4.pt, config.json, README.md
data/format/DSEE_mcdsep_eep14_format.json   normalisation for v1.4 (required)
data/format/DSEE_mcdsep_eep_format.json     normalisation for v1.2 (required)
CONF1DENCE/ setup.py README.md LICENSE    the package source (pip-installable), for the rest of the pipeline
scripts/dsee_train/                  the trainer (train_dsee.py, flow_matching.py, shard_dataset.py), for reproducibility
```
The large original models (OG, etc.) and the raw shards are **not** included, only W.

> **Version note:** W was trained with **zuko 1.2.0**. A different zuko version loads the same weights without error
> but produces WRONG curves ("valid-looking but bad" isochrones). This is the usual cause of bad output. Check with
> `python -c "import zuko; print(zuko.__version__)"`; if it is not 1.2.0, run `pip install "zuko==1.2.0"`.

## Use it (no install needed for prediction)

```bash
pip install torch "zuko==1.2.0" numpy          # the only requirements for predict_W.py
python predict_W.py --eep 202:1055:1 --mass 0.85                      # W v1.4: a 0.85 Msun track, default physics
python predict_W.py --eep 300,454,626,1017 --mass 0.8 --age           # + ages from the age head
python predict_W.py --eep 400 --mass 1.0 --set FeH=-1.0 "Mixing Length=1.9"   # your own physics
python predict_W.py --version v12 --eep 202:605:1 --mass 0.85         # the older pyeep-1.2 W
```

As a library:
```python
from predict_W import WEmulator, AgeHead
W = WEmulator()                                   # W v1.4 (WEmulator(version="v12") for the older one)
out = W.predict(eep=[300, 454, 626], mass=0.8)    # dict of central predictions: out["log_Teff"], out["log_L"], ...
age = AgeHead().age_gyr([300, 454, 626], 0.8, W.fmt["label_default"][:22])
```

`predict()` returns the **central** prediction by default: the flow's mode, i.e. the base Gaussian's centre pushed
through the inverse flow. It is deterministic, and all our v1.4 tests and isochrones use it.
- `method="medoid"` gives the medoid of random draws, the default before 2026-11-18.
- `raw=True` gives the full sample cloud (the flow is a conditional density, not a point estimate).

## Update 2026-12-18: final W, better age head (important for star-count fits)

- **W:** `W_v14.pt` is now **W ext**, the final W v1.4 model, replacing the interim 11-17 checkpoint.
- **Age head:** the default is now **`age_head_v8.pt`** (was v6). The age head sets the MASS at each isochrone point.
  - v6's mass errors (~0.2–0.5 %) are tiny in the HR plane but skew post-turnoff star counts.
  - On an M30-like test isochrone that biased synthetic-CMD-style ages ~2–3 Gyr OLD; v8 cuts it to under ~1 Gyr.
  - Redo star-count ages made with the old default. Details: `data/model/DSEE_W_v14/README.md`.
- **Builder:** `isochrone_W.py` has two guards against spurious age-head roots (no change for v6–v8).
- **Head types:** `AgeHead` loads every head type of the pipeline (v4–v9, ensembles, boosted heads).

## Make an isochrone

`isochrone_W.py` builds a fixed-age isochrone with the exact recipe behind our cluster figures: an age-inversion
backbone (solve for the mass at each EEP), then the flow's mode. The file's docstring explains why each step is done the
way it is.

```bash
python isochrone_W.py --age 12.5 --set FeH=-2.27 --plot iso.png     # metal-poor, 12.5 Gyr, W v1.4
python isochrone_W.py --age 12.5 --age-head data/model/DSEE_W_v14/age_head_v6.pt --out iso.npz   # an older head
```
```python
from isochrone_W import w_isochrone, WEmulator, AgeHead
W = WEmulator(); iso = w_isochrone(W, AgeHead(), W.fmt["label_default"], age_gyr=12.5)   # dict: eep, mass, log_Teff, ...
```

Checked 2026-12-18 (W ext, age head v8): this reproduces the production pipeline exactly. On two DSEP test isochrones (5 and
12 Gyr) the EEPs, masses, log Teff and log L are identical.

## Install the full package (optional)

To use the rest of the CONF1DENCE pipeline on the new machine:
```bash
pip install -e .          # from this directory (reads setup.py)
```

## Notes

- **EEP ranges.**
  - v1.4: 202–1055. 202 = ZAMS, 454 = TAMS, 626 = RGB base, 1017 = start of He burning (log(L_He/L) = −4),
    1055 = RGB tip.
  - v1.2: 202–605. 491 = RGB base, 580+ = upper giant branch.
- **Physics inputs** are named in the format's `label_header`. `label_default` gives sensible defaults, and
  `--set NAME=VALUE` overrides individual ones.
- **Dropped inputs.** W drops 6 physics columns that don't affect the tracks. `predict_W.py` handles that
  automatically: it builds the full 24-column context and selects the 18 W uses (`label_take` in the checkpoint).
