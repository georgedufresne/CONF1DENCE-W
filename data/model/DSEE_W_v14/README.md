# W v1.4 ("DSEE v2")

**W v1.4** is the EEP-conditioned DSEE emulator trained on the pyeep-1.4 EEP tags: a conditional neural spline flow
(zuko NSF). It is called "DSEE v2" in our write-ups. This is an **interim checkpoint**: 191 of the planned 350 GPU-hours,
taken on 2026-11-17. It will be replaced when training finishes.

| | |
|---|---|
| architecture | zuko NSF, 10 transforms, hidden `[256] x 10` (12.65 M parameters); needs **zuko 1.2.0** |
| inputs | 22 physics parameters + EEP + initial mass; 6 dead physics columns dropped -> 18 context values (`label_take`) |
| outputs | `log_Teff, log_g, log_L, log_R, center_he4, he_core_mass` |
| EEP tags | pyeep 1.4 (isochrone-toolbox, commit f830e66), EEP 202–1055 |
| format | `../../format/DSEE_mcdsep_eep14_format.json` (normalisation; required) |
| checkpoint | `W_v14.pt`, step 11,921,525, 191.0 GPU-h (model weights + config + provenance; optimizer state removed) |
| age heads | `age_head_v6.pt` (default), `age_head_v7.pt` (more accurate, see below) |

## EEPs (pyeep 1.4)

The same EEP number marks the same evolutionary stage in every track.

- **Primary points**, at fixed EEP numbers:

  | EEP | point |
  |---|---|
  | 202 | ZAMS |
  | 237–370 | central hydrogen at 0.95, 0.90, 0.80, … 0.10, 0.01 of its ZAMS value |
  | 454 | TAMS (X_c ≤ 1e-12) |
  | 626 | RGB base, the subgiant/giant knee (red giants only) |
  | 1017 | log(L_He/L) = −4 |
  | 1055 | log(L_He/L) = −2, the RGB tip |

- **Secondary points** are spaced evenly in a curvature-weighted arc length through the six normalised outputs, so
  EEPs crowd where the track bends.
- Stars that never become red giants (massive stars) end at the TAMS (454).

## Training

- **Data:**
  - The DSEP Monte Carlo grid in 839 parts.
  - Training: 755 parts, 5.14 M tracks, resampled uniform in EEP, 2.38e9 rows.
  - Validation: parts 357–398. Test: parts 399–419 and 818–838, never read in training.
- **Run:** 2 GH200 GPUs; batch 16,384 per GPU (32,768 a step); bf16; Adam, lr 1e-4 with cosine decay over the planned
  GPU-time; gradient clip 1.0.
- **Checkpoint choice:** this is the run's latest checkpoint, not its lowest-validation-loss one. Validation loss
  stopped improving after about 77 GPU-h, while the held-out accuracy kept improving.

## Accuracy (held-out data, this checkpoint)

**Per snapshot.** 185 random test tracks, 589,702 snapshots, mass-stratified, model given each snapshot's own EEP:

| 90th percentile of the absolute error | Δlog Teff | Δlog R | Δlog L | Δlog g | ΔAge |
|---|---|---|---|---|---|
| W v1.4 (this model) | 0.0015 | 0.010 | 0.015 | 0.020 | 0.83 % |
| published Table 3 of Ying et al. (2026), original DSEE | 0.006 | 0.048 | 0.075 | 0.096 | 1.06 % |

- ΔAge uses the paper's method: the nearest of 10,000 emulated models in the 5 shared outputs, with ages from
  `age_head_v6`.
- Six independent 185-track draws agree to about ±15 %.
- **Caution:** given the age instead of the EEP (through the age head), errors on the giant branch are large (log L
  0.8 dex at the 90th percentile). At fixed mass, age barely changes along the RGB. Isochrones avoid this by solving
  for the mass at each EEP (below).

**Isochrones.**
- M15 at 13 Gyr, against the published DSEP Monte Carlo isochrones of Ying et al. (2024, Zenodo 13998637): the median
  F606W − F814W colour agrees within 4 mmag from M_F606W = 0 to 7.5, against a 13–80 mmag spread across the physics
  sets. The sets compared are those whose published photometry uses the same bolometric corrections.
- Cluster isochrone tests, median RMS distance to the published isochrones (2026-11-17):

  | cluster | age | physics | RMS |
  |---|---|---|---|
  | NGC 6791 | 8 Gyr | default | 0.72 mdex |
  | 47 Tuc | 12 Gyr | default | 2.12 mdex |
  | M15 | 14 Gyr | the files' own | 1.01 mdex |

## Age heads

Both use the same calling convention (see `predict_W.AgeHead`). The EEP enters as (EEP − 202)/853, taken from the
head's own `eep_span`.

- **`age_head_v6.pt`**, the default:
  - MLP 512 × 5, trained on parts 0–356.
  - 90th-percentile age error 4.4 / 3.2 / 2.7 mdex on the turnoff / subgiant branch / RGB.
- **`age_head_v7.pt`**:
  - Huber loss, more data (parts 0–356 and 420–817).
  - About 40 % lower held-out age error: 2.3 / 1.9 / 1.6 mdex.
  - Cluster isochrones change by only ±0.1 mdex, but per-track ages at fixed age are clearly better.
  - Use it with `AgeHead("data/model/DSEE_W_v14/age_head_v7.pt")` or `isochrone_W.py --age-head ...`.

## Use

```bash
python predict_W.py --eep 202:1055:1 --mass 0.85                 # a 0.85 Msun track, default physics
python isochrone_W.py --age 12.5 --set FeH=-2.27 --plot iso.png  # a 12.5 Gyr isochrone
```

The bundle reproduces the production code (dsee1 `iso_eval` / `gen_iso`) exactly. On NGC 6791 at 8 Gyr the isochrone
masses, log Teff and log L agree to 0 (2,335 points).

## Caveats

- The training grid has **no real tracks below ~0.35 Msun**: those runs are one-row ZAMS stubs. Lower-main-sequence
  predictions there are extrapolations.
- Conductive opacity is stored as a perturbation in [−1, 1] (default 0.0). It is not a multiplier around 1, unlike the
  values in published varfeh files.
- Physics convention matters when comparing with published isochrones. M15's files match their own varfeh physics,
  while 47 Tuc's match the "effective" defaults that the isochrone code applies.
