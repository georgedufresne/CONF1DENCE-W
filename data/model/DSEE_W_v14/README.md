# W v1.4 ("DSEE v2"), checkpoint "W ext"

**W v1.4** is the EEP-conditioned DSEE emulator trained on the pyeep-1.4 EEP tags: a conditional neural spline flow
(zuko NSF). It is called "DSEE v2" in our write-ups. Since 2026-12-18 `W_v14.pt` holds **W ext**, the final model.
It replaces the interim 2026-11-17 checkpoint (191 GPU-h), which is still in this repository's history at commit
fcfac3c.

| | |
|---|---|
| architecture | zuko NSF, 10 transforms, hidden `[256] x 10` (12.65 M parameters); needs **zuko 1.2.0** |
| inputs | 22 physics parameters + EEP + initial mass; 6 dead physics columns dropped -> 18 context values (`label_take`) |
| outputs | `log_Teff, log_g, log_L, log_R, center_he4, he_core_mass` |
| EEP tags | pyeep 1.4 (isochrone-toolbox, commit f830e66), EEP 202–1055 |
| format | `../../format/DSEE_mcdsep_eep14_format.json` (normalisation; required) |
| checkpoint | `W_v14.pt` = W ext, step 23,894,575, ~541 GPU-h (model weights + config + provenance; optimizer state removed) |
| age heads | **`age_head_v8.pt` (default since 2026-12-18)**, `age_head_v7.pt`, `age_head_v6.pt` (the default before) |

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
- **Stages:**
  1. The long run: 2 GH200 GPUs, bf16, batch 32,768, Adam with cosine lr from 1e-4, 350 GPU-h.
  2. A 1-hour fp32 fine-tune. bf16 had capped the model: validation NLL went from −36 to −44 within minutes.
  3. A 48-hour, 4-GPU fp32 continuation, cosine lr from 1e-5 to 1e-6.
- **Checkpoint choice:** the final snapshot. It was picked on validation (the central prediction's median error),
  where it tied the run's lowest-validation-loss snapshot.
- **Saturation:** a later warm restart gained only 0.7 % on validation and 0.8 % on the test shards (2026-12-14), so W
  is saturated on this grid.

## Accuracy (held-out data)

**Per point.** On the test shards (parts 399, 405, 412, 419, every 480th row: 152,424 rows), the model is given each
row's own physics, EEP and mass. Median absolute error of the central prediction [mdex]:

| | MS | turnoff | SGB | RGB | tip |
|---|---|---|---|---|---|
| log Teff | 0.12 | 0.21 | 0.50 | 0.31 | 0.20 |
| log L | 0.51 | 0.73 | 0.82 | 2.94 | 0.99 |

**Isochrones.** 115 published DSEP isochrones (29 physics sets × 1/5/9/12/14 Gyr, not in the training grid), built
with `isochrone_W.py` and age head v8:
- the per-isochrone RMS HR-plane distance to the published points has a median of 0.94 mdex and a 90th percentile of
  2.13;
- about 0.9 mdex of that is a systematic offset between the training grid and the published code version, shared by
  every emulator we trained.

## Age heads and masses along isochrones (read this for star-count work)

W predicts a star's position along a track at a given EEP. An isochrone needs the MASS at each EEP for a given age.
`isochrone_W.py` gets it by inverting an age head, (physics, mass, EEP) → log age.

**Fits that use star counts depend on this mass.** Synthetic-CMD fits, luminosity functions and number ratios weight
each point by the IMF times the mass interval along the isochrone. After the turnoff the mass changes by only ~3 % up
to 1.5 dex above it. So a 0.2 % mass error is almost invisible in the HR plane but moves the post-turnoff counts by
several percent, and with them the fitted age.

**Measured on 78 DSEP test isochrones of 9–14 Gyr** (2026-12-19; W ext with each head; the production builder).
- **What the comparison counts:** the Salpeter count ratio N(turnoff → L_TO + 1.5 dex) / N(upper main sequence), and
  the turnoff-to-giant-branch mass span, each against the published isochrone.

  | | count ratio | mass span | mass at fixed L, [Fe/H] < −1.5 | mass at fixed L, [Fe/H] ≥ −0.5 |
  |---|---|---|---|---|
  | median signed difference | −2.2 % | −2.2 % | −0.3 % | +0.5 % |
  | 90th percentile of the absolute difference | ~5 % | ~6.5 % | | |

- **These differences barely depend on the age head.**
  - v6, v8 and the newer heads give nearly the same numbers.
  - Their per-isochrone errors are strongly correlated (r = 0.80 between v6 and v8, 0.96 between v8 and a v10
    ensemble).
- **So they come from W and its training grid** versus the published DSEP version (different code version and physics
  conventions), **not from the age head.**
- A better age head does not remove them.
- **Treat star-count ages from the emulator as carrying this systematic.** Check them against real tracks of the code
  version you compare with.
- **Correction:** the first version of this section (2026-12-18) read a 2–3 Gyr bias for v6 off a single test
  isochrone. The full study does not support it.

**The three heads:**
- **v8** (default): a 512 × 5 MLP; 90th-percentile age error at the turnoff / SGB / RGB 1.96 / 1.64 / 1.37 mdex on
  validation.
- **v7:** about 15 % less accurate than v8.
- **v6:** about twice v8's error in age. Kept for reproducing older results.

**`AgeHead` reads every head type** our pipeline produces: plain MLPs (v4–v7), "v8", "v9", ensembles and boosted heads.
Pass any checkpoint with `AgeHead("path/to/head.pt")` or `isochrone_W.py --age-head path/to/head.pt`.

## The isochrone builder

`isochrone_W.age_inversion` is a faithful port of the production routine `dsee1/gen_iso.build`. It brackets a
descending root of age(mass) − target at each EEP, bisects it, and keeps mass non-decreasing along the isochrone.

**Two guards were added on 2026-12-18.** Both are on by default, and both change nothing for v6, v7 or v8 on the 29
cluster sets and the test isochrones checked.
- **`near_cap`:** a spurious low-mass root high on the giant branch can no longer cap the mass for every lower EEP.
- **`tip_anchor`:** the walk starts from the tip root consistent with the main sequence, not the tip's largest root.

**Why they matter for newer heads:** without the guards, single heads of later generations dropped whole sections of
some isochrones, at 4–92 mdex RMS. With them they match v8.

## Use

```bash
python predict_W.py --eep 202:1055:1 --mass 0.85                 # a 0.85 Msun track, default physics
python isochrone_W.py --age 12.5 --set FeH=-2.27 --plot iso.png  # a 12.5 Gyr isochrone (age head v8)
```

**Check against the production code** (dsee1 `iso_eval` / `gen_iso`), 2026-12-18: on two DSEP test isochrones (5 and
12 Gyr) the isochrone EEPs, masses, log Teff and log L are identical. Ages are identical for every head type.

## Caveats

- The training grid has **no real tracks below ~0.35 Msun**: those runs are one-row ZAMS stubs. Lower-main-sequence
  predictions there are extrapolations.
- **Core overshooting and the high-temperature opacity are not applied** in the training grid. They are among the 22
  inputs but have no effect.
- Conductive opacity is stored as a perturbation in [−1, 1] (default 0.0). It is not a multiplier around 1, unlike the
  values in published varfeh files.
- Physics convention matters when comparing with published isochrones. M15's files match their own varfeh physics,
  while 47 Tuc's match the "effective" defaults that the isochrone code applies.
