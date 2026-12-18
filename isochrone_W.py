#!/usr/bin/env python
"""Make a W isochrone -- the exact recipe behind the cluster panels, self-contained.

An isochrone is "all stars of one age". Building a good-looking one from an EEP-conditioned emulator is TWO steps, and
the quality comes from doing each in its well-conditioned direction:

  STEP 1  BACKBONE (age inversion).  For a target age, find at each EEP the initial MASS whose age equals it.
          Do it at FIXED EEP, where age falls monotonically with mass -- the well-conditioned direction. Solving the
          other way ("fix mass, find EEP") is nearly flat near the RGB tip and zig-zags. We bracket a sign change and
          BISECT, and keep only roots where age DECREASES through the target (real stars; ascending roots are spurious
          extrapolation), with the exact physical constraint that mass is strictly increasing with EEP along an
          isochrone. This is what stops the curve from spiking.  -> arrays (mass, eep)

  STEP 2  POSITION (the flow's MODE, not a sample).  W is a conditional normalising flow: for a context it is a whole
          probability density over (logTeff, logg, logL, logR, cHe, Mhe), not a point. We take the MODE -- push the
          centre of the base Gaussian (z = 0) back through the flow's inverse. It is deterministic, so there is NO
          sampling scatter; that is why the curve is smooth. (Drawing random samples and averaging is noisier and
          slightly biased.)  -> logTeff, logL at every backbone point

EEP conditioning is why none of this blows up: every (physics, EEP, mass) triple is a valid point by construction, so
there is no "dead star" extrapolation the way an age-conditioned emulator has past the tip.

Version differences (both reproduce the production code in dsee1/gen_iso.py + iso_eval.py):
  v14 (default)  EEP 202-1055 on the pyeep-1.4 grid (0.5 steps, 0.05 over EEP 202-240, 0.1 over 1017-1055) and the
                 gap tolerance tol=5: on the upper RGB the isochrone mass is flat to ~1e-4 Msun, so a root one or a few
                 mass steps above the running cap is kept and clamped (monotonicity anchored at the tip).
  v12            EEP 202-605, 280 evenly spaced EEPs, tol=0 (the October recipe).

  python isochrone_W.py --age 12.5 --plot iso.png                 # default physics, 12.5 Gyr, W v1.4
  python isochrone_W.py --age 12.5 --set FeH=-2.27 --out iso.npz  # metal-poor (M15-like)

  from isochrone_W import w_isochrone, WEmulator, AgeHead
  W, ah = WEmulator(), AgeHead()
  iso = w_isochrone(W, ah, W.fmt["label_default"], age_gyr=12.5)   # dict: eep, mass, log_Teff, log_L, ...
"""
from __future__ import annotations
import argparse, numpy as np, torch
from predict_W import WEmulator, AgeHead, DEFAULT_VERSION, MODELS


@torch.no_grad()
def central_mode(W, eep, mass, phys):
    """W's MODE (z = 0 through the inverse flow) at each (eep, mass); deterministic -> smooth. Returns a dict of the 6
    outputs in physical units."""
    out = W.predict(np.asarray(eep, float), np.asarray(mass, float), phys=phys, method="central")
    out.pop("EEP", None); out.pop("mass", None)
    return out


def eep_grid(ah, neep=280):
    """The EEP grid the backbone is solved on: the pyeep-1.4 grid for a 202-1055 age head, else neep even steps."""
    lo, hi = ah.eep_lo, ah.eep_hi
    if hi > 700:                                                  # v1.4 tags (gen_iso.eep_grid_v14)
        g = np.concatenate([np.arange(lo, hi, 0.5), np.arange(lo, 240, 0.05), np.arange(1017, hi, 0.1), [hi]])
        return np.unique(np.round(g, 4))
    return np.linspace(lo, hi, neep)


def age_inversion(ah, phys22, age_gyr, mlo=0.10, mhi=2.5, nm=1200, neep=280, nbis=44, eg=None, tol=0, chunk=256,
                  near_cap=True, tip_anchor=True):
    """At each EEP solve age(EEP, mass) = age_gyr for the mass. Returns (mass, eep), mass non-decreasing with EEP.
    Faithful port of the production routine (dsee1/gen_iso.build): bracket a DESCENDING root, bisect, enforce monotonic
    mass; tol > 0 keeps a root up to `tol` mass steps above the running cap (clamped) and anchors monotonicity at the tip.
    Two guards against spurious roots of an age head (added 2026-12-18, = gen_iso.build of 2026-12-14; they change
    nothing for the v6/v7/v8 heads on the 29 cluster sets and the DSEP4 test isochrones checked):
      near_cap    (tol > 0) a row whose best root below the cap is more than `tol` steps down but which has a root within
                  `tol` steps above it takes the near-cap root (clamped), instead of collapsing the cap onto a spurious
                  low-mass root;
      tip_anchor  the walk starts from the smallest tip root at or above the mass of a main-sequence row (EEP 250-420)
                  with a single root, not from the tip's largest root (a spurious high-mass root there sent whole giant
                  branches onto the wrong mass)."""
    phys22 = np.asarray(phys22, float)[:len(ah.theta)]
    tgt = np.log10(age_gyr * 1e9)
    eg = eep_grid(ah, neep) if eg is None else np.asarray(eg, float); neep = len(eg); mg = np.linspace(mlo, mhi, nm)
    F = np.concatenate([ah.log_age(np.repeat(eg[i:i + chunk], nm), np.tile(mg, len(eg[i:i + chunk])), phys22).reshape(-1, nm)
                        for i in range(0, neep, chunk)]) - tgt   # + = too old, - = too young
    desc = (F[:, :-1] > 0) & (F[:, 1:] <= 0)                      # age crosses the target going + -> - (a real star)
    sel = np.full(neep, -1, int); cap = nm - 2                    # walk EEP down from the tip; mass must not increase
    if tip_anchor:
        nr = desc.sum(1); one = np.nonzero((nr == 1) & (eg >= 250) & (eg <= 420))[0]; top = np.nonzero(nr > 0)[0]
        if len(one) and len(top):
            ja = np.nonzero(desc[one[np.argmin(np.abs(eg[one] - 300.0))]])[0][0]
            rt = np.nonzero(desc[top[-1]])[0]; up = rt[rt >= ja]
            if len(up) and up[0] != rt[rt <= cap][-1]: cap = up[0]
    for r in range(neep - 1, -1, -1):
        c0 = np.nonzero(desc[r])[0]; c = c0[c0 <= cap]
        a = c0[(c0 > cap) & (c0 <= cap + tol)]                    # just above the cap: keep (clamped below), cap unchanged
        if len(c) == 0:
            if len(a): sel[r] = a[0]
            continue
        if near_cap and len(a) and cap - c[-1] > tol:            # a far jump down vs a root at the cap: trust the cap
            sel[r] = a[0]; continue
        sel[r] = c[-1]; cap = c[-1]
    rows = np.nonzero(sel >= 0)[0]
    if len(rows) == 0:
        return np.array([]), np.array([])
    j = sel[rows]; e = eg[rows]; lo = mg[j].copy(); hi = mg[j + 1].copy(); flo = F[rows, j]
    for _ in range(nbis):                                         # ~44 halvings -> ~1e-13 in mass
        mid = 0.5 * (lo + hi); fm = ah.log_age(e, mid, phys22) - tgt
        same = np.sign(fm) == np.sign(flo)
        lo = np.where(same, mid, lo); hi = np.where(same, hi, mid); flo = np.where(same, fm, flo)
    m = 0.5 * (lo + hi)
    m = np.maximum.accumulate(m) if tol == 0 else np.minimum.accumulate(m[::-1])[::-1]   # tol > 0: anchor at the tip
    ok = (m > mlo + 1e-6) & (m < mhi - 1e-6)
    return m[ok], e[ok]


def w_isochrone(W, ah, phys, age_gyr, **kw):
    """The full isochrone: backbone (age inversion) + W's mode at each point. phys = 24-value label vector
    (label_header order); only the 22 physics entries are used, EEP/mass are filled per point. For a v1.4 age head the
    production defaults (pyeep-1.4 EEP grid, tol=5) are used unless given in kw."""
    if ah.eep_hi > 700:
        kw.setdefault("tol", 5)
    mass, eep = age_inversion(ah, phys[:22], age_gyr, **kw)
    iso = {"age_Gyr": float(age_gyr), "eep": eep, "mass": mass}
    if len(eep):
        iso.update(central_mode(W, eep, mass, phys))
    return iso


def plot_isochrone(iso, path, label=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.plot(iso["log_Teff"], iso["log_L"], "-", lw=1.8, label=label or f"W, {iso['age_Gyr']:.1f} Gyr")
    for mv in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):                    # mass ticks (pile up on the RGB -- mass degeneracy)
        if iso["mass"].min() <= mv <= iso["mass"].max():
            o = np.argsort(iso["mass"])
            x = np.interp(mv, iso["mass"][o], iso["log_Teff"][o]); y = np.interp(mv, iso["mass"][o], iso["log_L"][o])
            ax.scatter([x], [y], s=22, facecolor="white", edgecolor="C0", lw=1.3, zorder=5)
            ax.annotate(f"{mv:.1f}", (x, y), textcoords="offset points", xytext=(5, -9), fontsize=7)
    ax.invert_xaxis()                                            # HR convention: hot (high logTeff) on the LEFT
    ax.set_xlabel(r"$\log T_{\rm eff}$"); ax.set_ylabel(r"$\log L / L_\odot$"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--age", type=float, required=True, help="isochrone age in Gyr")
    ap.add_argument("--version", default=DEFAULT_VERSION, choices=sorted(MODELS), help="which W (default v14)")
    ap.add_argument("--age-head", default=None, help="age-head checkpoint (default: the version's, v1.4: age_head_v8.pt)")
    ap.add_argument("--set", nargs="*", default=[], help="physics overrides NAME=VALUE (names from the format label_header)")
    ap.add_argument("--neep", type=int, default=280, help="v12 only: number of EEPs (v14 uses the pyeep-1.4 grid)")
    ap.add_argument("--nmass", type=int, default=1200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="write the isochrone to an .npz")
    ap.add_argument("--plot", default=None, help="write a PNG of the isochrone")
    a = ap.parse_args()
    W = WEmulator(device=a.device, version=a.version); ah = AgeHead(a.age_head, device=a.device, version=a.version)
    phys = list(W.fmt.get("label_default", [0.0] * len(W.lh)))
    for kv in a.set:
        nm, val = kv.split("="); phys[W.lh.index(nm.strip())] = float(val)
    iso = w_isochrone(W, ah, phys, a.age, neep=a.neep, nm=a.nmass)
    if not len(iso["eep"]):
        print("# no isochrone: the age head found no valid mass at this age/physics"); return
    print(f"# W {a.version} isochrone, {a.age:.2f} Gyr, [Fe/H]={phys[0]:+.3f};  {len(iso['eep'])} points "
          f"(EEP {iso['eep'][0]:.0f}..{iso['eep'][-1]:.0f})")
    print("# EEP  mass  log_Teff  log_L  log_g  log_R")
    for i in range(0, len(iso["eep"]), max(1, len(iso["eep"]) // 25)):
        print(f"  {iso['eep'][i]:7.2f}  {iso['mass'][i]:.4f}  {iso['log_Teff'][i]:.4f}  {iso['log_L'][i]:+.4f}  {iso['log_g'][i]:+.3f}  {iso['log_R'][i]:+.3f}")
    if a.out:
        np.savez(a.out, **iso); print(f"# wrote {a.out}")
    if a.plot:
        plot_isochrone(iso, a.plot); print(f"# wrote {a.plot}")


if __name__ == "__main__":
    main()
