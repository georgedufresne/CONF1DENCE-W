#!/usr/bin/env python
"""Stand-alone loader and predictor for the W emulator (EEP-conditioned DSEE flow, "DSEE v2").

W is a conditional neural spline flow (zuko NSF, 10 transforms x [256]*10). It maps
  22 stellar physics parameters + EEP + initial mass  ->  log_Teff, log_g, log_L, log_R, central He4, He-core mass
Two trained versions ship with this bundle (`version=`):
  "v14" (default)  W v1.4: pyeep-1.4 EEP tags (EEP 202-1055, ZAMS -> RGB tip), the long run (data/model/DSEE_W_v14/)
  "v12"            W on the pyeep-1.2 tags (EEP 202-605), the October model (data/model/DSEE_W_eep/)
The EEP numbering differs between the two, so always pair a model with its own format and age head (done for you).

This file depends only on torch, zuko, numpy (NOT on the CONF1DENCE package internals), so it runs anywhere those three
are installed. The normalisation below is copied verbatim from CONF1DENCE.utils.helper.data_transform, and the model is
built exactly as dsee1/iso_panels.py builds it (including the --label-drop column selection W trained with).

  # central prediction along a mass's track at a grid of EEPs, default physics (v1.4: EEP 202..1055):
  python predict_W.py --eep 202:1055:1 --mass 0.85
  # a whole mass grid:
  python predict_W.py --eep 300,454,626,1017 --mass 0.6,0.8,1.0 --out pred.npz
  # your own physics (named overrides; everything else from the format's label_default):
  python predict_W.py --eep 400 --mass 1.0 --set FeH=-1.0 "Mixing Length=1.9"
  # the older pyeep-1.2 model:
  python predict_W.py --version v12 --eep 202:605:1 --mass 0.85

As a library:
  from predict_W import WEmulator
  W = WEmulator()                                  # W v1.4 (version="v12" for the older model)
  out = W.predict(eep=[300, 454, 626], mass=0.8)   # dict: log_Teff, log_L, ... (central predictions)
"""
from __future__ import annotations
import argparse, json, os, sys, warnings
import numpy as np, torch, zuko
from torch import nn

# W was trained with zuko 1.2.0. The spline-flow (NSF) parameterisation differs between zuko versions, so a DIFFERENT
# version loads these exact weights WITHOUT error yet produces wrong predictions ("valid-looking but bad" isochrones).
# This is the usual cause of bad output from this package -- pin the version: pip install "zuko==1.2.0".
_ZUKO_OK = "1.2.0"
if zuko.__version__ != _ZUKO_OK and os.environ.get("W_IGNORE_ZUKO") != "1":
    warnings.warn(f"\n*** W needs zuko=={_ZUKO_OK} but you have zuko {zuko.__version__}. The flow will load but give WRONG "
                  f"results. Run:  pip install \"zuko=={_ZUKO_OK}\"  (set W_IGNORE_ZUKO=1 to override). ***\n", stacklevel=2)

HERE = os.path.dirname(os.path.abspath(__file__))
_M = os.path.join(HERE, "data", "model"); _F = os.path.join(HERE, "data", "format")
MODELS = {
    "v14": dict(ckpt=os.path.join(_M, "DSEE_W_v14", "W_v14.pt"), fmt=os.path.join(_F, "DSEE_mcdsep_eep14_format.json"),
                age=os.path.join(_M, "DSEE_W_v14", "age_head_v6.pt"), eep=(202.0, 1055.0)),
    "v12": dict(ckpt=os.path.join(_M, "DSEE_W_eep", "best_rmse.pt"), fmt=os.path.join(_F, "DSEE_mcdsep_eep_format.json"),
                age=os.path.join(_M, "DSEE_W_eep", "age_head_v4.pt"), eep=(202.0, 605.0)),
}
DEFAULT_VERSION = "v14"
DEF_CKPT, DEF_FMT, DEF_AGE = (MODELS[DEFAULT_VERSION][k] for k in ("ckpt", "fmt", "age"))


# --- normalisation (verbatim from CONF1DENCE.utils.helper.data_transform; only the scalers this format uses) --------
def _norm_col(col, scaler, p):
    if scaler in ("None", None):        return col
    if scaler == "linear_rescale":      return (col - p[0]) / (p[1] - p[0])
    if scaler == "normal":              return (col - p[0]) / p[1]
    if scaler == "log_rescale":         return (np.log10(np.clip(col, 1e-10, None)) - p[0]) / (p[1] - p[0])
    raise ValueError(f"input scaler {scaler!r} not supported by this stand-alone file")


def _inv_col(col, scaler, p):
    if scaler == "linear_rescale":      return col * (p[1] - p[0]) + p[0]
    if scaler == "log_rescale":         return np.power(10.0, col * (p[1] - p[0]) + p[0])
    if scaler == "normal":              return col * p[1] + p[0]
    if scaler in ("None", None):        return col
    raise ValueError(f"output scaler {scaler!r} not supported by this stand-alone file")


class WEmulator:
    def __init__(self, ckpt=None, fmt=None, device="cpu", version=DEFAULT_VERSION):
        self.version = version
        ckpt = ckpt or MODELS[version]["ckpt"]; fmt = fmt or MODELS[version]["fmt"]
        self.dev = torch.device(device)
        self.fmt = json.load(open(fmt))
        ck = torch.load(ckpt, map_location=self.dev, weights_only=False)
        c = ck["config"]
        assert c.get("arch", "nsf") == "nsf", "this loader is for the NSF emulator (W); fm models load differently"
        self.cfg = c
        flow = zuko.flows.NSF(features=c["n_features"], context=c["n_context"],
                              transforms=c["transforms"], hidden_features=[c["hidden"]] * c["hidden_layers"])
        flow.load_state_dict({k[5:] if k.startswith("flow.") else k: v for k, v in ck["model"].items()})
        flow.to(self.dev).eval()
        self.flow = flow
        self.take = c.get("label_take")                 # the 18 of 24 context columns W trained on (--label-drop)
        self.step = ck.get("global_step", 0)
        self.provenance = ck.get("provenance", {})
        self.lh = self.fmt["label_header"]; self.dh = self.fmt["data_header"]
        self.eep_range = tuple(self.fmt["label_scale"][self.lh.index("EEP")])      # the trained EEP span

    def _context(self, phys, eeps, masses):
        """Full 24-column normalised context (then sliced to label_take), exactly as iso_panels.encode()."""
        eeps = np.asarray(eeps, float); masses = np.asarray(masses, float); n = len(eeps)
        cols = []
        for k, (nm, sc, sp) in enumerate(zip(self.lh, self.fmt["label_scaler"], self.fmt["label_scale"])):
            if nm in ("Age", "EEP"):   v = eeps
            elif nm == "mass":         v = masses
            else:                      v = np.full(n, phys[k], float)
            cols.append(_norm_col(v, sc, sp)[:, None])
        ctx = np.hstack(cols).astype(np.float32)
        if self.take:
            ctx = ctx[:, self.take]
        return torch.from_numpy(ctx).to(self.dev)

    def _physical(self, z):
        return {nm: _inv_col(np.clip(z[:, j], -0.5, 1.5), sc, sp)
                for j, (nm, sc, sp) in enumerate(zip(self.dh, self.fmt["data_scaler"], self.fmt["data_scale"]))}

    @torch.no_grad()
    def predict(self, eep, mass, phys=None, method="central", n_samples=101, raw=False):
        """Prediction at each (eep, mass). phys: 24-vector in label_header order (physics columns used; EEP/mass positions
        ignored); default = the format's label_default. Returns {output_name: array} in physical units.

        method="central" (default): the flow's mode, the base Gaussian's centre (z = 0) pushed through the inverse
            flow. Deterministic; this is what all our v1.4 tests and isochrones use.
        method="medoid": the medoid of n_samples random draws (the October default).
        raw=True: the full sample cloud, {name: (N, n_samples)} (the flow is a conditional density, not a point)."""
        eep = np.atleast_1d(np.asarray(eep, float)); mass = np.atleast_1d(np.asarray(mass, float))
        if mass.size == 1 and eep.size > 1: mass = np.full(eep.shape, mass[0])
        if phys is None: phys = list(self.fmt.get("label_default", [0.0] * len(self.lh)))
        ctx = self._context(phys, eep, mass)
        if raw:
            s = self.flow(ctx).sample((n_samples,)).permute(1, 0, 2).cpu().numpy()
            return {nm: _inv_col(s[:, :, j].reshape(-1), sc, sp).reshape(s.shape[0], s.shape[1])
                    for j, (nm, sc, sp) in enumerate(zip(self.dh, self.fmt["data_scaler"], self.fmt["data_scale"]))}
        if method == "central":
            z = self.flow(ctx).transform.inv(torch.zeros(len(ctx), self.cfg["n_features"], device=self.dev)).cpu().numpy()
        elif method == "medoid":
            s = self.flow(ctx).sample((n_samples,)).permute(1, 0, 2)
            pick = torch.cdist(s, s).sum(-1).argmin(-1)
            z = s[torch.arange(s.shape[0]), pick].cpu().numpy()
        else:
            raise ValueError("method must be 'central' or 'medoid'")
        out = self._physical(z)
        out["EEP"] = eep.astype(float); out["mass"] = mass.astype(float)
        return out


class AgeHead:
    """Stellar age for the W emulator: W predicts a star's POSITION along a track, this gives the matching log age.

    It is a plain MLP (SiLU) with this EXACT input/output convention -- the one thing you must get right:

      input x (length 24) =
          [ (theta[i] - mu[i]) / sd[i]  for the 22 physics params, in label_header[:22] order ]   # physics FIRST,
          + [ (mass - 0.1) / 3.9 ]                                                                 # standardised by the
          + [ (EEP - lo) / (hi - lo) ]   with (lo, hi) = the head's eep_span                     # head's OWN mu/sd,
      output  = net(x) * ys + ym   =   log10(age / years)                                          # then mass, then EEP

    eep_span is (202, 1055) for the v1.4 heads (v6, v7) and (202, 605) for the older v4 head (which predates the key).
    mu, sd, ys, ym, the 22 physics names (`theta`) and the MLP shape (`layers`, `hidden`) all live in the checkpoint.
    The usual mistake is to feed raw or format-normalised physics instead of (theta-mu)/sd: the net then sees ~its mean
    and returns ~10**ym for every star, which looks monotonic but is wrong by ~10x. EEP and mass go at the END.
    (theta == label_header[:22], so the physics vector is the same one predict_W uses.)
    """

    def __init__(self, ckpt=None, device="cpu", version=DEFAULT_VERSION):
        ckpt = ckpt or MODELS[version]["age"]
        self.dev = torch.device(device)
        ck = torch.load(ckpt, map_location=self.dev, weights_only=False)
        d = len(ck["theta"]) + 2; L = []
        for _ in range(ck["layers"]):
            L += [nn.Linear(d, ck["hidden"]), nn.SiLU()]; d = ck["hidden"]
        L.append(nn.Linear(ck["hidden"], 1))
        net = nn.Sequential(*L); net.load_state_dict(ck["state_dict"]); net.to(self.dev).eval()
        self.net = net; self.theta = list(ck["theta"])
        self.mu = np.asarray(ck["mu"], float); self.sd = np.asarray(ck["sd"], float)
        self.ys = float(ck["ys"]); self.ym = float(ck["ym"])
        self.eep_lo, self.eep_hi = (float(x) for x in ck.get("eep_span", (202.0, 605.0)))

    @torch.no_grad()
    def log_age(self, eep, mass, phys22):
        """log10(age/years). phys22: the 22 physics values in label_header[:22] order (predict_W's phys[:22])."""
        eep = np.atleast_1d(eep).astype(float); mass = np.atleast_1d(mass).astype(float)
        if mass.size == 1 and eep.size > 1: mass = np.full(eep.shape, mass[0])
        T = np.tile(np.asarray(phys22, float)[:len(self.theta)], (len(eep), 1))
        X = np.hstack([(T - self.mu) / self.sd,
                       ((mass - 0.1) / 3.9)[:, None],
                       ((eep - self.eep_lo) / (self.eep_hi - self.eep_lo))[:, None]]).astype(np.float32)
        return self.net(torch.from_numpy(X).to(self.dev)).squeeze(-1).cpu().numpy() * self.ys + self.ym

    def age_gyr(self, eep, mass, phys22):
        return 10.0 ** self.log_age(eep, mass, phys22) / 1e9


def _parse_grid(s):
    if ":" in s:
        a, b, st = (s.split(":") + ["1"])[:3]; return np.arange(float(a), float(b) + 1e-9, float(st))
    return np.array([float(x) for x in s.split(",")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=DEFAULT_VERSION, choices=sorted(MODELS), help="which W (default v14)")
    ap.add_argument("--ckpt", default=None); ap.add_argument("--fmt", default=None)
    ap.add_argument("--eep", required=True, help="EEP grid: 'a:b:step' or comma list (v14: 202..1055, v12: 202..605)")
    ap.add_argument("--mass", required=True, help="mass(es) in Msun: one value, or a comma list matching --eep")
    ap.add_argument("--set", nargs="*", default=[], help="physics overrides NAME=VALUE (names from the format label_header)")
    ap.add_argument("--method", default="central", choices=["central", "medoid"])
    ap.add_argument("--n-samples", type=int, default=101); ap.add_argument("--device", default="cpu")
    ap.add_argument("--age", action="store_true", help="also report log age from the version's age head")
    ap.add_argument("--out", default=None, help="write an .npz of the predictions")
    a = ap.parse_args()
    W = WEmulator(a.ckpt, a.fmt, a.device, version=a.version)
    phys = list(W.fmt.get("label_default", [0.0] * len(W.lh)))
    for kv in a.set:
        nm, val = kv.split("="); phys[W.lh.index(nm.strip())] = float(val)
    eeps = _parse_grid(a.eep); masses = _parse_grid(a.mass)
    if masses.size == 1: masses = np.full(eeps.shape, masses[0])
    if eeps.size == 1 and masses.size > 1: eeps = np.full(masses.shape, eeps[0])
    lo, hi = W.eep_range
    if eeps.min() < lo or eeps.max() > hi:
        warnings.warn(f"EEP outside the trained range {lo:.0f}-{hi:.0f} of W {a.version}: those points are extrapolated")
    out = W.predict(eeps, masses, phys=phys, method=a.method, n_samples=a.n_samples)
    cols = ["EEP", "mass"] + W.dh
    if a.age:
        ah = AgeHead(device=a.device, version=a.version)
        out["log_age"] = ah.log_age(eeps, masses, phys[:22]); out["age_Gyr"] = 10.0 ** out["log_age"] / 1e9
        cols += ["log_age", "age_Gyr"]
    print(f"# W {a.version} (step {W.step:,}); {len(eeps)} points; {a.method} predictions"
          + ("; log_age = log10(age/yr)" if a.age else ""))
    print("# " + "  ".join(cols))
    for i in range(len(eeps)):
        print("  ".join(f"{out[k][i]:+.4f}" for k in cols))
    if a.out:
        np.savez(a.out, **out); print(f"# wrote {a.out}")


if __name__ == "__main__":
    main()
