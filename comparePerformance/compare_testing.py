#!/usr/bin/env python3
"""Compare DeepCore models on the same windows, from the prediction files written by
DeepCore_testing_pytorch.py --predict (DeepCore_prediction_ev<N>.npz, one directory per model).

  python3 compare_testing.py --input "/eos/.../test/*.root" --maxEvents 3000 \\
      test_scale1/DeepCore_prediction_ev2400.npz:"jetPtScale=1" \\
      test_scale1e-3/DeepCore_prediction_ev2400.npz:"jetPtScale=1e-3" --out compare_testing.pdf

--input / --maxEvents / --cycles must be the same as for the --predict runs (same windows, same order).
Per model it prints, with the DeepCore 2.2 probability thresholds of DeepCore_testing_pytorch.py:
  efficiency   fraction of true track crossing points (TCPs) whose own pixel/overlap slot passes the threshold
  fake frac.   fraction of predictions above threshold with no true TCP within +-dx, +-dy pixels (any slot)
  pred./window predictions above threshold per window
  residuals    median and 68% half-width of (prediction - target) for x, y [um], eta, phi, and pT (relative)
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deepcore_common as dc

PROB_THR, DTH, DTH1 = 0.7, [0.0, 0.15, 0.3], [0.1, 0.05, 0.0]   # as in DeepCore_testing_pytorch.py
NAMES = ["x [um]", "y [um]", "eta", "phi", "pT (rel.)"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("preds", nargs="+", help="prediction .npz[:label]")
ap.add_argument("--input", required=True)
ap.add_argument("--maxEvents", type=int, default=-1)
ap.add_argument("--cycles", default="latest", choices=["all", "latest"])
ap.add_argument("--layNum", type=int, default=4)
ap.add_argument("--geometry", default="phase2", choices=["phase2", "phase1"])
ap.add_argument("--matchX", type=int, default=2, help="fake definition: no true TCP within +-matchX pixels in x")
ap.add_argument("--matchY", type=int, default=1, help="... and +-matchY pixels in y")
ap.add_argument("--probThr", default=str(PROB_THR),
                help="base probability threshold, one value or one per model (comma list), e.g. 0.75,0.7,0.7")
ap.add_argument("--ptBins", default="0,1,2,3,5,10,20,50,1e9", help="true-pT bin edges [GeV] for the pT study")
ap.add_argument("--qopErr", type=float, default=0.15,
                help="sigma(q/pT) of the seed [1/GeV] to compare with (DeepCoreSeedGeneratorPhase2 seedErrors[0] = 0.15^2)")
ap.add_argument("--flat", action="store_true",
                help="one flat threshold (--probThr) for every slot and window, as DeepCoreSeedGeneratorPhase2 with its "
                     "defaults (probThr = 0.85, all probThrDelta* = 0); without it the DeepCore 2.2 offsets are added")
ap.add_argument("--perWindow", action="store_true",
                help="layer-2 / layer-1,3,4 'empty' flags per window (no charge anywhere in the window), as in CMSSW "
                     "(Run-3 DeepCoreSeedGenerator and DeepCoreSeedGeneratorPhase2); default: per pixel")
ap.add_argument("--l2Radius", type=int, default=0,
                help="per-pixel layer-2 check: a pixel counts as 'layer 2 not empty' if layer 2 has charge within "
                     "+-l2Radius pixels in x and y (0 = the pixel itself); ignored with --perWindow")
ap.add_argument("--targetLayer", type=int, default=2, choices=[2, 3], help="which target layer to evaluate: 2 (default) or 3 (two-layer DeepCore: the layer-3 outputs against trackPar_L3 / trackProb_L3; the 'layer 2 empty' threshold offsets then test image layer 3, the target layer, and 'layers 1, 3, 4 empty' tests layers 1, 2, 4)")
ap.add_argument("--out", default="compare_testing.pdf")
a = ap.parse_args()

geo = dc.GEOMETRY[a.geometry]
data = dc.load_arrays(dc.tree_sources(a.input, a.cycles), a.layNum, True, a.maxEvents, target_layer=a.targetLayer)
TL = a.targetLayer - 1                          # image layer of the targets (1 = layer 2, 2 = layer 3)
OTHER = [l for l in range(4) if l != TL]        # the other three layers
inp, tgt, tprob = data["cluster_measured"], data["trackPar"], data["trackProb"]
n = len(inp)
print("windows:", n)

# per-slot thresholds of DeepCore 2.2 (higher if layer 2 is empty or layers 1, 3, 4 are empty).
# Only the two boolean masks are kept; the float threshold is built chunk by chunk below,
# so no full-size float64 threshold array (and no per-model temporary copy of it) is ever made.
l2off = ~(inp[..., TL] > 1e-4)                                                    # [N, X, Y] bool
if a.l2Radius > 0 and not a.perWindow:  # dilate the layer-2 occupancy by +-l2Radius pixels
    occ = ~l2off
    dil = occ.copy()
    R = a.l2Radius
    for dx in range(-R, R + 1):
        for dy in range(-R, R + 1):
            if dx == 0 and dy == 0:
                continue
            xs, xd = (slice(0, occ.shape[1] - dx), slice(dx, None)) if dx >= 0 else (slice(-dx, None), slice(0, dx))
            ys, yd = (slice(0, occ.shape[2] - dy), slice(dy, None)) if dy >= 0 else (slice(-dy, None), slice(0, dy))
            dil[:, xd, yd] |= occ[:, xs, ys]
    l2off = ~dil
    del occ, dil
l134off = ~np.any(inp[..., OTHER] > 1e-4, axis=3) if a.layNum >= 4 else np.zeros_like(l2off)
if a.perWindow:  # one flag per window, broadcast to all its pixels (no copy)
    l2off = np.broadcast_to(l2off.all(axis=(1, 2))[:, None, None], l2off.shape)
    l134off = np.broadcast_to(l134off.all(axis=(1, 2))[:, None, None], l134off.shape)
    print("empty-layer flags per window: layer 2 empty in %.1f%%, layers 1,3,4 empty in %.1f%% of the windows"
          % (100 * l2off[:, 0, 0].mean(), 100 * l134off[:, 0, 0].mean()))
thr0 = [float(x) for x in a.probThr.split(",")]
if len(thr0) not in (1, len(a.preds)):
    sys.exit("--probThr: give one value or one per model")
thr0 = thr0 * len(a.preds) if len(thr0) == 1 else thr0
DTH_A, DTH1_A = np.asarray(DTH, np.float32), np.asarray(DTH1, np.float32)
L2_OFF = np.float32(0.3)
if a.flat:  # CMSSW-like: no per-slot or missing-layer offsets
    DTH_A, DTH1_A, L2_OFF = np.zeros_like(DTH_A), np.zeros_like(DTH1_A), np.float32(0.)
print("thresholds:", "flat" if a.flat else "DeepCore 2.2 (base + per-slot/missing-layer offsets)", "base", thr0)

def thr_at(sl, extra):
    """DeepCore 2.2 threshold for the windows/pixels selected by sl, shape [..., slots]."""
    return DTH_A + L2_OFF * l2off[sl][..., None] + DTH1_A * l134off[sl][..., None] + np.float32(extra)

true_any = np.any(tprob == 1, axis=3)          # [N, X, Y]: a true TCP in any slot
near = np.zeros_like(true_any)                 # true TCP within +-matchX, +-matchY pixels
for dx in range(-a.matchX, a.matchX + 1):
    for dy in range(-a.matchY, a.matchY + 1):
        sh = np.roll(np.roll(true_any, dx, axis=1), dy, axis=2)
        if dx > 0: sh[:, :dx] = False
        if dx < 0: sh[:, dx:] = False
        if dy > 0: sh[:, :, :dy] = False
        if dy < 0: sh[:, :, dy:] = False
        near |= sh
del true_any, sh

# Keep only what is needed at the true TCPs, then free the big input arrays.
true_idx = np.nonzero(tprob == 1)              # (window, x, y, slot) of every true TCP
n_true = len(true_idx[0])
tgt_true = np.asarray(tgt[true_idx][:, :5], dtype=np.float64)   # [n_true, 5]
l2off_true, l134off_true = l2off[true_idx[:3]], l134off[true_idx[:3]]
thr_true_base = (DTH_A[true_idx[3]] + L2_OFF * l2off_true + DTH1_A[true_idx[3]] * l134off_true)
del data, inp, tgt, tprob, l2off_true, l134off_true
CHUNK = 2000                                   # windows per chunk; lower it if memory is still tight

def residuals(p, t):
    r = np.empty_like(t)
    r[:, 0:2] = (p[:, 0:2] - t[:, 0:2]) * 100.          # units of 0.01 cm -> um
    r[:, 2:4] = (p[:, 2:4] - t[:, 2:4]) * 0.01          # units of 0.01
    with np.errstate(divide="ignore", invalid="ignore"):
        r[:, 4] = (p[:, 4] - t[:, 4]) / t[:, 4]
    return r

eff_true_all = tgt_true[:, 4]
models = []
for im, spec in enumerate(a.preds):
    fn, _, lab = spec.partition(":")
    if len(set(thr0)) > 1:
        lab = "%s (thr %.2f)" % (lab or fn, thr0[im])
    with np.load(fn) as z:
        prob = z["validation_prob"]
        if len(prob) != n:
            sys.exit("%s has %d windows, the input %d: use the same --input/--maxEvents/--cycles as for --predict" % (fn, len(prob), n))
        n_pred = n_pix = n_fake_pix = 0
        for s in range(0, n, CHUNK):           # fake rate and prediction count, chunk by chunk
            sl = slice(s, min(n, s + CHUNK))
            passed = prob[sl] > thr_at(sl, thr0[im])
            pred_pix = passed.any(axis=3)
            n_pred += int(passed.sum())
            n_pix += int(pred_pix.sum())
            n_fake_pix += int((pred_pix & ~near[sl]).sum())
        passed_true = prob[true_idx] > (thr_true_base + np.float32(thr0[im]))
        del prob, passed, pred_pix
        par_true = np.asarray(z["validation_par"][true_idx][:, :5], dtype=np.float64)   # full array freed right after
    p_sel, t_sel = par_true[passed_true], tgt_true[passed_true]
    models.append(dict(label=lab or fn, eff=passed_true.sum() / max(n_true, 1), n_pred=n_pred,
                       fake=float(n_fake_pix / max(n_pix, 1)), res=residuals(p_sel, t_sel),
                       pt_true=t_sel[:, 4], pt_pred=p_sel[:, 4], eff_true=eff_true_all, eff_sel=t_sel[:, 4]))
    del par_true, passed_true, p_sel
    print("done:", lab or fn, flush=True)

w = max(len(m["label"]) for m in models) + 2
print("true TCPs: %d (%.2f per window)" % (n_true, n_true / max(n, 1)))
print("%-*s %8s %9s %12s  %s" % (w, "model", "eff.", "fake", "pred./window", "  ".join("%-16s" % x for x in NAMES)))
for m in models:
    cols = []
    for k in range(5):
        r = m["res"][:, k]
        r = r[np.isfinite(r)]
        q16, q50, q84 = np.quantile(r, [.16, .5, .84]) if len(r) else (np.nan,) * 3
        cols.append("%7.3g / %-7.3g" % (q50, 0.5 * (q84 - q16)))
    print("%-*s %8.3f %9.3f %12.2f  %s" % (w, m["label"], m["eff"], m["fake"], m["n_pred"] / max(n, 1), "  ".join(cols)))
print("(residuals: median / 68% half-width; smaller half-width = better resolution)")

# ---------------- pT study in bins of the true pT ----------------
edges = np.array([float(x) for x in a.ptBins.split(",")])
def q(v, p):
    return np.quantile(v, p) if len(v) else np.nan
def binlab(lo, hi):
    return "%g-%g" % (lo, hi) if hi < 1e8 else ">%g" % lo
pt_rows = {}
print("\npT study, in bins of the true pT [GeV] (selected TCPs only):")
print("  ratio  = predicted/true pT: median [16%, 84%]")
print("  d(1/pT)= 1/pT_pred - 1/pT_true [1/GeV]: median / 68%% half-width;  pull = d(1/pT)/%.3g (seed sigma(q/pT)) median" % a.qopErr)
print("  ('frac<1': predictions below the seedPtMin floor of 1 GeV, which the producer raises to 1 GeV)")
for m in models:
    print("--", m["label"])
    print("   %-9s %7s %6s  %-24s %-20s %7s %7s" % ("pT bin", "N", "eff.", "ratio", "d(1/pT)", "pull", "frac<1"))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (m["pt_true"] >= lo) & (m["pt_true"] < hi)
        nt = ((m["eff_true"] >= lo) & (m["eff_true"] < hi)).sum()
        ns = ((m["eff_sel"] >= lo) & (m["eff_sel"] < hi)).sum()
        t, p = m["pt_true"][b], m["pt_pred"][b]
        ok = t > 0
        r = p[ok] / t[ok]
        pc = np.maximum(p[ok], 1e-3)
        d = 1. / pc - 1. / t[ok]
        row = dict(lo=lo, hi=hi, n=int(b.sum()), eff=ns / max(nt, 1), r16=q(r, .16), r50=q(r, .5), r84=q(r, .84),
                   d50=q(d, .5), dhw=0.5 * (q(d, .84) - q(d, .16)), below=float((p[ok] < 1).mean()) if ok.any() else np.nan)
        rows.append(row)
        print("   %-9s %7d %6.3f  %5.2f [%5.2f, %5.2f]       %7.3f / %-9.3f %7.2f %7.2f" % (
            binlab(lo, hi), row["n"], row["eff"], row["r50"], row["r16"], row["r84"], row["d50"], row["dhw"],
            row["d50"] / a.qopErr, row["below"]))
    pt_rows[m["label"]] = rows


ranges = [(-8 * geo["pitchX"] * 1e4, 8 * geo["pitchX"] * 1e4), (-3 * geo["pitchY"] * 1e4, 3 * geo["pitchY"] * 1e4),
          (-0.03, 0.03), (-0.03, 0.03), (-1, 2)]
with PdfPages(a.out) as pdf:
    for k in range(5):
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, m in enumerate(models):
            r = m["res"][:, k]
            r = r[np.isfinite(r)]
            ax.hist(np.clip(r, *ranges[k]), bins=80, range=ranges[k], histtype="step", lw=2, density=True,
                    color="C%d" % i, label="%s (68%% hw %.3g)" % (m["label"], 0.5 * np.subtract(*np.quantile(r, [.84, .16]))))
        ax.set_xlabel("prediction - target: " + NAMES[k])
        ax.set_ylabel("normalised")
        ax.legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
    # pT ratio vs true pT
    centres = np.array([np.sqrt(max(r["lo"], 0.5) * min(r["hi"], 200.)) for r in next(iter(pt_rows.values()))])
    for key, ylab, logy in [("r", "predicted / true pT (median, 16-84%)", True), ("d", "1/pT_pred - 1/pT_true [1/GeV]", False),
                            ("eff", "efficiency", False)]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, m in enumerate(models):
            rows = pt_rows[m["label"]]
            xs = centres * (1 + 0.04 * (i - 0.5 * (len(models) - 1)))
            if key == "r":
                y = np.array([r["r50"] for r in rows])
                ax.errorbar(xs, y, yerr=[y - [r["r16"] for r in rows], np.array([r["r84"] for r in rows]) - y],
                            fmt="o-", color="C%d" % i, capsize=3, label=m["label"])
            elif key == "d":
                y = np.array([r["d50"] for r in rows])
                ax.errorbar(xs, y, yerr=[r["dhw"] for r in rows], fmt="o-", color="C%d" % i, capsize=3, label=m["label"])
            else:
                ax.plot(xs, [r["eff"] for r in rows], "o-", color="C%d" % i, label=m["label"])
        if key == "r":
            ax.axhline(1, color="k", lw=1)
        if key == "d":
            ax.axhline(0, color="k", lw=1)
            ax.axhspan(-a.qopErr, a.qopErr, color="0.85", label="seed sigma(q/pT) = %.3g" % a.qopErr)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("true track pT [GeV] (bins: %s)" % a.ptBins)
        ax.set_ylabel(ylab)
        ax.legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
    # predicted vs true pT, 2D, one page per model
    for m in models:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        t, p = np.clip(m["pt_true"], 0.3, 300), np.clip(m["pt_pred"], 0.3, 300)
        hb = ax.hist2d(t, p, bins=[np.logspace(np.log10(.3), np.log10(300), 50)] * 2, cmap="viridis", cmin=1,
                       norm=matplotlib.colors.LogNorm())
        ax.plot([.3, 300], [.3, 300], "r--", lw=1)
        ax.axhline(1, color="w", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("true pT [GeV]"); ax.set_ylabel("predicted pT [GeV]")
        ax.set_title(m["label"])
        fig.colorbar(hb[3], ax=ax)
        pdf.savefig(fig)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(models))
    ax.bar(x - 0.2, [m["eff"] for m in models], 0.4, label="efficiency")
    ax.bar(x + 0.2, [m["fake"] for m in models], 0.4, label="fake fraction")
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in models])
    ax.legend()
    pdf.savefig(fig)
    plt.close(fig)
print("plots:", a.out)
