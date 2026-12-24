#!/usr/bin/env python3
"""
Total, fake and duplicate track counts from harvested MultiTrackValidator files
(DQM_V0001_*.root), per configuration and per track collection.

  python3 mtv_counts.py \
      --files DQM_V0001_R000000001__base.root DQM_V0001_R000000001__base_rebuild.root \
      --names base base_rebuild [--folder JetCore] [--drj-max 0.1] [--nev 1000]

Counts are integrals of the MTV numerator/denominator histograms:
  reco      = num_reco            (all reconstructed tracks)
  matched   = num_assoc(recoToSim) (tracks matched to a simulated particle)
  fake      = reco - matched
  duplicate = num_duplicate       (extra tracks matched to an already-found particle)
  sim, found = num_simul, num_assoc(simToReco)  (efficiency = found / sim)
Without --drj-max the eta histograms are used (under/overflow included).
With --drj-max X only tracks with dR(track, jet) < X are counted (drj histograms).
--nev divides the counts by the number of events (per-event numbers).
"""
import argparse
import numpy as np
import uproot

LABELS = ["generalTracks", "jetCoreRegionalStepTracks",
          "cutsRecoTracksJetCoreRegionalStepByOriginalAlgo"]


def find_dirs(f, folder):
    for k in f.keys(recursive=True, cycle=False):
        if k.rstrip("/").endswith("Tracking/Run summary/" + folder):
            return k, [x.split("/")[-1] for x in f[k].keys(recursive=False, cycle=False)]
    raise RuntimeError("no Tracking/Run summary/%s in %s" % (folder, f.file_path))


def mtv_dir(label):
    """MTV folder names drop the first 'Tracks' (generalTracks -> general)."""
    i = label.find("Tracks")
    return label if i < 0 else label[:i] + label[i + 6:]


def integral(f, path, drj_max):
    try:
        h = f[path]
    except Exception:
        return None
    if drj_max is None:
        return float(np.sum(h.values(flow=True)))
    v = h.values(flow=True)            # [underflow, bins..., overflow]
    edges = h.axis().edges()
    upper = np.append(edges[1:], np.inf)  # upper edge of each bin incl. underflow
    upper = np.insert(upper, 0, edges[0])
    return float(np.sum(v[upper <= drj_max * (1 + 1e-9)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--folder", default="JetCore")
    ap.add_argument("--labels", nargs="+", default=LABELS)
    ap.add_argument("--drj-max", type=float, default=None)
    ap.add_argument("--nev", type=float, default=None)
    a = ap.parse_args()
    names = a.names or [x.split("/")[-1] for x in a.files]
    var = "drj" if a.drj_max is not None else "eta"
    scale = 1.0 / a.nev if a.nev else 1.0
    fmt = "%-14s %10s %10s %10s %10s %8s %8s %8s"
    region = "dR(track,jet) < %g" % a.drj_max if a.drj_max is not None else "all tracks"
    print("counts %s (%s)" % ("per event" if a.nev else "summed over events", region))

    for lab in a.labels:
        print("\n== %s" % lab)
        print(fmt % ("config", "reco", "matched", "fake", "duplicate", "fake%", "dup%", "eff%"))
        for fn, nm in zip(a.files, names):
            f = uproot.open(fn)
            base, dirs = find_dirs(f, a.folder)
            d = [x for x in dirs if x.startswith(mtv_dir(lab) + "_") or x.startswith(lab + "_")]
            if not d:
                print("%-14s  (no folder for %s)" % (nm, lab))
                continue
            p = base + "/" + d[0] + "/"
            reco = integral(f, p + "num_reco_" + var, a.drj_max)
            matched = integral(f, p + "num_assoc(recoToSim)_" + var, a.drj_max)
            dup = integral(f, p + "num_duplicate_" + var, a.drj_max)
            sim = integral(f, p + "num_simul_" + var, a.drj_max)
            found = integral(f, p + "num_assoc(simToReco)_" + var, a.drj_max)
            if reco is None or matched is None:
                print("%-14s  (num_reco/num_assoc missing in %s)" % (nm, p))
                continue
            fake = reco - matched
            pct = lambda x, y: "%.1f" % (100 * x / y) if (x is not None and y) else "-"
            num = lambda x: "-" if x is None else ("%.1f" % (x * scale) if a.nev else "%d" % round(x))
            print(fmt % (nm, num(reco), num(matched), num(fake), num(dup),
                         pct(fake, reco), pct(dup, reco), pct(found, sim)))


if __name__ == "__main__":
    main()
