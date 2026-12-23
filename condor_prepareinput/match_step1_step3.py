#!/usr/bin/env python3
"""Match step1 and step3 EDM files by event ID (run, lumi, event).
Run after cmsenv:
  python3 match_step1_step3.py --step1 '/eos/.../step1_*.root' --step3 '/eos/.../step3_*.root'
--step1/--step3 take a quoted wildcard or a .txt file with one file name per line (root:// allowed).
--content N also compares the genParticles of the first N matched events of each step3 file.
Writes step3_to_step1.json: {step3 file: [step1 files that hold its events]}. Exit code 1 if not one-to-one."""
import argparse, glob, json, sys
from collections import Counter, defaultdict

def file_list(arg):
    if arg.endswith(".txt"):
        files = [l.strip() for l in open(arg) if l.strip() and not l.startswith("#")]
    else:
        files = sorted(glob.glob(arg)) or ([arg] if arg.startswith("root://") else [])
    if not files: sys.exit(f"No files found for {arg}")
    return files

def event_ids(fname):
    from DataFormats.FWLite import Events
    ids = []
    for ev in Events(fname):
        i = ev.eventAuxiliary().id()
        ids.append((int(i.run()), int(i.luminosityBlock()), int(i.event())))
    return ids

def gen_summary(fname, wanted):
    """{event id: (number of genParticles, sum of pt)} for the wanted events"""
    from DataFormats.FWLite import Events, Handle
    h, out = Handle("std::vector<reco::GenParticle>"), {}
    for ev in Events(fname):
        i = ev.eventAuxiliary().id(); k = (int(i.run()), int(i.luminosityBlock()), int(i.event()))
        if k in wanted:
            ev.getByLabel("genParticles", h)
            out[k] = (h.product().size(), round(sum(p.pt() for p in h.product()), 2))
            if len(out) == len(wanted): break
    return out

def read_all(files, tag):
    ids, bad = {}, []
    for n, f in enumerate(files, 1):
        try: ids[f] = event_ids(f)
        except Exception as e: bad.append(f); print(f"  UNREADABLE {f}: {e}"); continue
        print(f"  {tag} {n}/{len(files)}  {len(ids[f])} events  {f}", flush=True)
    return ids, bad

def main():
    a = argparse.ArgumentParser(); a.add_argument("--step1", required=True); a.add_argument("--step3", required=True)
    a.add_argument("--content", type=int, default=0); a.add_argument("--out", default="step3_to_step1.json"); a = a.parse_args()
    s1, bad1 = read_all(file_list(a.step1), "step1"); s3, bad3 = read_all(file_list(a.step3), "step3")
    problems = len(bad1) + len(bad3)

    owner = {}                                  # event id -> step1 file
    for tag, S in (("step1", s1), ("step3", s3)):
        dup = [k for k, c in Counter(k for ids in S.values() for k in ids).items() if c > 1]
        if dup: problems += 1; print(f"PROBLEM: {len(dup)} event IDs appear more than once in {tag}, e.g. {dup[:3]}")
    for f, ids in s1.items():
        for k in ids: owner.setdefault(k, f)

    result, used = {}, defaultdict(set)
    print("\nstep3 file -> step1 file(s)")
    for f, ids in s3.items():
        c = Counter(owner.get(k) for k in ids); missing = c.pop(None, 0)
        result[f] = sorted(c)
        for g in c: used[g].add(f)
        ok = len(c) == 1 and not missing and set(ids) == set(s1[next(iter(c))])
        problems += not ok
        print(f"{'OK     ' if ok else 'PROBLEM'} {f}")
        for g, n in c.items(): print(f"          {n} of {len(s1[g])} step1 events from {g}")
        if missing: print(f"          {missing} events are in NO step1 file")
        if not ids: print("          file has no events")
        if a.content and c:
            want = {g: set() for g in c}
            for k in [k for k in ids if k in owner][:a.content]: want[owner[k]].add(k)
            g3 = gen_summary(f, set().union(*want.values())); g1 = {}
            for g, w in want.items():
                if w: g1.update(gen_summary(g, w))
            diff = [k for k in g3 if g3[k] != g1.get(k)]
            problems += bool(diff)
            print(f"          genParticles: {len(g3) - len(diff)} of {len(g3)} events identical" + (f"  DIFFERENT, e.g. {diff[0]}" if diff else ""))
    for g in s1:
        if not used[g]: problems += 1; print(f"PROBLEM {g}\n          no step3 file uses it")
        elif len(used[g]) > 1: print(f"NOTE    {g} feeds {len(used[g])} step3 files")
    json.dump(result, open(a.out, "w"), indent=1)
    print(f"\n{'ONE-TO-ONE: every file matches' if not problems else f'NOT one-to-one: {problems} problem(s)'}. Map written to {a.out}")
    return 1 if problems else 0

if __name__ == "__main__": sys.exit(main())
