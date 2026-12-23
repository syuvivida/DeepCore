#!/usr/bin/env python3
"""Make jobs.json (read by cmsRun) and jobs.txt (read by condor) from step3_to_step1.json.
  python3 make_jobs.py step3_to_step1.json --outdir /eos/cms/store/.../prepareinput
Run it again with the same arguments to list only the jobs whose output file does not exist yet."""
import argparse, json, os, re, sys
a = argparse.ArgumentParser(); a.add_argument("map"); a.add_argument("--outdir", required=True); a = a.parse_args()

def url(f):
    """/eos/... path -> xrootd address, so that jobs don't depend on the EOS mount"""
    if f.startswith("/eos/cms/"): return "root://eoscms.cern.ch/" + f
    if f.startswith("/eos/user/"): return "root://eosuser.cern.ch/" + f
    if "://" in f: return f
    return "file:" + os.path.abspath(f)

jobs, names, skipped = [], {}, 0
number = lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", f)]
for step3, step1 in sorted(json.load(open(a.map)).items(), key=lambda x: number(x[0])):
    if not step1: skipped += 1; print("SKIPPED, no step1 file:", step3); continue
    m = re.search(r"_(\d+)\.root$", step3)
    out = f"Ntuplizer_step1_{m.group(1) if m else len(jobs)}.root"
    if out in names: sys.exit(f"Two step3 files give the same output name {out}:\n  {names[out]}\n  {step3}")
    names[out] = step3
    jobs.append(dict(step3=[url(step3)], step1=[url(f) for f in step1], out=out, seed=int(m.group(1)) if m else len(jobs)))
todo = [(i, j["out"]) for i, j in enumerate(jobs) if not os.path.exists(os.path.join(a.outdir, j["out"]))]
json.dump(jobs, open("jobs.json", "w"), indent=1)
open("jobs.txt", "w").writelines(f"{i} {o}\n" for i, o in todo)
print(f"{len(jobs)} step3 files, {len(jobs) - len(todo)} already done, {skipped} skipped -> {len(todo)} jobs to submit (jobs.txt)")
