#!/bin/bash
# After cmsenv:
#   ./submit.sh test    1 job, 5 events, output in $OUTDIR/test
#   ./submit.sh         all jobs whose output file does not exist yet
MAP=step3_to_step1.json
OUTDIR=/eos/cms/store/group/phys_tracking/syu/DeepCore/prepareinput    # change the output folder here
MODE=${1:-all}

cd "$(dirname "$0")" || exit 1
[ -n "$CMSSW_BASE" ] || { echo "Run cmsenv first"; exit 1; }
[ -f "$MAP" ] || { echo "$MAP not found"; exit 1; }
case $MODE in all|test) ;; *) echo "Usage: ./submit.sh [test]"; exit 1 ;; esac
case $PWD in /eos/*) echo "Submit from AFS, not from EOS"; exit 1 ;; esac
MAXEV=-1
if [ "$MODE" = test ]; then OUTDIR=$OUTDIR/test; MAXEV=5; fi
mkdir -p logs "$OUTDIR" || exit 1
python3 make_jobs.py "$MAP" --outdir "$OUTDIR" || exit 1
if [ "$MODE" = test ]; then head -1 jobs.txt > jobs_submit.txt; else cp jobs.txt jobs_submit.txt; fi
[ -s jobs_submit.txt ] || { echo "Nothing to submit"; exit 0; }
condor_submit CMSSWBASE="$CMSSW_BASE" SCRAMARCH="$SCRAM_ARCH" OUTDIR="$OUTDIR" MAXEV=$MAXEV prepareinput.sub
