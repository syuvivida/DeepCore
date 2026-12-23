#!/bin/bash
# Runs one job on the worker node: run_job.sh <job index> <output name> <CMSSW_BASE> <SCRAM_ARCH> <output dir> <threads> <max events>
JOB=$1; OUT=$2; BASE=$3; ARCH=$4; OUTDIR=$5; THREADS=$6; MAXEV=$7
WORK=$PWD
echo "job $JOB on $(hostname), $(date)"
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=$ARCH
cd "$BASE/src" || { echo "ERROR: cannot open $BASE/src"; exit 10; }
eval "$(scramv1 runtime -sh)"
cd "$WORK" || exit 11

cmsRun phase2_DeepCorePrepareInput_condor.py jobs=jobs.json job=$JOB threads=$THREADS maxEvents=$MAXEV out=$OUT
rc=$?
[ $rc -eq 0 ] || { echo "ERROR: cmsRun failed with code $rc"; rm -f "$OUT"; exit $rc; }
edmFileUtil "file:$OUT" || { echo "ERROR: output file is not readable"; exit 12; }

case $OUTDIR in
  /eos/cms/*)  DEST="root://eoscms.cern.ch/$OUTDIR/$OUT" ;;
  /eos/user/*) DEST="root://eosuser.cern.ch/$OUTDIR/$OUT" ;;
  *)           DEST="$OUTDIR/$OUT" ;;
esac
for try in 1 2 3; do
  xrdcp -f "$OUT" "$DEST" && { rm -f "$OUT"; echo "copied to $DEST, $(date)"; exit 0; }
  echo "copy attempt $try failed"; sleep $((try * 30))
done
echo "ERROR: copy failed"; rm -f "$OUT"; exit 13
