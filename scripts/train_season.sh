#!/usr/bin/env bash
# Train one or more seasons (and experiments) on THIS machine, detached (keeps running after logout).
#
#   scripts/train_season.sh SEASONS [EXPERIMENTS] [extra options]
#
#   scripts/train_season.sh wet A                         # Experiment A, wet season
#   scripts/train_season.sh cool "A E"                    # Experiments A then E, cool season
#   scripts/train_season.sh "hot wet" A                   # Experiment A for hot, then wet
#   scripts/train_season.sh cool                          # all experiments in the configured order (A, E, C, B, D)
#   scripts/train_season.sh cool A --class-weighting      # class-weighted variant (run ids end in _cw)
#   GPU=1 scripts/train_season.sh hot A                   # pick the GPU on a multi-GPU machine
#   scripts/train_season.sh cool INC                      # incremental analysis (bands x every 2nd week, all models)
#                                                         #   -> artefacts in outputs/incremental_analysis/
#   scripts/train_season.sh wet A --local-copy            # copy samples + caches to local disk instead of reading the NAS
#
# Data: by default samples and preprocessed caches are READ FROM THE NAS
# (/work/cmcc/zt07026/thai_crop_model_7_class/data/processed/samples[/cache]), checksum-verified once per run; nothing
# has to exist on the machine. A missing cache is built in a local temp folder, published to the NAS
# for every machine, and the temp copy deleted. --local-copy keeps permanent local copies instead.
#
# Experiments: A model comparison | E DoY ablation | C feature increments | B early season | D weeks x features
#              S patch-overlap test: cool, training anchors >= 8 px apart (no overlap), cnn2d + 3D CNNs
#              INC incremental analysis: cumulative band sets x every 2nd week, all 6 models (response surfaces)
#
# Typical split over three machines:   machine 1: cool   machine 2: hot   machine 3: wet
# Runs are claimed (models/<run_id>/.lock), so two machines given the same season simply share it.
#
# Python: activate your own environment first (conda, venv, module ... - names differ per machine),
# or point to an interpreter explicitly. The script checks that the required packages are importable.
#
# Environment (all optional):
#   PYTHON             interpreter to use                    (default: `python` on the current PATH)
#   SCC_LOCAL_SCRATCH  local temp folder (cache builds; with --local-copy also the copies)
#                                                            (default: configs local_scratch if it exists here,
#                                                             else ${TMPDIR:-/tmp}/scc_$USER)
#   GPU                value for CUDA_VISIBLE_DEVICES        (default: all visible GPUs)
#   SCC_LOG_SUFFIX     e.g. ".p2" for a SECOND process on the same machine (own log files; runs are
#                      claimed with locks, so both processes share the queue without duplicates)
#
# On CMCC JUNO never run this on a login node: submit it as a GPU job with scripts/train_lsf.sh.
# Stop:   scripts/stop_training.sh      Progress: dashboard Training tab, outputs/logs/train_*@<host>.out
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # project root = parent of scripts/ (machine independent)
if [[ $# -lt 1 ]]; then sed -n '2,26p' "$0"; exit 1; fi
SEASONS="$1"; shift
for s in $SEASONS; do
  [[ "$s" =~ ^(cool|hot|wet)$ ]] || { echo "unknown season '$s' (cool | hot | wet)"; exit 1; }
done
EXPERIMENTS=""
DATA_MODE=nas
if [[ $# -ge 1 && "$1" != -* ]]; then                      # optional 2nd positional: experiments
  EXPERIMENTS=$(echo "$1" | tr ',' ' ' | tr '[:lower:]' '[:upper:]' | sed 's/INCREMENTAL/INC/g'); shift
  for e in $EXPERIMENTS; do
    [[ "$e" =~ ^([ABCDES]|INC)$ ]] || { echo "unknown experiment '$e' (A | B | C | D | E | S | INC)"; exit 1; }
  done
  if [[ " $EXPERIMENTS " == *" INC "* && "$EXPERIMENTS" != "INC" ]]; then
    echo "run INC (incremental analysis) on its own: scripts/train_season.sh <seasons> INC"; exit 1
  fi
fi

PASS=()                                     # options for scripts/09_train_models.py
for a in "$@"; do
  if [[ "$a" == "--local-copy" ]]; then DATA_MODE=local
  elif [[ "$a" == "--foreground" ]]; then FOREGROUND=1     # run in this shell (inside an LSF job: scripts/train_lsf.sh)
  else PASS+=("$a"); fi
done
export SCC_DATA_MODE=$DATA_MODE
if [[ -z "${SCC_LOCAL_SCRATCH:-}" ]]; then
  # configured folder (configs project.compute.local_scratch) if it exists and is writable on this
  # machine - it may already hold local copies - otherwise a per-user temp folder
  CFG_SCRATCH=$(grep -E '^\s*local_scratch:' "$PROJECT/configs/project.yaml" | awk '{print $2}')
  if [[ -n "$CFG_SCRATCH" && -d "$CFG_SCRATCH" && -w "$CFG_SCRATCH" ]]; then
    SCC_LOCAL_SCRATCH=$CFG_SCRATCH
  else
    SCC_LOCAL_SCRATCH=${TMPDIR:-/tmp}/scc_$USER
  fi
fi
export SCC_LOCAL_SCRATCH
mkdir -p "$SCC_LOCAL_SCRATCH" || { echo "cannot create local temp folder $SCC_LOCAL_SCRATCH (set SCC_LOCAL_SCRATCH)"; exit 1; }

umask 002                                   # files readable/writable by the project group on every machine
HOST=$(hostname)
PY=${PYTHON:-$(command -v python || command -v python3 || true)}
[[ -n "$PY" && -x "$PY" ]] || { echo "no python found - activate your environment or set PYTHON=/path/to/python"; exit 1; }
[[ -n "${GPU:-}" ]] && export CUDA_VISIBLE_DEVICES="$GPU"
cd "$PROJECT"

# ---- checks -----------------------------------------------------------------
echo "python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"
"$PY" - <<'EOF'
import importlib.util, sys
need = ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "yaml", "torch", "mlflow", "tensorboard",
        "matplotlib", "zarr", "rasterio", "geopandas", "pyproj", "joblib"]
missing = [m for m in need if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing packages in this environment: {', '.join(missing)}  (see environment.yml)")
import torch
if not torch.cuda.is_available():
    sys.exit("no CUDA GPU visible to torch - deep models would run on CPU; aborting")
print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)")
EOF
for s in $SEASONS; do
  [[ -f "data/processed/samples/${s}_meta.json" ]] || { echo "samples for '$s' missing on the NAS (run scripts/08_extract_samples.py)"; exit 1; }
done
FREE_GB=$(df -BG --output=avail "$SCC_LOCAL_SCRATCH" | tail -1 | tr -dc 0-9)
if [[ "$DATA_MODE" == nas ]]; then
  echo "data: read from the NAS (data/processed/samples); temp folder for cache builds: $SCC_LOCAL_SCRATCH (${FREE_GB} GB free)"
  for s in $SEASONS; do
    ls data/processed/samples/cache/${s}_T*_stats.json >/dev/null 2>&1 \
      && echo "  $s: published caches: $(ls data/processed/samples/cache/${s}_T*_stats.json | sed 's/.*_T\([0-9]*\)_stats.json/T\1/' | tr '\n' ' ')" \
      || echo "  $s: no published cache yet - it will be built here and published (~5-15 min)"
  done
  (( FREE_GB > 15 )) || { echo "need ~15 GB free in $SCC_LOCAL_SCRATCH to build a missing cache (set SCC_LOCAL_SCRATCH)"; exit 1; }
else
  echo "data: local copies in $SCC_LOCAL_SCRATCH (${FREE_GB} GB free; ~25 GB per season + Exp B/D caches)"
  (( FREE_GB > 40 )) || { echo "not enough local disk in $SCC_LOCAL_SCRATCH (set SCC_LOCAL_SCRATCH)"; exit 1; }
fi
if pgrep -u "$USER" -f "^[^ ]*python[0-9.]* scripts/09_train_models.py" >/dev/null; then
  echo "note: a training process is already running on $HOST:"; pgrep -a -u "$USER" -f "^[^ ]*python[0-9.]* scripts/09_train_models.py" || true
fi

# ---- launch -----------------------------------------------------------------
LOGDIR=outputs/logs
[[ "$EXPERIMENTS" == "INC" ]] && LOGDIR=$("$PY" -c 'import sys; sys.path.insert(0, "."); from src.training.layout import paths; print(paths("INC")["logs"])')
mkdir -p "$LOGDIR"
TAG=$(echo "$SEASONS" | tr ' ' '-')${EXPERIMENTS:+_exp$(echo "$EXPERIMENTS" | tr -d ' ')}
LOG="$LOGDIR/train_${TAG}@${HOST}${SCC_LOG_SUFFIX:-}.out"
EXP_ARGS=()
[[ -n "$EXPERIMENTS" ]] && EXP_ARGS=(--experiments $EXPERIMENTS)
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  echo "running in the foreground on $HOST: seasons [$SEASONS] experiments [${EXPERIMENTS:-all}] log $LOG"
  # shellcheck disable=SC2086
  exec "$PY" scripts/09_train_models.py --seasons $SEASONS ${EXP_ARGS[@]+"${EXP_ARGS[@]}"} ${PASS[@]+"${PASS[@]}"} >> "$LOG" 2>&1 < /dev/null
fi
# shellcheck disable=SC2086
setsid nohup "$PY" scripts/09_train_models.py --seasons $SEASONS ${EXP_ARGS[@]+"${EXP_ARGS[@]}"} ${PASS[@]+"${PASS[@]}"} >> "$LOG" 2>&1 < /dev/null &
PID=$!
sleep 3
if kill -0 "$PID" 2>/dev/null; then
  echo "started on $HOST: seasons [$SEASONS] experiments [${EXPERIMENTS:-all, configured order}] data [$DATA_MODE] ${PASS[*]} (pid $PID)"
  echo "log:  tail -f $PROJECT/$LOG"
  echo "stop: $PROJECT/scripts/stop_training.sh"
else
  echo "training process exited immediately - see $LOG"; tail -20 "$LOG"; exit 1
fi
