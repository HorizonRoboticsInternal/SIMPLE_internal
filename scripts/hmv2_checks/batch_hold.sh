#!/usr/bin/env bash
# Held-start comparison: each variant x slice x seed is one headless simulation that holds the slice's start for HOLD_S seconds.
#   batch_hold.sh <trace dir> "<variants>" "<slices>" "<seeds>"
# A variant is  <name>[:ENV=VALUE[,ENV=VALUE...]] (model_10000 with those knobs).
# PAR (default 1) simulations at a time, never more: one takes ~8 GB of RAM (16 at once took the 91 GB workstation down, 2026-12-05).
set -uo pipefail
DIR=$1; VARIANTS=$2; SLICES=$3; SEEDS=$4
PAR=${PAR:-1}; [ "$PAR" -gt 6 ] && { echo "PAR $PAR > 6 refused"; exit 2; }
HOLD_S=${HOLD_S:-10}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$DIR/logs"
jobs_list=()
for v in $VARIANTS; do for s in $SLICES; do for k in $SEEDS; do jobs_list+=("$v|$s|$k"); done; done; done
echo "${#jobs_list[@]} runs, $PAR at a time"
slot=0
run_one() {
  local v=$1 s=$2 k=$3 port=$4
  local name=${v%%:*} envs=""
  [[ "$v" == *:* ]] && envs=${v#*:}
  local tag="hold_${name}_${s}_${k}"
  rm -rf "$ROOT/data/teleop_v2_smoke/$tag" "$DIR/${name}_${s}_${k}.jsonl"
  ( IFS=,; for e in $envs; do export "$e"; done
    HOLOMOTION_BODY_TRACE="$DIR/${name}_${s}_${k}.jsonl" OUT="$DIR/logs" PORT=$port DUR=$((HOLD_S + 22)) GATE_S=2 \
      timeout $((HOLD_S + 150)) "$HERE/smoke.sh" "$s" "$tag" "$k" --countdown-s "$HOLD_S" > "$DIR/logs/${tag}.run" 2>&1 )
  rm -rf "$ROOT/data/teleop_v2_smoke/$tag"
}
i=0
for j in "${jobs_list[@]}"; do
  IFS='|' read -r v s k <<< "$j"
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 1; done
  free_mb=$(free -m | awk 'NR==2{print $7}')
  while [ "$free_mb" -lt 16000 ]; do sleep 2; free_mb=$(free -m | awk 'NR==2{print $7}'); done      # never start one into less than 16 GB free
  run_one "$v" "$s" "$k" $((6020 + i % 40)) &
  i=$((i + 1)); sleep 1.5
done
wait
echo "done: $(ls "$DIR"/*.jsonl 2>/dev/null | wc -l) traces in $DIR"
