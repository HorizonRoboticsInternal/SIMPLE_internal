#!/usr/bin/env bash
# Headless teleop of one kitchen slice with the synthetic operator (no headset), for checking a body controller.
#   smoke.sh <slice> <tag> <seed> [extra teleop options]
# Env: PORT (reference port, default 6011; never 6002 / 6003 / 6014), DUR (s), NEP (episodes),
#      GATE_S (the slice's end event is forced this many seconds into each recording), OUT (log dir), MOTION (publisher pattern)
#      VIEW=10 (2026-12-09): NOT headless -- the desktop MuJoCo viewer at that many redraws per second, as in a headset session
#      (a window opens on $DISPLAY; for timing the viewer's cost on the loop: the status line's work= / viewer=)
#      STREAM_PORT=13581 with VIEW: also render the headset picture (see below)
# Data: data/teleop_v2_smoke/<tag>.  ONE simulation takes ~5 GB of RAM: never more than 6 at a time on the 91 GB workstation
# (2026-12-05: 16 at once ran it out of memory).
set -uo pipefail
S=$1; TAG=$2; SEED=$3; shift 3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT=${OUT:-${TMPDIR:-/tmp}/v2smoke}; mkdir -p "$OUT"
PORT=${PORT:-6011}; DUR=${DUR:-75}
SAVE=$ROOT/data/teleop_v2_smoke/${TAG}
cd "$ROOT"
"${HOLOMOTION_TELEOP_PY:-$HOME/miniconda3/envs/holomotion_teleop/bin/python}" -u src/simple/teleop/hmv2/publisher.py --uri "tcp://127.0.0.1:$PORT" --source synthetic \
  --motion "${MOTION:-8}" --duration $((DUR + 25)) > "$OUT/${TAG}_pub.log" 2>&1 &
PUB=$!
if [[ -n "${VIEW:-}" ]]; then MODE=(--viewer-hz "$VIEW"); else MODE=(--headless); export MUJOCO_GL=egl; fi
# STREAM_PORT=13581 with VIEW: the headset picture is rendered too (video server on that spare port, first-person window on the
# desktop) = the load of a headset session without a headset. Never 13579 here: that is the port the real headset connects to.
if [[ -n "${STREAM_PORT:-}" ]]; then MODE+=(--stream-port "$STREAM_PORT"); else MODE+=(--no-pico-stream); [[ -n "${VIEW:-}" ]] && MODE+=(--no-fpv-window); fi
KITCHEN_SLICE_GATE_TEST_S=${GATE_S:-6} "${SIMPLE_PY:-$ROOT/.venv/bin/python}" -u -m simple.cli.teleop_hmv2 --reference-uri "tcp://127.0.0.1:$PORT" \
  --scene kitchen --robot revo2 --record --slice "$S" --setup-ranges lv3 --lean-record --plate-balls 2 \
  --save-dir "$SAVE" "${MODE[@]}" --auto-cycle --auto-cycle-start --countdown-s 2 --seed "$SEED" --max-seconds "$DUR" \
  --num-episodes "${NEP:-1}" "$@" < /dev/null > "$OUT/${TAG}.log" 2>&1
RC=$?
kill $PUB 2>/dev/null
echo "exit $RC  log $OUT/${TAG}.log  data $SAVE"
exit "$RC"
