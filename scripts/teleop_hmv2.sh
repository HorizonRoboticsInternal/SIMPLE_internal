#!/usr/bin/env bash
# Sim teleop with HoloMotion V2 model_10000 in one command:
# starts the reference publisher (holomotion_teleop conda env) in the background and the SIMPLE teleop CLI in the
# foreground; the publisher is stopped when the CLI exits.
#
#   scripts/teleop_hmv2.sh --scene kitchen --robot revo2 --record --slice A1-A5          # PICO headset + controllers
#   PUBLISHER_ARGS="--source synthetic --press 1:L3 --press 5:A --stick 8:12:left_y=0.5" \
#       scripts/teleop_hmv2.sh --scene kitchen --robot revo2 --headless --no-pico-stream               # no headset: scripted input
#
# Env: PUBLISHER_ARGS (default "--source pico"), HOLOMOTION_TELEOP_PY (publisher python), SIMPLE_PY (SIMPLE python),
#      REFERENCE_PORT (default 6001), FREE_CPU_PCT (default 20). Everything else is passed to `python -m simple.cli.teleop_hmv2`.
#
# Other processes keep running by default. On a dedicated workstation, --free-cpu-dry-run
# previews the cleanup and --free-cpu stops jobs selected by scripts/hmv2_free_cpu.py.
# This can terminate unrelated CPU and GPU work owned by your user.
# On a hybrid CPU (P-cores + E-cores, e.g. the i7-14700K) the simulation is pinned to the P-cores (2026-12-13: a step's own work
# is 11.6 ms on a P-core and 24.6 ms on an E-core, and the 12-13 session ran at 24.6 ms per step = 0.81 x real time) and the
# performance power profile is held while it runs when the system allows it (a desktop terminal; not over ssh).
#   PIN_PCORES=0         no pinning        PERF_PROFILE=0       keep the power profile as it is
set -euo pipefail
FREE_CPU=0
ARGS=()
for a in "$@"; do
  case "$a" in
    --free-cpu) FREE_CPU=1 ;;
    --keep-processes) FREE_CPU=0 ;;
    --free-cpu-dry-run) FREE_CPU=dry ;;
    *) ARGS+=("$a") ;;
  esac
done
set -- "${ARGS[@]+"${ARGS[@]}"}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PUB_PY="${HOLOMOTION_TELEOP_PY:-$HOME/miniconda3/envs/holomotion_teleop/bin/python}"
SIM_PY="${SIMPLE_PY:-$ROOT/.venv/bin/python}"
PORT="${REFERENCE_PORT:-6001}"
PUB_ARGS="${PUBLISHER_ARGS:---source pico}"
LOG="${TMPDIR:-/tmp}/hmv2_publisher.log"
# 2026-11-03: --hand-source skeleton needs the headset's hand tracking on the wire (publisher --hands); --auto-cycle / skeleton read the
# keyboard (cbreak mode): restore the terminal when the CLI ends (it exits with os._exit)
if [[ " $* " == *" --hand-source skeleton "* || " $* " == *" --hand-source=skeleton "* ]] && [[ "$PUB_ARGS" != *--hands* ]]; then
  PUB_ARGS="$PUB_ARGS --hands"
fi
if [[ " $* " == *" --hand-source skeleton "* || " $* " == *" --auto-cycle "* ]] && [[ -t 0 ]]; then
  saved_tty="$(stty -g)"
fi

[[ -x "$PUB_PY" ]] || { echo "publisher python not found: $PUB_PY (set HOLOMOTION_TELEOP_PY)" >&2; exit 1; }
[[ -x "$SIM_PY" ]] || { echo "SIMPLE python not found: $SIM_PY (set SIMPLE_PY)" >&2; exit 1; }

case "$FREE_CPU" in
  1) "$SIM_PY" "$ROOT/scripts/hmv2_free_cpu.py" || echo "[teleop_hmv2] freeing the machine failed; going on" >&2 ;;
  dry) "$SIM_PY" "$ROOT/scripts/hmv2_free_cpu.py" --dry-run; exit 0 ;;
  *) echo "[teleop_hmv2] other processes left running (load average $(cut -d' ' -f1-2 /proc/loadavg))" ;;
esac

# 2026-11-03: a second client of the XRoboToolkit SDK service (127.0.0.1:60061; e.g. scripts/wuji_glove_pilot/bench.py --glove pico)
# attached during a session can change the headset's tracking mode; when the body tracking stops the teleop holds. Say so up front.
if [[ "$PUB_ARGS" == *pico* ]]; then
  # Inspect sockets directly: lsof can hang on an unavailable NFS mount before checking TCP.
  # This advisory check must never block teleop startup, even if socket inspection stalls.
  # (|| true: under set -e -o pipefail an empty grep would otherwise end the script here -- it did, 2026-11-03 22:00)
  OTHER_PIDS="$(timeout --kill-after=1s 2s ss -Htnp state established '( dport = :60061 )' 2>/dev/null |
                   grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u | tr '\n' ' ' || true)"
  if [[ -n "${OTHER_PIDS// /}" ]]; then
    echo "[teleop_hmv2] WARNING: other XRoboToolkit SDK clients are attached to 127.0.0.1:60061 (PIDs: ${OTHER_PIDS}):" >&2
    for p in $OTHER_PIDS; do echo "    $p  $(ps -o args= -p "$p" 2>/dev/null | cut -c1-120)" >&2; done
    echo "    a second client (the glove bench with --glove pico, a viewer) can stop the headset's body tracking; stop it before teleoperating." >&2
  fi
fi

# shellcheck disable=SC2086
"$PUB_PY" -u "$ROOT/src/simple/teleop/hmv2/publisher.py" --uri "tcp://127.0.0.1:$PORT" $PUB_ARGS > "$LOG" 2>&1 &
PUB_PID=$!
trap 'kill $PUB_PID 2>/dev/null || true; [[ -n "${saved_tty:-}" ]] && stty "$saved_tty" 2>/dev/null || true' EXIT INT TERM
echo "[teleop_hmv2] publisher pid $PUB_PID ($PUB_ARGS), log $LOG"

PIN=()
if [[ "${PIN_PCORES:-1}" != 0 && -r /sys/devices/cpu_core/cpus && -r /sys/devices/cpu_atom/cpus ]]; then
  PCORES="$(cat /sys/devices/cpu_core/cpus)"
  PIN=(taskset -c "$PCORES")
  echo "[teleop_hmv2] simulation pinned to the P-cores $PCORES (E-cores $(cat /sys/devices/cpu_atom/cpus) run a step about 2x slower)"
fi
PERF=()
if [[ "${PERF_PROFILE:-1}" != 0 ]] && command -v powerprofilesctl >/dev/null 2>&1; then
  if powerprofilesctl launch -p performance -r hmv2-probe -- true >/dev/null 2>&1; then
    PERF=(powerprofilesctl launch -p performance -r "HoloMotion V2 teleop" --)
    echo "[teleop_hmv2] performance power profile held while the teleop runs (now: $(powerprofilesctl get))"
  else
    echo "[teleop_hmv2] performance power profile not allowed here (ssh?); staying on $(powerprofilesctl get 2>/dev/null || echo '?')"
  fi
fi

cd "$ROOT"
"${PERF[@]}" "${PIN[@]}" "$SIM_PY" -u -m simple.cli.teleop_hmv2 --reference-uri "tcp://127.0.0.1:$PORT" "$@"
