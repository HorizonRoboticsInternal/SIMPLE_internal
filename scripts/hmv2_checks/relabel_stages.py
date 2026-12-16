#!/usr/bin/env python3
"""Label the subtask boundaries of saved slice episodes again, from their exact logs, with the end rules as they are now
(slices.SLICES: KITCHEN_A2_GATE / KITCHEN_A5_GATE).  The teleop loop only shows the rules to the operator; this makes the
stored labels (user rule 2026-10-30: labels come from the replay, never from a live stop).

    MUJOCO_GL=egl .venv/bin/python -u scripts/hmv2_checks/relabel_stages.py <level dir> [--episodes 0,3-9] [--apply]

Per episode every recorded physics state is put back (no stepping) and slices.SliceCut is run on it frame by frame, exactly
the calls the teleop makes.  Without --apply: a table of old -> new.  With --apply, in meta/episodes.jsonl (the file as it
was is kept in <save dir>/meta_backups/<time>_before_relabel/, outside the dataset folder):

    slice             the SliceCut record with the new frames; `slice.live` keeps what the teleop loop had labelled
    operated_plate    which plate the episode worked on, by the new rules
    instruction       the sentence and, for a composed task, each subtask's sentence over its new frames
    realformat        success / success_frame

The task sentence of an episode is not changed here (an episode whose operated plate changes is reported and left alone:
its sentence, meta/tasks.jsonl and the parquet's task_index would have to change together -- relabel_plate_tasks.py).
One simulation.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from simple.cli.replay_hmv2 import _build_env, _reset_to             # noqa: E402
from simple.teleop.hmv2 import exact_log as XL                       # noqa: E402
from simple.teleop.hmv2 import plate_cover as PC                     # noqa: E402
from simple.teleop.hmv2.slices import SLICES, SliceCut               # noqa: E402

J = lambda v: json.loads(v) if isinstance(v, str) else v


def backup_dir(level: Path, what: str) -> Path:
    """Where the episodes.jsonl as it was goes: next to the LeRobot root, never inside the dataset folder (the recorder
    counts the files in there): <save dir>/meta_backups/<time>_<what>/."""
    level = level.resolve()
    base = level.parents[2] if level.parents[1].name == "simple" else level.parent
    d = base / "meta_backups" / f"{time.strftime('%Y%m%d_%H%M%S')}_{what}"
    d.mkdir(parents=True)
    return d


def _eps(s: str, have: list[int]) -> list[int]:
    if not s:
        return have
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [e for e in out if e in have]


def relabel(sonic_env, mod, log: dict, row: dict) -> dict:
    """The new slice / operated_plate / instruction / success records of one episode."""
    m, d = sonic_env.mujoco.mjModel, sonic_env.mujoco.mjData
    setup = log["setup"]; old = J(row["slice"]); slice_id = old["id"]
    cut = SliceCut(slice_id); cut.bind(m)
    n = len(log["physics"])
    for t in range(n):
        XL.set_state(m, d, log["physics"][t], XL.PHYSICS)
        mujoco.mj_forward(m, d)
        cut.update({}, d, t)
    meta = cut.meta(n)
    name, how = cut.operated_plate(d, setup)
    op = {"plate": name, "type": PC.plate_type(setup, name), "how": how, "target": (PC.target_of(setup) or {}).get("plate")}
    manifest = getattr(mod, "PLATE_MANIFEST", None)
    st = PC.subtask(slice_id, setup, manifest, plate=name or None) or {}
    st["about"] = "the operated plate" if name else "the setup's target plate (no plate was operated)"
    if meta.get("stages"):
        st["stages"] = []
        for r in meta["stages"]:
            sub = PC.subtask(r["id"], setup, manifest, plate=name or None) or {}
            end = r["event_frame"] if r["event_frame"] is not None else (n - 1 if r["start_frame"] is not None else None)
            st["stages"].append(dict(id=r["id"], text=sub.get("text"), start_frame=r["start_frame"],
                                     end_frame=(n - 1 if (r is meta["stages"][-1] and r["start_frame"] is not None) else end), complete=r["complete"]))
    if st.get("text"):
        meta = dict(meta, generic_name=meta.get("name"), name=st["text"][0].upper() + st["text"][1:])
    return dict(slice=meta, operated_plate=op, instruction=st, success=cut.success(n), wipes=int(cut.wipes), model_same=XL.model_sha256(m) == log["info"]["model_sha256"])


def _frames(sl: dict) -> str:
    if sl.get("stages"):
        return " ".join(f"{r['id']}@{r['event_frame'] if r['event_frame'] is not None else '-'}" for r in sl["stages"])
    return f"gate@{sl.get('gate_frame')} event@{sl.get('event_frame')}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir"); ap.add_argument("--episodes", default=""); ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    level = Path(a.level_dir); f = level / "meta" / "episodes.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    by = {int(r["episode_index"]): r for r in rows}
    todo = [e for e in _eps(a.episodes, sorted(by)) if "slice" in by[e] and (level / "replay" / f"episode_{e:06d}.npz").exists()]
    print(f"[relabel] rules now: A2 {SLICES['A2']['end_gate']} ({SLICES['A2']['end_text']}); A5 {SLICES['A5']['end_gate']} ({SLICES['A5']['end_text']})", flush=True)
    env = se = mod = None; first = None; new = {}; skipped = []
    for e in todo:
        log = XL.load(str(level / "replay" / f"episode_{e:06d}.npz"))
        key = json.dumps(log["info"].get("env_knobs", {}), sort_keys=True)
        if env is None:
            env, se, mod = _build_env(log["info"], log["setup"], check_legacy=False); first = key
        elif key != first:
            skipped.append(e); continue                                        # another recording setup (scene knobs): its own process
        _reset_to(env, se, mod, log["info"], log["setup"])
        R = relabel(se, mod, log, by[e]); new[e] = R
        old = J(by[e]["slice"]); old_op = J(by[e].get("operated_plate")) or {}
        note = "" if R["model_same"] else "  MODEL DIFFERS FROM THE RECORDING"
        if old_op.get("plate") != R["operated_plate"]["plate"]:
            note += f"  OPERATED PLATE {old_op.get('plate')} -> {R['operated_plate']['plate']} (left alone)"
        print(f"[relabel] ep {e:3d} {len(log['physics']):5d} fr: live {_frames(old)} complete {old.get('complete')}  ->  "
              f"{_frames(R['slice'])} complete {R['slice']['complete']} (wipes counted {R['wipes']}){note}", flush=True)
    if skipped:
        print(f"[relabel] not done here (another recording setup; run again with --episodes {','.join(map(str, skipped))}): {skipped}", flush=True)
    if a.apply and new:
        bak = backup_dir(level, "before_relabel")
        shutil.copy2(f, bak / "episodes.jsonl")
        enc = lambda was, v: json.dumps(v) if isinstance(was, str) else v
        n_done = 0
        for r in rows:
            e = int(r["episode_index"]); R = new.get(e)
            if R is None or not R["model_same"] or (J(r.get("operated_plate")) or {}).get("plate") != R["operated_plate"]["plate"]:
                continue
            old = J(r["slice"])
            live = old.get("live") or {k: old.get(k) for k in ("end_gate", "end_text", "gate_frame", "event_frame", "complete", "stages", "milestones") if k in old}
            sl = dict(R["slice"], live=live, relabelled=dict(tool="relabel_stages.py", time=time.strftime("%Y-%m-%d %H:%M:%S")))
            ins = dict(J(r.get("instruction")) or {}, **{k: v for k, v in R["instruction"].items() if k in ("stages", "about")})
            r["slice"] = enc(r["slice"], sl)
            if "instruction" in r:
                r["instruction"] = enc(r["instruction"], ins)
            if "operated_plate" in r:
                r["operated_plate"] = enc(r["operated_plate"], dict(J(r["operated_plate"]), how=R["operated_plate"]["how"]))
            if "realformat" in r:
                r["realformat"] = enc(r["realformat"], dict(J(r["realformat"]), **R["success"]))
            n_done += 1
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"[relabel] {n_done} episode line(s) of {f} updated; the file as it was: {bak}/episodes.jsonl", flush=True)
    sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    main()
