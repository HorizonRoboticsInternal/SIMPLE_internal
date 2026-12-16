"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Plate coverage of an atomic-slice dataset (2026-11-13; user: "for a1 to a5, only 50 plates were operated for example wipe or
pickup or hold, add this visualization into the pico so operator can see, and also adjust the scene setup, always load new
plate type").

The kitchen's plate set has 50 plate types.  In every A1-A5 episode ONE plate is operated:

    A1  the plate the robot ends up standing in front of (the at-counter gate's box: 0.15-0.55 m ahead, within 0.30 m aside)
    A2  the plate that was lifted (3 cm or more above where it rested)
    A3, A4, A5  the plate in the hand at the start (carried / held over the bin / wiped)

`coverage(level_dir)` counts, per plate type, the saved episodes of a dataset that operated it.  The teleop writes the
operated plate into every episode's line of meta/episodes.jsonl (`operated_plate`); episodes recorded before that are worked
out from what was recorded (A1: the last recorded pelvis pose against the setup's plate spots; A3-A5: the setup's plate in the
hand; A2: not derivable from a lean recording, left uncounted).

The scene setup then loads the least-operated types first (scene_setup.SceneSetups.plate_counts), and `draw_panel` shows the
operator the state in the headset picture: 50 cells (operated / loaded now / not yet), the count, and the plates loaded now.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

A1_BOX = (0.15, 0.55, 0.30)                                  # slices.SLICES["A1"] gate: ahead lo, ahead hi, aside
# what the headset tells the operator to do with the setup's target plate (2026-11-13: "directly tell me which plate should i
# approach, pickup, hold and wipe"); {where} = LEFT / RIGHT on the counter, {hand} = the holding hand
# The subtask sentence of an episode names its plate by what it looks like (user 2026-11-13: "not the left plate, the plate like
# rounded-square plate, for the subtask name change it a1: move to the rounded-square plate for example, same for a2 to a5").
SUBTASK = {"A1": "move to the {plate}", "A2": "pick up the {plate}", "A3": "move the {plate} to the pedal bin",
           "A4": "step on the bin pedal while holding the {plate}", "A5": "wipe the {plate} over the bin"}
# 2026-11-16 proposal, under review (user: "for a2 we need lift up the plate in a level state ... for a3 a4 and a5 where there is no
# ambiguity of which plate it was, you dont need to describe the plate in the subtask name anymore"): A1 and A2 name the plate (two
# plates lie on the counter), A3-A5 do not (one plate, already in the hand); A2-A4 say the plate is kept level. The plate's name stays
# in the episode's `instruction` record (name, full, type) either way. KITCHEN_SUBTASK_WORDING=v2 selects it; v1 stays the default.
SUBTASK_V2 = {"A1": "move to the {plate}", "A2": "pick up the {plate} and lift it level",
              "A3": "move to the pedal bin with the plate in hand, keeping it horizontal",
              "A4": "step on the bin pedal, keeping the plate horizontal",
              "A5": "wipe the plate over the bin, keeping the foot on the pedal"}       # 2026-11-16 user: the foot has to stay on the pedal (it springs back and the lid shuts)
SUBTASK_WORDINGS = {"v1": SUBTASK, "v2": SUBTASK_V2}
# Composed tasks (2026-12-05, slices.SLICES "A1-A5" and the other runs of neighbours): one sentence, the plate named once by the
# first subtask, "it" after that -- "move to the rounded-square plate, pick it up, move it to the pedal bin, step on the bin pedal
# and wipe it over the bin". NEXT_SHORT = the headset's "then" line between recordings.
# Plates in five solid colours (2026-12-05, plate_colors.py; a setup with `plate_colors`): the sentences of the solid49 dataset, word for
# word (its meta/tasks.jsonl) -- the plate is named by its colour, the only thing that tells the two plates apart. A composed task: the
# first subtask's sentence, "it" after that -- "Move to the red plate, pick it up, carry it to the bin, step on the bin pedal and wipe it
# over the bin."
SUBTASK_COLOR = {"A1": "Move to the {color} plate.", "A2": "Pick up the {color} plate.", "A3": "Carry the {color} plate to the bin.",
                 "A4": "Step on the bin pedal with the {color} plate in hand.", "A5": "Wipe the {color} plate over the bin."}
SUBTASK_COLOR_NEXT = {"A2": "pick it up", "A3": "carry it to the bin", "A4": "step on the bin pedal", "A5": "wipe it over the bin"}
SUBTASK_NEXT = {"A2": "pick it up", "A3": "move it to the pedal bin", "A4": "step on the bin pedal", "A5": "wipe it over the bin"}
NEXT_SHORT = {"A2": "pick up", "A3": "to the bin", "A4": "pedal", "A5": "wipe"}


def composed_template(slice_id: str, first: dict) -> str | None:
    """The sentence template ({plate}) of a composed task, None for anything else. `first` = the wording of single subtasks."""
    from simple.teleop.hmv2.slices import parts_of
    parts = parts_of(slice_id)
    if len(parts) < 2 or parts[0] not in first or any(p not in SUBTASK_NEXT for p in parts[1:]):
        return None
    segs = [first[parts[0]]] + [SUBTASK_NEXT[p] for p in parts[1:]]
    return ", ".join(segs[:-1]) + " and " + segs[-1]
MARK_LABEL = {"A1": "MOVE HERE", "A2": "PICK THIS", "A3": "MOVE THIS", "A4": "HOLD THIS", "A5": "WIPE THIS"}
# the plate generator's palette, named (scripts/kitchen_plates/make_plates.py PALETTE, make_set_v2.py); the same words as the
# 2026-11-11 dataset export's instructions
BASE = {(0.96, 0.96, 0.94): "white", (0.97, 0.97, 0.95): "white", (0.98, 0.98, 0.96): "white", (0.99, 0.99, 0.99): "white",
        (0.98, 0.97, 0.92): "white", (0.93, 0.95, 0.97): "white", (0.97, 0.93, 0.88): "cream", (0.86, 0.92, 0.86): "pale green",
        (0.92, 0.88, 0.95): "lavender", (0.95, 0.85, 0.75): "peach", (0.55, 0.7, 0.8): "light blue", (0.2, 0.22, 0.25): "dark grey",
        (0.85, 0.3, 0.25): "red", (0.3, 0.45, 0.35): "dark green"}
ACCENT = {(0.15, 0.35, 0.65): "blue", (0.75, 0.2, 0.2): "red", (0.1, 0.5, 0.45): "teal", (0.55, 0.3, 0.1): "brown", (0.1, 0.4, 0.2): "green",
          (0.4, 0.2, 0.6): "purple", (0.85, 0.85, 0.8): "light grey", (0.95, 0.95, 0.95): "white", (0.8, 0.45, 0.2): "orange",
          (0.2, 0.2, 0.2): "black", (0.98, 0.95, 0.9): "white", (0.9, 0.9, 0.8): "cream", (0.8, 0.65, 0.3): "gold", (0.6, 0.6, 0.62): "grey"}
SHAPE = {"round": "round", "oval": "oval", "squircle": "rounded-square"}
DECOR = {"plain": "", "rim_band": "with a {c} rim band", "dots": "with {c} dots", "radial": "with {c} radial stripes",
         "speckle": "with {c} speckles", "rings": "with {c} rings", "floral": "with {c} flowers"}


def _colour(table: dict, rgb) -> str:
    key = tuple(round(float(v), 2) for v in rgb)
    if key in table:
        return table[key]
    return table[min(table, key=lambda k: sum((a - b) ** 2 for a, b in zip(k, key)))]      # a colour outside the palette: the nearest name


def plate_words(p: dict) -> list[str]:
    """A plate type in words, from the fewest to all: [shape, colour + shape, colour + shape + decoration], e.g.
    ["rounded-square plate", "peach rounded-square plate", "peach rounded-square plate with orange speckles"]."""
    kind = "wide-rim pasta plate" if p.get("family") == "pasta" else "plate"
    shape = SHAPE.get(p.get("plan"), p.get("plan") or "")
    base = _colour(BASE, p["base_rgb"])
    tail = DECOR.get(p.get("decor"), "").format(c=_colour(ACCENT, p["accent_rgb"]))
    if tail.startswith("with a ") and tail[7:8] in "aeiou":
        tail = "with an " + tail[7:]
    l1 = f"{shape} {kind}".strip(); l2 = f"{base} {l1}"; l3 = f"{l2} {tail}".strip()
    return [l1, l2, l3]


def unique_names(manifest: dict | None) -> list[str] | None:
    """The plate set's fixed name per type (user 2026-11-15: "for each plate it needs to have a unique name"): names.json next to
    the set's manifest.json (scripts/kitchen_plates/plate_names.py). Found by matching the manifest's plate ids against the known
    plate sets (KITCHEN_PLATES, then data/kitchen_plates*); cached on the manifest dict. None when no names.json fits."""
    if not manifest or not manifest.get("plates"):
        return None
    if "_unique_names" in manifest:
        return manifest["_unique_names"]
    ids = [p.get("id") for p in manifest["plates"]]
    root = Path(__file__).resolve().parents[4]
    cands = [os.environ.get("KITCHEN_PLATES")] + [str(d) for d in sorted((root / "data").glob("kitchen_plates*"))]
    found = None
    for d in cands:
        if not d or not (Path(d) / "names.json").is_file():
            continue
        N = json.loads((Path(d) / "names.json").read_text())
        if N.get("ids") == ids and N.get("manifest_made") == manifest.get("made"):
            found = list(N["names"]); break
    manifest["_unique_names"] = found
    return found


def plate_names(setup: dict, manifest: dict | None) -> dict:
    """{plate: {name, full}} for the setup's plates. Since 2026-11-15 `name` = `full` = the type's unique name from the set's
    names.json (unique_names): the same plate type has the same name in every scene and every slice, and no two types share one.
    Without a names.json: the full description."""
    P = (manifest or {}).get("plates") or []
    ids = {k: plate_type(setup, k) for k in ("plate_a", "plate_b")}
    ids = {k: v for k, v in ids.items() if v is not None and v < len(P)}
    U = unique_names(manifest)
    nm = {k: (U[v] if U and v < len(U) else plate_words(P[v])[2]) for k, v in ids.items()}
    return {k: dict(name=n, full=n) for k, n in nm.items()}       # the same type twice in a scene: the same name for both (either is right; the headset rings the target)


def plate_names_by_contrast(setup: dict, manifest: dict | None) -> dict:
    """The naming used until 2026-11-15 (kept for comparison): the shortest wording that tells the two plates of the scene apart."""
    P = (manifest or {}).get("plates") or []
    ids = {k: plate_type(setup, k) for k in ("plate_a", "plate_b")}
    ids = {k: v for k, v in ids.items() if v is not None and v < len(P)}
    W = {k: plate_words(P[v]) for k, v in ids.items()}
    out = {k: dict(name=w[0], full=w[2]) for k, w in W.items()}
    if len(W) < 2:
        return out
    a, b = W["plate_a"], W["plate_b"]
    for lv in range(3):
        if a[lv] != b[lv]:
            out["plate_a"]["name"], out["plate_b"]["name"] = a[lv], b[lv]
            return out
    out["plate_a"]["name"], out["plate_b"]["name"] = a[2], b[2]
    return out


def subtask(slice_id: str, setup: dict, manifest: dict | None, plate: str | None = None, wording: str | None = None) -> dict | None:
    """The subtask sentence for a setup, naming a plate by its looks: {text, plate, type, name, full}. `plate` = the plate to
    name (the operated one, when an episode is saved); default the setup's target. `wording`: v1 (default) or v2 (SUBTASK_V2);
    default KITCHEN_SUBTASK_WORDING, else v1."""
    import os
    if (setup or {}).get("plate_colors") and wording is None:               # five solid colours: solid49's sentences, the plate named by its colour
        return _subtask_color(slice_id, setup, plate)
    wording = wording or os.environ.get("KITCHEN_SUBTASK_WORDING", "v1")
    if wording not in SUBTASK_WORDINGS:
        raise ValueError(f"subtask wording {wording!r}: one of {sorted(SUBTASK_WORDINGS)}")
    SUBTASK = SUBTASK_WORDINGS[wording]
    if slice_id not in SUBTASK:
        tpl = composed_template(slice_id, SUBTASK) if slice_id else None
        if tpl is None:
            return None
        SUBTASK = {slice_id: tpl}
    name = plate or (target_of(setup) or {}).get("plate")
    names = plate_names(setup, manifest)
    if not name or name not in names:
        return dict(text=SUBTASK[slice_id].format(plate="plate"), plate=name, type=plate_type(setup, name), name="plate", full="plate")
    return dict(text=SUBTASK[slice_id].format(plate=names[name]["name"]), plate=name, type=plate_type(setup, name), **names[name])


def _subtask_color(slice_id: str, setup: dict, plate: str | None) -> dict | None:
    """subtask() for a setup with plate colours: {text, plate, type, name, full, color, wording}."""
    from simple.teleop.hmv2.slices import parts_of
    if slice_id in SUBTASK_COLOR:
        tpl = SUBTASK_COLOR[slice_id]
    else:
        parts = parts_of(slice_id) if slice_id else ()
        if len(parts) < 2 or parts[0] not in SUBTASK_COLOR or any(q not in SUBTASK_COLOR_NEXT for q in parts[1:]):
            return None
        segs = [SUBTASK_COLOR[parts[0]].rstrip(".")] + [SUBTASK_COLOR_NEXT[q] for q in parts[1:]]
        tpl = ", ".join(segs[:-1]) + " and " + segs[-1] + "."
    name = plate or (target_of(setup) or {}).get("plate")
    color = (setup.get("plate_colors") or {}).get(name) if name else None
    if color is None:                                                       # no plate to name: the sentence without a colour
        return dict(text=tpl.replace("{color} ", ""), plate=name, type=plate_type(setup, name), name="plate", full="plate", wording="solid5")
    return dict(text=tpl.format(color=color), plate=name, type=plate_type(setup, name), name=f"{color} plate", full=f"{color} plate",
                color=color, wording="solid5")


STREAM_CAMERA = "hbvcam_left_pinhole"                        # the headset's picture (robot_variants.PINHOLE_CAMERA)


def target_of(setup: dict) -> dict | None:
    """The setup's target plate {plate, type, where}; worked out for setups sampled before the field existed."""
    t = (setup or {}).get("target_plate")
    if t:
        return t
    preset = (setup or {}).get("preset") or {}
    held = preset.get("plate_in_hand") or {}
    if held.get("plate"):
        return dict(plate=held["plate"], type=plate_type(setup, held["plate"]), where=f"{held.get('side', 'right')} hand")
    return None


def instruction(setup: dict, manifest: dict | None = None) -> str | None:
    """The headset's instruction line for a setup: the subtask sentence in capitals + the plate's number, e.g.
    "PICK UP THE ROUNDED-SQUARE PLATE  #28"."""
    t = target_of(setup); sl = (setup or {}).get("slice")
    st = subtask(sl, setup, manifest) if t else None
    if not st:
        return None
    return st["text"].rstrip(".").upper() + (f"  #{t['type']}" if t.get("type") is not None else "")


def then_line(setup: dict) -> str | None:
    """Composed tasks: what follows the first subtask, for a second headset line: "then: pick up > to the bin > pedal > wipe
    (one recording)". None for a single slice."""
    from simple.teleop.hmv2.slices import parts_of
    ts = (setup or {}).get("task_slice")
    parts = parts_of(ts) if ts else ()
    if len(parts) < 2:
        return None
    return f"{ts} in ONE recording, then: " + " > ".join(NEXT_SHORT.get(p, p) for p in parts[1:])


def project(m, d, cam: int, p) -> tuple[float, float, float]:
    """A world point in the picture of a MuJoCo camera with pixel intrinsics: (u, v, depth). Checked against segmentation renders
    of the plates in the kitchen: 5-15 px off a plate's centroid at 1280 x 720."""
    W, H = (int(v) for v in m.cam_resolution[cam])
    fx = float(m.cam_intrinsic[cam][0] / m.cam_sensorsize[cam][0] * W); fy = float(m.cam_intrinsic[cam][1] / m.cam_sensorsize[cam][1] * H)
    px = float(m.cam_intrinsic[cam][2] / m.cam_sensorsize[cam][0] * W); py = float(m.cam_intrinsic[cam][3] / m.cam_sensorsize[cam][1] * H)
    pc = d.cam_xmat[cam].reshape(3, 3).T @ (np.asarray(p, dtype=float) - d.cam_xpos[cam])
    z = -float(pc[2])                                           # the camera looks along -z, x right, y up
    if abs(z) < 1e-6:
        return 0.0, 0.0, 0.0
    return W / 2 + fx * float(pc[0]) / z + px, H / 2 - fy * float(pc[1]) / z + py, z


def mark_state(m, d, setup: dict, manifest: dict | None, recording: bool, touched: bool = False, label_slice: str | None = None) -> dict | None:
    """Where the target plate is in the headset picture right now, for the overlay's ring: {u, v, r (px), label, strong} in the
    camera's own pixels, or {edge: (dx, dy)} when the plate is outside the picture. None when there is nothing to mark: no
    target, no pinhole camera, a plate in the hand while recording, or a counter plate the hands are already on."""
    import mujoco
    t = target_of(setup)
    if not t:
        return None
    held = "hand" in t["where"]
    if recording and (held or touched):
        return None
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, STREAM_CAMERA)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "k_" + t["plate"])
    if cam < 0 or b < 0 or float(m.cam_sensorsize[cam][0]) <= 0:
        return None
    W, H = (int(v) for v in m.cam_resolution[cam])
    u, v, z = project(m, d, cam, d.xpos[b])
    rad = 0.11
    if manifest and t.get("type") is not None:
        rad = float(manifest["plates"][int(t["type"])]["diameter_mm"]) / 2000.0
    label = MARK_LABEL.get(label_slice or setup.get("slice"), "THIS PLATE")   # label_slice: a composed task's subtask of the moment
    if z <= 0.05 or not (0 <= u < W and 0 <= v < H):           # behind the camera or outside the picture: an arrow at the edge
        pc = d.cam_xmat[cam].reshape(3, 3).T @ (d.xpos[b] - d.cam_xpos[cam])
        dx, dy = float(pc[0]), -float(pc[1]); n = max(float(np.hypot(dx, dy)), 1e-6)
        return dict(edge=(dx / n, dy / n), W=W, H=H, label=label, strong=not recording)
    fx = float(m.cam_intrinsic[cam][0] / m.cam_sensorsize[cam][0] * W)
    return dict(u=float(u), v=float(v), r=float(np.clip(1.15 * fx * rad / z, 18.0, 0.45 * H)), W=W, H=H, label=label, strong=not recording)


def draw_mark(frame, off: int, w: int, h: int, M: dict) -> None:
    """The ring on the target plate (or the edge arrow toward it) in one eye's picture; M is in the camera's pixels, the picture
    may be shown at another size."""
    import cv2
    yellow, black = (60, 220, 255), (0, 0, 0)
    sx, sy = w / float(M["W"]), h / float(M["H"]); s = max(0.5, h / 720.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    if "edge" in M:                                              # the plate is out of the picture: an arrow at the edge pointing to it
        dx, dy = M["edge"]
        cx, cy = off + w / 2, h / 2
        k = min((0.36 * w) / max(abs(dx), 1e-6), (0.36 * h) / max(abs(dy), 1e-6))
        tip = (int(cx + dx * k), int(cy + dy * k)); tail = (int(cx + dx * (k - 60 * s)), int(cy + dy * (k - 60 * s)))
        cv2.arrowedLine(frame, tail, tip, black, int(8 * s), cv2.LINE_AA, tipLength=0.45)
        cv2.arrowedLine(frame, tail, tip, yellow, int(4 * s), cv2.LINE_AA, tipLength=0.45)
        if M["strong"]:
            cv2.putText(frame, M["label"], (max(off + 8, min(tail[0] - 60, off + w - 180)), max(24, min(tail[1] - 12, h - 12))), font, 0.7 * s, black, int(4 * s), cv2.LINE_AA)
            cv2.putText(frame, M["label"], (max(off + 8, min(tail[0] - 60, off + w - 180)), max(24, min(tail[1] - 12, h - 12))), font, 0.7 * s, yellow, max(1, int(2 * s)), cv2.LINE_AA)
        return
    c = (int(off + M["u"] * sx), int(M["v"] * sy)); r = int(M["r"] * sx)
    th = int((5 if M["strong"] else 2) * s)
    cv2.circle(frame, c, r, black, th + int(3 * s), cv2.LINE_AA)
    cv2.circle(frame, c, r, yellow, max(1, th), cv2.LINE_AA)
    if M["strong"]:
        (tw, thh), _ = cv2.getTextSize(M["label"], font, 0.8 * s, 2)
        org = (int(np.clip(c[0] - tw / 2, off + 6, off + w - tw - 6)), int(max(thh + 8, c[1] - r - 12 * s)))
        cv2.putText(frame, M["label"], org, font, 0.8 * s, black, int(5 * s), cv2.LINE_AA)
        cv2.putText(frame, M["label"], org, font, 0.8 * s, yellow, max(1, int(2 * s)), cv2.LINE_AA)


def plate_type(setup: dict, name: str | None):
    if not name:
        return None
    v = setup.get("plate") if name == "plate_a" else setup.get("plate_b")
    return None if v is None else int(v)


def in_front(pelvis_xy, yaw: float, xy, box=A1_BOX):
    """(ahead, left, inside the box) of a world point seen from the pelvis."""
    f = np.array([np.cos(yaw), np.sin(yaw)]); v = np.asarray(xy, dtype=float)[:2] - np.asarray(pelvis_xy, dtype=float)[:2]
    ahead, left = float(f @ v), float(-f[1] * v[0] + f[0] * v[1])
    return ahead, left, bool(box[0] <= ahead <= box[1] and abs(left) <= box[2])


def _from_recording(row: dict, setup: dict, level_dir: Path) -> dict | None:
    """The operated plate of an episode saved before the teleop recorded it."""
    preset = setup.get("preset") or {}
    held = (preset.get("plate_in_hand") or {}).get("plate")
    if held:
        return dict(plate=held, type=plate_type(setup, held), how="the plate in the hand at the start", derived=True)
    if setup.get("slice") == "A1" and preset.get("plate_spots"):
        import pyarrow.parquet as pq
        p = level_dir / "data" / "chunk-000" / f"episode_{int(row['episode_index']):06d}.parquet"
        if not p.exists():
            return None
        pose = np.asarray(pq.read_table(p, columns=["states.robot.root_pose"])["states.robot.root_pose"][-1].as_py(), dtype=float)
        qx, qy, qz, qw = pose[3:7]                           # the real-format root pose: position + quaternion x y z w
        yaw = float(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        best = None
        for name, spot in preset["plate_spots"].items():
            ahead, left, ok = in_front(pose[:2], yaw, spot[:2])
            if ok and (best is None or abs(left) < best[0]):
                best = (abs(left), name)
        if best is None:
            return None
        return dict(plate=best[1], type=plate_type(setup, best[1]), how="in front of the robot at the end (from the recording)", derived=True)
    return None


def coverage(level_dir, n_plates: int = 50) -> dict:
    """{counts: {type: episodes}, episodes: [(episode, plate, type, how)], unknown: [episode]} of a dataset's saved episodes."""
    level_dir = Path(level_dir)
    out = dict(counts={}, episodes=[], unknown=[], excluded=[], n_plates=int(n_plates))
    meta = level_dir / "meta" / "episodes.jsonl"
    if not meta.exists():
        return out
    J = lambda v: json.loads(v) if isinstance(v, str) else v
    for line in meta.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("excluded"):                                  # marked as not to be used (exclude_episodes.py): its plate is still owed
            out["excluded"].append(int(row["episode_index"]))
            continue
        setup = J(row.get("scene_setup")) or {}
        op = J(row.get("operated_plate")) if "operated_plate" in row else _from_recording(row, setup, level_dir)
        if not op or op.get("type") is None:
            out["unknown"].append(int(row["episode_index"]))
            continue
        t = int(op["type"])
        out["counts"][t] = out["counts"].get(t, 0) + 1
        out["episodes"].append((int(row["episode_index"]), op["plate"], t, op.get("how", "")))
    return out


def summary(cov: dict) -> str:
    n = cov["n_plates"]; done = sorted(t for t, c in cov["counts"].items() if c > 0)
    left = [t for t in range(n) if t not in cov["counts"]]
    return (f"{len(done)} of {n} plate types operated in {len(cov['episodes'])} episodes, {len(left)} left"
            + (f" ({', '.join(map(str, left))})" if 0 < len(left) <= 30 else "")
            + (f"; {len(cov['unknown'])} episode(s) with no operated plate" if cov["unknown"] else "")
            + (f"; {len(cov['excluded'])} excluded episode(s) not counted" if cov.get("excluded") else ""))


# ---------------------------------------------------------------------------------------------- the headset panel
def panel_state(counts: dict, n_plates: int, setup: dict, manifest: dict | None) -> dict:
    """What the headset panel shows for the current setup: per-type counts, the plates loaded now and what they look like."""
    preset = setup.get("preset") or {}
    held = (preset.get("plate_in_hand") or {}).get("plate")
    spots = preset.get("plate_spots") or {}
    now = []
    names = [held] if held else [n for n in ("plate_a", "plate_b") if plate_type(setup, n) is not None]
    for name in names:
        t = plate_type(setup, name)
        if t is None:
            continue
        if held:
            where = "in the hand"
        elif len(spots) == 2 and name in spots:                 # +y is the robot's left when it faces the counter
            other = next(v for k, v in spots.items() if k != name)
            where = "left" if spots[name][1] > other[1] else "right"
        else:
            where = name[-1].upper()
        p = (manifest or {}).get("plates", [{}] * (t + 1))[t] if manifest else {}
        now.append(dict(name=name, type=t, where=where, count=int(counts.get(t, 0)), words=(plate_names(setup, manifest).get(name) or {}).get("name", where),
                        base=[int(round(255 * c)) for c in p.get("base_rgb", (0.9, 0.9, 0.9))][::-1],       # BGR
                        accent=[int(round(255 * c)) for c in p.get("accent_rgb", (0.5, 0.5, 0.5))][::-1]))
    if setup.get("plate_colors"):                                           # five solid colours: the disc and the words are the colour
        from simple.teleop.hmv2 import plate_colors as PCOL
        for x in now:
            c = PCOL.of(setup, x["name"])
            if c:
                x["base"] = x["accent"] = PCOL.bgr255(c); x["words"] = f"{c} plate"
    tgt = target_of(setup)
    for x in now:
        x["target"] = bool(tgt and x["name"] == tgt["plate"])
    now.sort(key=lambda x: not x["target"])
    return dict(counts=[int(counts.get(t, 0)) for t in range(n_plates)], now=now, done=int(sum(1 for t in range(n_plates) if counts.get(t, 0) > 0)),
                n=int(n_plates), held=bool(held), instruction=instruction(setup, manifest), then=then_line(setup))


def status_line(P: dict) -> str:
    """One overlay line for while a recording runs (the panel is only shown between recordings)."""
    return P.get("instruction_now") or P.get("instruction") or f"plates {P['done']}/{P['n']}"   # instruction_now: a composed task's subtask of the moment


def draw_panel(frame, x0: int, y0: int, h: int, P: dict) -> None:
    """The plate panel in one eye's picture (BGR frame), its top-left corner at (x0, y0) -- the overlay puts it under the status
    lines. 10 x 5 cells, one per plate type: green = operated, yellow frame = loaded now; under them the plates loaded now as
    discs in their own colours with their numbers."""
    import cv2
    s = 1.25 * max(0.5, h / 720.0)
    cell, gap, cols = int(20 * s), int(4 * s), 10
    rows = (P["n"] + cols - 1) // cols
    gw, gh = cols * cell + (cols - 1) * gap, rows * cell + (rows - 1) * gap
    row_h = int(26 * s)
    pad, title_h, now_h = int(8 * s), int(24 * s), int(10 * s) + row_h * max(1, len(P["now"]))
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = [("TARGET " if x.get("target") else "") + f"#{x['type']} {x.get('words', x['where'])}" for x in P["now"]]
    lw = max([cv2.getTextSize(t, font, 0.45 * s, 1)[0][0] for t in labels] or [0]) + int(30 * s)
    pw, ph = max(gw, lw) + 2 * pad, title_h + gh + now_h + 2 * pad
    roi = frame[y0:y0 + ph, x0:x0 + pw]
    if roi.shape[0] != ph or roi.shape[1] != pw:
        return
    roi[:] = (roi.astype(np.uint16) * 2 // 5).astype(np.uint8)                     # darken the picture behind the panel
    green, yellow, grey, white = (90, 205, 95), (60, 220, 255), (135, 135, 135), (255, 255, 255)
    cv2.putText(frame, f"plates operated {P['done']}/{P['n']}", (x0 + pad, y0 + pad + int(14 * s)), font, 0.5 * s, white, max(1, int(s)), cv2.LINE_AA)
    now = {x["type"] for x in P["now"]}
    gx, gy = x0 + pad, y0 + pad + title_h
    for t in range(P["n"]):
        cx, cy = gx + (t % cols) * (cell + gap), gy + (t // cols) * (cell + gap)
        if P["counts"][t] > 0:
            cv2.rectangle(frame, (cx, cy), (cx + cell, cy + cell), green, -1)
        else:
            cv2.rectangle(frame, (cx, cy), (cx + cell, cy + cell), grey, 1)
        if t in now:                                                               # loaded now: the target in yellow, the other plate in white
            is_t = any(x["type"] == t and x.get("target") for x in P["now"])
            cv2.rectangle(frame, (cx - 2, cy - 2), (cx + cell + 2, cy + cell + 2), yellow if is_t else white, max(2, int((3 if is_t else 1) * s)))
    ny = gy + gh + int(22 * s) - row_h
    nx = gx
    for x in P["now"]:                                                             # the plates loaded now, one row each: a disc in the plate's colours + its number
        ny += row_h
        r = int(10 * s)
        cv2.circle(frame, (nx + r, ny), r, tuple(x["base"]), -1); cv2.circle(frame, (nx + r, ny), r, tuple(x["accent"]), max(2, int(2 * s)))
        label = ("TARGET " if x.get("target") else "") + f"#{x['type']} {x.get('words', x['where'])}"
        cv2.putText(frame, label, (nx + 2 * r + int(5 * s), ny + int(5 * s)), font, 0.45 * s, yellow if x.get("target") else white, max(1, int(s)), cv2.LINE_AA)
