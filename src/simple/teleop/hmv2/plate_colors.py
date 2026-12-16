"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Plates in five solid colours (2026-12-05; user: "make the plate only 5 colors and update the instructions", after the
solid49 dataset -- kitchen_a1_a5_50hz_server_20261116/solid49-mujoco, section "plate randomization").

The plate keeps its shape (the plate set's type), only its look changes: no pattern, one of five colours.

    red #D55E00   blue #0072B2   yellow #F0E442   green #009E73   purple #CC79A7

As in solid49 the drawn colour is the sRGB value x 0.55 (the scene's lights would wash the full value out), the plate's
texture is taken off (geom_matid = -1) and nothing physical changes: only the plates' visual meshes are touched.

A setup carries its colours as `setup["plate_colors"] = {set: "solid5", plate_a: "red", plate_b: "blue"}`:

    target plate   the colour used least often by the saved episodes of the dataset being recorded (a tie: drawn by the seed)
    other plate    one of the other four, drawn by the seed (the two plates of a scene never share a colour)

`apply(model, setup)` recolours the compiled MuJoCo model in place.  It has to run after EVERY env.reset() (the scene is
compiled again) and before the model is hashed for a recording: the teleop does it at its three resets, the replay tools in
replay_hmv2._reset_to -- a recorded setup holds the colours, so a replay builds the same model, bit for bit.

The sentences are solid49's (plate_cover.SUBTASK_COLOR): "Move to the red plate." ... "Wipe the red plate over the bin."
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SET = "solid5"
DIFFUSE = 0.55                                               # solid49's diffuse_scale (color_encoding.py)
PALETTE = [("red", "#D55E00"), ("blue", "#0072B2"), ("yellow", "#F0E442"), ("green", "#009E73"), ("purple", "#CC79A7")]
NAMES = [n for n, _ in PALETTE]
HEX = dict(PALETTE)
PLATES = ("plate_a", "plate_b")


def srgb(name: str) -> list[float]:
    """The colour as named: sRGB 0..1."""
    h = HEX[name].lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def render_rgb(name: str) -> list[float]:
    """What the plate's geom gets: sRGB x 0.55."""
    return [DIFFUSE * v for v in srgb(name)]


def bgr255(name: str) -> list[int]:
    """For the headset panel's disc (OpenCV)."""
    return [int(round(255 * v)) for v in srgb(name)][::-1]


def _h(*key) -> int:
    return int(hashlib.sha256(":".join(str(k) for k in key).encode()).hexdigest()[:8], 16)


def draw(seed: int, counts: dict | None = None) -> tuple[str, str]:
    """(target colour, other colour) for a setup seed. `counts` = {colour: saved episodes with that target colour}."""
    c = counts or {}
    lo = min(int(c.get(n, 0)) for n in NAMES)
    cand = [i for i, n in enumerate(NAMES) if int(c.get(n, 0)) == lo]
    t = cand[_h("target", int(seed), SET) % len(cand)]
    o = (t + 1 + _h("other", int(seed), SET) % 4) % 5        # solid49's rule: one of the four other colours
    return NAMES[t], NAMES[o]


def assign(setup: dict, target_plate: str | None, counts: dict | None = None) -> dict:
    """The setup's `plate_colors` record. target_plate = plate_a / plate_b (plate_cover.target_of); None: plate_a."""
    tp = target_plate if target_plate in PLATES else "plate_a"
    other = "plate_b" if tp == "plate_a" else "plate_a"
    tc, oc = draw(int(setup.get("seed") or 0), counts)
    return {"set": SET, tp: tc, other: oc}


def of(setup: dict | None, plate: str | None) -> str | None:
    """The colour name of a plate of a setup, None when the setup has no plate colours."""
    return ((setup or {}).get("plate_colors") or {}).get(plate) if plate else None


def plate_geoms(m, plate: str) -> list[int]:
    """The visual geoms of a plate body (k_plate_a / k_plate_b): the ones that collide with nothing."""
    import mujoco
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "k_" + plate)
    if b < 0:
        return []
    return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b and int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0]


def apply(m, setup: dict | None) -> list[tuple[str, str]]:
    """Recolour the plates of a compiled model in place as the setup says. Returns [(plate, colour)] (empty: nothing to do).
    Raises when a setup asks for colours and a plate of it has no visual geom (never recolour half a scene silently)."""
    cols = (setup or {}).get("plate_colors")
    if not cols:
        return []
    if cols.get("set") != SET:
        raise ValueError(f"plate_colors set {cols.get('set')!r}: this code knows {SET!r}")
    done = []
    for plate in PLATES:
        name = cols.get(plate)
        if name is None:
            continue
        if name not in HEX:
            raise ValueError(f"plate_colors[{plate}] = {name!r}: one of {NAMES}")
        gs = plate_geoms(m, plate)
        if not gs:
            raise RuntimeError(f"plate_colors: no visual geom on body k_{plate} in this scene")
        for g in gs:
            m.geom_matid[g] = -1                                 # the plate's pattern off
            m.geom_rgba[g, :3] = render_rgb(name)                # alpha as it was
        done.append((plate, name))
    return done


def describe(setup: dict | None, target_plate: str | None = None) -> str:
    cols = (setup or {}).get("plate_colors") or {}
    return ", ".join(f"{p}{' (target)' if p == target_plate else ''} {cols[p]}" for p in PLATES if cols.get(p))


def counts(level_dir) -> dict:
    """{colour: saved episodes whose plate (the operated one, else the setup's target) had it} of a dataset.
    Episodes marked `excluded` are not counted."""
    out = {n: 0 for n in NAMES}
    meta = Path(level_dir) / "meta" / "episodes.jsonl"
    if not meta.exists():
        return out
    J = lambda v: json.loads(v) if isinstance(v, str) else v
    for line in meta.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("excluded"):                                  # marked as not to be used (exclude_episodes.py)
            continue
        c = (J(row.get("instruction")) or {}).get("color")
        if c is None:
            setup = J(row.get("scene_setup")) or {}
            op = J(row.get("operated_plate")) or {}
            c = of(setup, op.get("plate") or op.get("target") or (J(setup.get("target_plate")) or {}).get("plate"))
        if c in out:
            out[c] += 1
    return out
