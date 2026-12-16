"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

The kitchen's white counter made solid (2026-12-05; user, after a recorded episode whose hand went into the counter:
"there were some overlaping to the white counter, this is not ideal, please make counter soild").

The peninsula is DRAWN bigger than it COLLIDES.  The kit gives it collision boxes for the worktop slab, a 5 cm back step up
to 0.86 m, the cabinet volumes and thin backings behind the fronts; these drawn parts have none, so a hand, a foot or a
plate goes straight through them (kitchen frame, m; measured from the drawn meshes, counter_solid_check.py measures again):

    back wall      the raised wall behind the worktop, drawn up to 1.065 m (11 cm thick, the step collides only to 0.86 m)
    bar ledge      the slab on top of that wall (42 cm deep, top at 1.10 m)
    corner top     the worktop slab running on past the peninsula toward the sink run
    end panel      the white panel closing the peninsula's end, next to the pedal bin (25 mm in front of the kit's partition)
    lower fronts   the six cabinet fronts under the drawers (31 mm in front of the kit's boxes)
    plinth         the steel base under the cabinets (its face is 36 mm in front of the kit's boxes)
    drawer fronts  the six drawer fronts (35 mm in front of the kit's backings); they slide with their drawers

KITCHEN_COUNTER_SOLID=1 (the teleop's --counter-solid) adds one invisible collision box per part, with the worktop's contact
parameters.  Default 0: the scene exactly as it was, so every recording made before the knob rebuilds bit for bit; the
knob is one of the KITCHEN_* knobs a recording stores, and its replay sets it again (a recording without it: 0).

Two details:
  * the bin lid, fully open, swings 12 mm into the drawn end panel (the kit's partition lets it).  A solid panel would stop
    the lid at 0.9 rad, short of the 1.3 rad the pedal subtask asks for -- so the end panel is its own static body and the
    pair (end panel, bin lid) is excluded from collision.  Robot, plates and everything else collide with it.
  * a drawn drawer front reaches 9 mm up into the worktop slab; its collision box stops 1 mm under the slab (as the kit's
    backing does), or the drawer would rub on the worktop.

The boxes go in after the kit has attached the kitchen and before the scene compiles (`install` wraps the kit's
attach_kitchen; the kit's own files are not touched).
"""

from __future__ import annotations

import os

KNOB = "KITCHEN_COUNTER_SOLID"
PREFIX = "k_solid_"                                              # every geom / body added here
# the kit's worktop box: the frame the boxes are placed in and the check that the kitchen is the one that was measured
REF_GEOM, REF_POS, REF_SIZE = "k_peninsula_worktop", (-0.86, 1.27, 0.831), (0.35, 1.035, 0.016)
LID_BODY = "k_bin_lid"

# kitchen frame, (lo xyz, hi xyz): static parts
STATIC = {
    "back_wall":  ((-1.2550, 0.2050, -0.0250), (-1.1450, 2.9550, 1.0650)),
    "bar_ledge":  ((-1.5400, 0.1800, 1.0600), (-1.1200, 2.9800, 1.1000)),
    "corner_top": ((-1.2100, 2.3000, 0.8150), (-0.5100, 2.9400, 0.8470)),
    "plinth":     ((-1.1000, 0.2650, -0.0250), (-0.5600, 2.2950, 0.0750)),
}
for _n, (_y0, _y1) in enumerate(((0.268, 0.600), (0.606, 0.937), (0.943, 1.275), (1.281, 1.612), (1.618, 1.949), (1.955, 2.287)), start=1):
    STATIC[f"lower_front_{_n}"] = ((-0.6005, _y0, 0.0645), (-0.5695, _y1, 0.6855))
END_PANEL = ((-1.1010, 0.2345, 0.0430), (-0.5910, 0.2595, 0.8230))   # its own body, see above
# drawer body frame (k_peninsula_drawer_N): the drawn front is x -0.0175..0.0175, z -0.0055..0.1195; the box stops at z 0.110
DRAWER_X, DRAWER_Z = (-0.0175, 0.0175), (-0.0055, 0.1100)
DRAWER_HALF_Y = {1: 0.1660, 2: 0.1655, 3: 0.1660, 4: 0.1655, 5: 0.1655, 6: 0.1660}


def enabled() -> bool:
    v = os.environ.get(KNOB, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{KNOB}={v!r}: 0 or 1")
    return v == "1"


def names() -> list[str]:
    """The geoms a solid counter adds."""
    return ([PREFIX + n for n in STATIC] + [PREFIX + "end_panel"] + [f"{PREFIX}drawer_{n}_front" for n in DRAWER_HALF_Y])


def _box(lo, hi):
    return [(a + b) / 2.0 for a, b in zip(lo, hi)], [(b - a) / 2.0 for a, b in zip(lo, hi)]


def add(spec) -> list[str]:
    """Add the boxes to a spec the kitchen has been attached to (prefix k_). Returns their names."""
    import mujoco
    ref = spec.geom(REF_GEOM)
    if ref is None:
        raise RuntimeError(f"{KNOB}=1: no {REF_GEOM} in the scene (is this the kitchen?)")
    if max(abs(float(a) - b) for a, b in zip(list(ref.pos) + list(ref.size), REF_POS + REF_SIZE)) > 1e-6:
        raise RuntimeError(f"{KNOB}=1: {REF_GEOM} is at {list(ref.pos)} size {list(ref.size)}, measured {REF_POS} {REF_SIZE}: "
                           "the kitchen changed, measure the drawn counter again (counter_solid_check.py)")
    frame = ref.frame                                            # the kitchen's frame in the world
    like = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0.0, 0.0, 0.0, 0.0], group=3, contype=1, conaffinity=1,
                condim=int(ref.condim), friction=list(ref.friction), solref=list(ref.solref), solimp=list(ref.solimp))
    done = []
    for name, (lo, hi) in STATIC.items():
        pos, size = _box(lo, hi)
        g = spec.worldbody.add_geom(name=PREFIX + name, pos=pos, size=size, **like)
        g.set_frame(frame); done.append(g.name)
    pos, size = _box(*END_PANEL)
    body = spec.worldbody.add_body(name=PREFIX + "end_panel", pos=pos)
    body.set_frame(frame)
    done.append(body.add_geom(name=PREFIX + "end_panel", pos=[0.0, 0.0, 0.0], size=size, **like).name)
    if spec.body(LID_BODY) is None:
        raise RuntimeError(f"{KNOB}=1: no {LID_BODY} in the scene")
    spec.add_exclude(name=PREFIX + "end_panel_lid", bodyname1=PREFIX + "end_panel", bodyname2=LID_BODY)
    for n, hy in DRAWER_HALF_Y.items():
        drawer = spec.body(f"k_peninsula_drawer_{n}")
        if drawer is None:
            raise RuntimeError(f"{KNOB}=1: no k_peninsula_drawer_{n} in the scene")
        pos, size = _box((DRAWER_X[0], -hy, DRAWER_Z[0]), (DRAWER_X[1], hy, DRAWER_Z[1]))
        done.append(drawer.add_geom(name=f"{PREFIX}drawer_{n}_front", pos=pos, size=size, mass=0.0, **like).name)   # no mass: the drawer moves as before
    return done


def install(mod) -> None:
    """Hook `add` in behind the kitchen kit's attach_kitchen (scene module `mod`): in the module and in the engine's
    patched scene build, which holds its own reference to it.  Does nothing to the scene unless the knob is 1."""
    orig = getattr(mod, "attach_kitchen", None)
    if orig is None:
        raise RuntimeError(f"{getattr(mod, '__name__', mod)} has no attach_kitchen: the kitchen kit changed, counter_solid needs a new hook")
    if getattr(orig, "_counter_solid", False):
        return

    def attach_kitchen(spec, task):
        spec = orig(spec, task)
        if enabled():
            add(spec)
        return spec

    attach_kitchen._counter_solid = True
    from simple.engines.mujoco import MujocoSimulator
    if getattr(MujocoSimulator, "_kitchen_patched", False):         # the kit patched the scene build at import: swap its reference
        scope = MujocoSimulator._setup_scene.__globals__
        if scope.get("attach_kitchen") is not orig:
            raise RuntimeError("the kitchen kit's scene patch does not call attach_kitchen the way it did: counter_solid needs a new hook")
        scope["attach_kitchen"] = attach_kitchen
    mod.attach_kitchen = attach_kitchen                             # ... and a patch made later picks this one up


def verify(m) -> bool:
    """A compiled model has the boxes exactly when the knob says so (never a recording that claims a solid counter without
    one). Returns whether the counter is solid."""
    import mujoco
    have = [n for n in names() if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0]
    if enabled() and len(have) != len(names()):
        raise RuntimeError(f"{KNOB}=1 but the scene has {len(have)} of the {len(names())} counter boxes: the hook did not run")
    if not enabled() and have:
        raise RuntimeError(f"{KNOB}=0 but the scene has counter boxes {have[:3]}...")
    return bool(have)


def geom_ids(m) -> set[int]:
    import mujoco
    return {g for g in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names()) if g >= 0}


def contacts(m, d, solid: set[int] | None = None) -> list[tuple[str, str, str, float]]:
    """(added box, other geom, other body, depth m) of every contact with an added box in the current state."""
    solid = geom_ids(m) if solid is None else solid
    out = []
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in solid) == (g2 in solid):
            continue
        s, o = (g1, g2) if g1 in solid else (g2, g1)
        out.append((m.geom(s).name, m.geom(o).name or f"geom{o}", m.body(int(m.geom_bodyid[o])).name, float(-c.dist)))
    return out


def state_for(m, state, spec: int):
    """A MuJoCo state vector recorded WITHOUT the solid counter, for the scene with it (the check tools put old recordings
    into the solid scene): that scene has one more body -- the end panel, the last one -- so the block of per-body applied
    forces is 6 longer. Zeros go there; everything else is as recorded. A vector of the right size comes back as it is."""
    import mujoco
    import numpy as np
    want = mujoco.mj_stateSize(m, spec)
    if len(state) == want:
        return state
    last = m.body(m.nbody - 1).name
    if want - len(state) != 6 or last != PREFIX + "end_panel" or not spec & int(mujoco.mjtState.mjSTATE_XFRC_APPLIED):
        raise TypeError(f"a state of {len(state)} values for a scene that takes {want} (last body {last}): another recording setup")
    off = 0
    for bit in range(32):
        c = 1 << bit
        if c == int(mujoco.mjtState.mjSTATE_XFRC_APPLIED):
            break
        if spec & c:
            off += mujoco.mj_stateSize(m, c)
    cut = off + 6 * (m.nbody - 1)
    return np.concatenate([np.asarray(state)[:cut], np.zeros(6), np.asarray(state)[cut:]])
