#!/usr/bin/env python3
"""One unique, fixed name per plate type of a plate set (user 2026-11-15: "for each plate it needs to have a unique name").

The name is the plate's full description -- colour, shape, decoration: "cream oval plate with brown dots" (plate_cover.plate_words).
Where two or more types of the set share that description, one visible difference is added, the first of:
  1. size      the diameters >= 12 % apart                        -> "large ..." / "small ..."
  2. pattern   the number of decoration pieces (dots, speckles, flowers, stripes, rings) counted on the texture, >= 30 % apart
               -> "with dense / sparse brown dots", "with many / few brown radial stripes"
  3. depth     the heights >= 12 % apart                          -> "deep ..." / "shallow ..."
  4. otherwise the type number                                   -> "... (no. 51)"
Writes <plate dir>/names.json: {"names": [one per type, in type order], "how": [...], ...}. plate_cover reads it; the teleop's
subtask sentences, the headset and the dataset labels all use these names.

    .venv/bin/python scripts/kitchen_plates/plate_names.py data/kitchen_plates [data/kitchen_plates_lift data/kitchen_plates_v2]
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simple.teleop.hmv2 import plate_cover as PC                 # noqa: E402

SIZE_RATIO, COUNT_RATIO, DEPTH_RATIO = 1.12, 1.30, 1.12
COUNTED = {"dots": ("dense", "sparse"), "speckle": ("dense", "sparse"), "floral": ("dense", "sparse"),
           "radial": ("many", "few"), "rings": ("many", "few")}


def pieces(plate_dir: Path, p: dict) -> int:
    """Decoration pieces on the texture: connected areas of the accent colour (8 px or more)."""
    t = np.asarray(Image.open(plate_dir / p["id"] / "texture.png").convert("RGB")).astype(float) / 255.0
    da = np.linalg.norm(t - np.asarray(p["accent_rgb"]), axis=2); db = np.linalg.norm(t - np.asarray(p["base_rgb"]), axis=2)
    lab, n = ndimage.label((da < db) & (da < 0.25))
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)) if n else np.zeros(0)
    return int((np.asarray(sizes) >= 8).sum())


def split2(vals: list[float], ratio: float) -> bool:
    """Two values far enough apart (a group of two only: three or more look-alikes get the type number)."""
    return len(vals) == 2 and max(vals) / max(min(vals), 1e-9) >= ratio


def names_for(plate_dir: Path) -> dict:
    man = json.loads((plate_dir / "manifest.json").read_text()); P = man["plates"]
    full = [PC.plate_words(p)[2] for p in P]
    names, how = list(full), ["its description"] * len(P)
    groups = defaultdict(list)
    for i, f in enumerate(full):
        groups[f].append(i)
    for f, ids in groups.items():
        if len(ids) < 2:
            continue
        dia = [float(P[i]["diameter_mm"]) for i in ids]; hgt = [float(P[i]["height_mm"]) for i in ids]
        decor = P[ids[0]].get("decor")
        cnt = [pieces(plate_dir, P[i]) for i in ids] if decor in COUNTED else None
        if split2(dia, SIZE_RATIO):
            for i, d in zip(ids, dia):
                big = d == max(dia); names[i] = ("large " if big else "small ") + f
                how[i] = f"size: {d:.0f} mm across vs {min(dia) if big else max(dia):.0f} mm (plate {ids[1] if i == ids[0] else ids[0]})"
        elif cnt is not None and split2([float(c) for c in cnt], COUNT_RATIO):
            hi_w, lo_w = COUNTED[decor]
            for i, c in zip(ids, cnt):
                w = hi_w if c == max(cnt) else lo_w
                names[i] = f.replace(" with ", f" with {w} ", 1) if " with a " not in f else f.replace(" with a ", f" with a {w} ", 1)
                how[i] = f"pattern: {c} {decor} pieces vs {min(cnt) if c == max(cnt) else max(cnt)} (plate {ids[1] if i == ids[0] else ids[0]})"
        elif split2(hgt, DEPTH_RATIO):
            for i, h in zip(ids, hgt):
                deep = h == max(hgt); names[i] = ("deep " if deep else "shallow ") + f
                how[i] = f"depth: {h:.0f} mm high vs {min(hgt) if deep else max(hgt):.0f} mm (plate {ids[1] if i == ids[0] else ids[0]})"
        else:
            for i in ids:
                names[i] = f"{f} (no. {i})"; how[i] = f"no visible difference to plates {[j for j in ids if j != i]} that a word can carry: the type number"
    dup = {n for n in names if names.count(n) > 1}
    assert not dup, f"{plate_dir}: names still shared: {dup}"
    return dict(made=time.strftime("%Y-%m-%d %H:%M"), plate_dir=str(plate_dir), manifest_made=man.get("made"), n=len(P), ids=[p["id"] for p in P],
                rule="colour + shape + decoration; look-alikes told apart by size (>= 12 %), pattern density (>= 30 %), depth (>= 12 %), else the type number "
                     "(scripts/kitchen_plates/plate_names.py)", names=names, how=how)


if __name__ == "__main__":
    for d in sys.argv[1:] or ["data/kitchen_plates"]:
        D = Path(d); out = names_for(D)
        (D / "names.json").write_text(json.dumps(out, indent=1))
        changed = [(i, n, h) for i, (n, h) in enumerate(zip(out["names"], out["how"])) if h != "its description"]
        print(f"{D}: {out['n']} unique names -> {D / 'names.json'}; {len(changed)} needed a difference added:")
        for i, n, h in changed:
            print(f"   {i:2d}  {n:62s} {h}")
