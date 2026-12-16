#!/usr/bin/env python3
"""Mark saved episodes of a teleop dataset as excluded (2026-12-05, user: "exlcude this data").  Nothing is deleted.

    .venv/bin/python scripts/hmv2_checks/exclude_episodes.py <level dir>                                  # list
    .venv/bin/python scripts/hmv2_checks/exclude_episodes.py <level dir> --episodes 1 --reason "..."      # mark
    .venv/bin/python scripts/hmv2_checks/exclude_episodes.py <level dir> --episodes 1 --undo              # unmark
    .venv/bin/python scripts/hmv2_checks/exclude_episodes.py <level dir> --selection out.json             # the kept ones

The mark is `excluded` in the episode's line of meta/episodes.jsonl (a JSON string, as the teleop writes its own fields:
{reason, time}) and the list meta/excluded_episodes.json.  The parquet, the exact log and every other field stay.
The episodes.jsonl as it was is kept in <save dir>/meta_backups/ (outside the dataset folder).

Who reads the mark: the teleop's plate coverage and colour balance (plate_cover.coverage, plate_colors.counts) no longer
count such an episode, so its plate / colour is drawn again.  Anything else (training loaders, converters) reads the
dataset as LeRobot does and still sees the episode: for those, build a copy without it --

    exclude_episodes.py <level dir> --selection /tmp/keep.json
    select_episodes.py --selection /tmp/keep.json --out data/<new save dir>
"""
import argparse
import json
import shutil
import time
from pathlib import Path

J = lambda v: json.loads(v) if isinstance(v, str) else v


def backup_dir(level: Path, what: str) -> Path:
    """Where the episodes.jsonl as it was goes: next to the LeRobot root, never inside the dataset folder (the recorder
    counts the files in there): <save dir>/meta_backups/<time>_<what>/."""
    level = level.resolve()
    base = level.parents[2] if level.parents[1].name == "simple" else level.parent
    d = base / "meta_backups" / f"{time.strftime('%Y%m%d_%H%M%S')}_{what}"
    d.mkdir(parents=True)
    return d


def _eps(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if part.strip():
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir"); ap.add_argument("--episodes", default=""); ap.add_argument("--reason", default="")
    ap.add_argument("--undo", action="store_true"); ap.add_argument("--selection", default="")
    a = ap.parse_args()
    level = Path(a.level_dir).resolve(); f = level / "meta" / "episodes.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    eps = _eps(a.episodes)
    have = {int(r["episode_index"]) for r in rows}
    if [e for e in eps if e not in have]:
        raise SystemExit(f"not in {f}: {[e for e in eps if e not in have]}")
    if eps:
        if not a.undo and not a.reason:
            raise SystemExit("--reason is needed to exclude an episode")
        bak = backup_dir(level, "before_exclude")
        shutil.copy2(f, bak / "episodes.jsonl")
        for r in rows:
            if int(r["episode_index"]) in eps:
                if a.undo:
                    r.pop("excluded", None)
                else:
                    r["excluded"] = json.dumps(dict(reason=a.reason, time=time.strftime("%Y-%m-%d %H:%M:%S")))
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"[exclude] {'unmarked' if a.undo else 'marked'} {eps} in {f}; the file as it was: {bak}/episodes.jsonl")
    ex = {int(r["episode_index"]): J(r["excluded"]) for r in rows if r.get("excluded")}
    lst = level / "meta" / "excluded_episodes.json"
    if ex or lst.exists():
        lst.write_text(json.dumps(dict(about="episodes marked as not to be used (exclude_episodes.py); nothing was deleted",
                                       episodes=[dict(episode=e, **v) for e, v in sorted(ex.items())]), indent=1) + "\n")
    print(f"[exclude] {len(rows)} saved, {len(ex)} excluded, {len(rows) - len(ex)} kept")
    for e, v in sorted(ex.items()):
        print(f"[exclude]   episode {e}: {v.get('reason')} ({v.get('time')})")
    if a.selection:
        parts = level.parts; ds = parts[parts.index("simple") - 1] if "simple" in parts else level.name
        sel = dict(rule=f"every episode of {ds} that is not marked excluded",
                   episodes=[dict(dataset=ds, episode=int(r["episode_index"])) for r in rows if not r.get("excluded")])
        Path(a.selection).write_text(json.dumps(sel, indent=1) + "\n")
        print(f"[exclude] selection of the {len(sel['episodes'])} kept episodes -> {a.selection}  (select_episodes.py --selection ... --out data/<new>)")


if __name__ == "__main__":
    main()
