"""Where everything lives, and how to load a dance."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIMULATOR = ROOT / "microduck_rl"  # Pollen's simulator, fetched by setup.sh
BALANCE = ROOT / "balance"  # Pollen's balance networks, fetched by setup.sh
DANCES = ROOT / "dances"
LEARNED = ROOT / "learned"
CLIPS = ROOT / "clips"  # your own emote clips
OUT = ROOT / "out"
TARGETS = ROOT / "training" / "targets"  # movements to learn, made by training/draw.py
FONT = ROOT / "fonts" / "Anton-Regular.ttf"


def load_dance(name):
    """Read dances/<name>.json. The README explains what each entry means."""
    path = DANCES / f"{name}.json"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in DANCES.glob("*.json")))
        raise SystemExit(f"No dance called {name!r}. Known dances: {known}")
    return {"name": name, **json.loads(path.read_text())}


def find_clip(dance):
    """The emote clip a dance was copied from, or None if there is none in clips/."""
    return next(iter(sorted(CLIPS.glob(dance["clip"]))), None) if "clip" in dance else None
