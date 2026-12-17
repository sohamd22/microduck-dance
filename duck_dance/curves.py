"""A learned dance as smooth curves: what to add to the balance network at every beat.

The second half of the dance mirrors the first, so each curve covers one cycle and the right leg plays the left leg's
curve half a cycle later. The numbers are in learned/<name>.json.
"""

import json

import numpy as np

from duck_dance.paths import LEARNED

LEG_JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
LEG_LIMIT = 1.3
# Largest value each body curve may reach. Curves in FLIPS change sign in the mirrored half, the others repeat.
LIMITS = {"roll": 0.6, "head_roll": 0.45, "head_yaw": 0.9, "neck": 0.7, "head_pitch": 0.7, "drop": 0.032}
FLIPS = {"roll", "head_roll", "head_yaw"}


def load_curves(name):
    """{curve: knots}, the knots evenly spaced over one cycle."""
    return {curve: np.array(knots) for curve, knots in json.loads((LEARNED / f"{name}.json").read_text()).items()}


def loop_spline(knots, u):
    """Smooth closed curve through evenly spaced knots; u counts knots. It overshoots them, by design."""
    n, i, f = len(knots), int(u) % len(knots), u % 1
    before, here, after, later = (1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3
    total = before * knots[(i - 1) % n] + here * knots[i] + after * knots[(i + 1) % n] + later * knots[(i + 2) % n]
    return total / 4


class CurvePlayer:
    """Turns curves into the arguments Duck.step needs at any beat."""

    def __init__(self, spec, curves):
        self.cycle, self.network, self.curves = spec["cycle"], spec["network"], curves

    def command(self, beat, ease=1.0):
        """What to do at this beat. ease fades the dance in and out, from 0 to 1."""
        legs, body = {}, {}
        for name, knots in self.curves.items():
            now, mirrored = self._at(knots, beat), self._at(knots, beat + self.cycle / 2)
            if name in LEG_JOINTS:
                legs["left_" + name] = float(np.clip(now, -LEG_LIMIT, LEG_LIMIT)) * ease
                legs["right_" + name] = -float(np.clip(mirrored, -LEG_LIMIT, LEG_LIMIT)) * ease
            else:
                value = (now + (-1 if name in FLIPS else 1) * mirrored) / 2
                lowest = 0 if name == "drop" else -LIMITS[name]
                body[name] = float(np.clip(value, lowest, LIMITS[name])) * ease
        return {
            "network": self.network,
            "head": (body["neck"], body["head_pitch"], body["head_yaw"], body["head_roll"]),
            "roll": body["roll"],
            "drop": body["drop"],
            "legs": legs,
        }

    def _at(self, knots, beat):
        return loop_spline(knots, (beat % self.cycle) / self.cycle * len(knots))
