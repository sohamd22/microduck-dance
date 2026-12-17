"""Make the duck perform a dance. There are three kinds, told apart by what the dance file holds:

"curves": learned curves on top of a balance network (learning.py)
"moves": moves written by hand
"network": one network trained on a GPU does everything (gpu/)
"""

import numpy as np
import onnxruntime as ort

from duck_dance.curves import CurvePlayer, load_curves
from duck_dance.paths import LEARNED
from duck_dance.simulator import DT, Duck, pollen

RUN_IN = 4  # beats to get going before beat 0
CLOCKS = (1, 2, 4, 8, 16, 32)  # a GPU network hears the beat as clocks this many times faster than the loop


class CurveDancer:
    """Plays learned curves."""

    camera_follow = 0.008

    def __init__(self, dance, seed=0):
        self.duck, self.seconds = Duck(seed), 60 / dance["bpm"]
        self.player = CurvePlayer(dance["curves"], load_curves(dance["name"]))
        self.begins = -RUN_IN * self.seconds
        self.ends = self.begins + (dance["beats"] + RUN_IN) * self.seconds

    def tick(self, time):
        if not self.begins <= time < self.ends:
            return self.duck.step()
        beat = (time - self.begins) / self.seconds
        ease = min(1, beat / 2, (self.ends - time) / self.seconds)
        return self.duck.step(**self.player.command(-RUN_IN + beat, ease))


class HandDancer:
    """Plays moves written by hand: "nod" the head every beat, and go "low"."""

    camera_follow = 0.008

    def __init__(self, dance, seed=0):
        self.duck, self.seconds = Duck(seed), 60 / dance["bpm"]
        self.moves = [
            (m["beat"] * self.seconds, m["beat"] * self.seconds + m["beats"] * self.seconds, m) for m in dance["moves"]
        ]
        self.yaw, self.head, self.drop = 0.0, np.zeros(4), 0.0

    def tick(self, time):
        self.yaw += (self.duck.yaw - self.yaw + 180) % 360 - 180
        head, drop, low = np.zeros(4), 0.0, False
        for begins, ends, move in self.moves:
            if not begins <= time < ends:
                continue
            if move["move"] == "nod":
                beat = (time - begins) / self.seconds
                head[1] += 0.45 * move["amount"] * np.cos(2 * np.pi * (beat + move["early"] / self.seconds))
            elif move["move"] == "low":
                low, half = True, self.seconds / 2
                drop = max(drop, move["amount"] * 0.026 * min(1, (time - begins) / half, (ends - time) / half))
            else:
                raise ValueError(f"unknown move {move['move']!r}")
        self.head += (head - self.head) * 0.25  # ease, so nothing jumps in one tick
        self.drop += (drop - self.drop) * 0.5
        if not low and abs(self.yaw) > 12:  # turned away: face the front again
            turn = float(np.clip(np.radians(-self.yaw) * 4, -2, 2))
            return self.duck.step("velstand", twist=(0, 0, turn), head=self.head)
        return self.duck.step("stand", head=self.head, drop=self.drop)


class NetworkDancer:
    """Plays a network trained by gpu/train.py. It balances and dances by itself, and only hears the beat."""

    camera_follow = 0.02
    joints = (
        *("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle"),
        *("neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth"),
        *("right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"),
    )

    def __init__(self, dance, seed=0):
        self.duck, self.loop = Duck(seed), loop_ticks(dance)
        self.network = ort.InferenceSession(str(LEARNED / dance["network"]))
        self.input = self.network.get_inputs()[0].name
        model = self.duck.model
        self.servos = [model.actuator(j).id for j in self.joints]
        self.angles = [model.joint(j).qposadr[0] for j in self.joints]
        self.speeds = [model.joint(j).dofadr[0] for j in self.joints]
        self.home = np.array([pollen.DEFAULT_POSE_BY_NAME[j] for j in self.joints], dtype=np.float32)
        self.last, self.ticks = np.zeros(len(self.joints), dtype=np.float32), 0

    def tick(self, _time=None):
        duck, data = self.duck, self.duck.data
        angle = 2 * np.pi * ((self.ticks + 1) % self.loop) / self.loop  # the tick he is about to make
        clocks = [(np.cos(angle * speed), np.sin(angle * speed)) for speed in CLOCKS]
        senses = np.concatenate(
            [
                duck.runner.get_base_ang_vel(),
                duck.runner.get_projected_gravity(),
                data.qpos[self.angles] - self.home,
                data.qvel[self.speeds],
                self.last,
                [*clocks[0], 0],
                np.ravel(clocks[1:]),
                [pollen.MOUTH_CLOSED],
            ]
        ).astype(np.float32)
        self.last = self.network.run(None, {self.input: senses[None]})[0][0].astype(np.float32)
        self.last[self.joints.index("mouth")] = pollen.MOUTH_CLOSED
        duck.runner.bam_delay.command = self._all_servos(self.home + self.last)
        duck.advance()
        self.ticks += 1

    def _all_servos(self, angles):
        targets = np.zeros(self.duck.model.nu)
        targets[self.servos] = angles
        return targets


def loop_ticks(dance):
    """How many ticks a dance takes before it repeats. Its file says how many beats."""
    return round(dance["loop"] * 60 / dance["bpm"] / DT)


def make_dancer(dance, seed=0):
    """The right kind of performer for this dance."""
    for key, kind in (("curves", CurveDancer), ("moves", HandDancer), ("network", NetworkDancer)):
        if key in dance:
            return kind(dance, seed)
    raise SystemExit(f"{dance['name']} has no network yet. Draw and train it first, as the README says.")


def perform(dance, seed=0):
    """Dance from beat 0 to the end, giving back the performer 50 times a second."""
    dancer, seconds = make_dancer(dance, seed), 60 / dance["bpm"]
    if isinstance(dancer, NetworkDancer):
        for _ in range(int(dance["beats"] * seconds / DT)):
            yield dancer
            dancer.tick()
        return
    for k in range(round((RUN_IN + dance["beats"]) * seconds / DT)):
        time = k * DT - RUN_IN * seconds
        dancer.tick(time)
        if time > -1e-9:
            yield dancer
