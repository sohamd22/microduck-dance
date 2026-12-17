"""Turn the body points of a clip into a looping movement for the duck: the Griddy.

python -m training.examples.track clips/Get_Griddy*.webm training/points/griddy.npz --model pose_landmarker_heavy.task
python -m training.examples.griddy

Head, lean, crouch and sway follow the clip. The heel taps are drawn from the beat, because the dancer's feet hide
each other on camera.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from duck_dance.paths import ROOT
from training.skeleton import FPS, SIDES, Skeleton, save, stand_on_floor

LOOP = 24.258 / 4  # seconds
TAPS = 24.258 / 32  # seconds for one heel tap with each foot
RIGHT = 0.28  # share of that time after which the right foot is highest
TAP = 0.32  # seconds a foot is off the floor
LIFT, REACH, TOES_UP = 0.028, 0.018, 0.35  # metres up, metres forward, radians
SWAY = 0.012  # metres the body moves over the foot that stays down
ARMS = 0.45  # he has no arms, so the dancer's go into his neck: radians per leg length
NOSE, EARS, SHOULDERS, WRISTS, HIPS, KNEES, ANKLES = 0, (7, 8), (11, 12), (15, 16), (23, 24), (25, 26), (27, 28)
SOLES = (29, 30, 31, 32)  # heels and toes


def read_clip(path):
    """How the dancer holds body and head, in numbers that do not depend on size, averaged over every loop."""
    seen = np.load(path)["world"]
    points = np.stack([-seen[..., 2], seen[..., 0], -seen[..., 1]], -1)  # x forward, y to the dancer's left, z up
    points = savgol_filter(points, 7, 2, axis=0)

    def middle(pair):
        return (points[:, pair[0]] + points[:, pair[1]]) / 2

    hips, shoulders = middle(HIPS), middle(SHOULDERS)
    thigh, shin = (points[:, a[0]] - points[:, b[0]] for a, b in ((HIPS, KNEES), (KNEES, ANKLES)))
    leg = np.median(np.linalg.norm(thigh, axis=-1) + np.linalg.norm(shin, axis=-1))
    left = points[:, HIPS[0]] - points[:, HIPS[1]] + points[:, SHOULDERS[0]] - points[:, SHOULDERS[1]]
    yaw = np.unwrap(np.arctan2(-left[:, 0], left[:, 1]))
    spine, face = _turned(shoulders - hips, -yaw), _turned(points[:, NOSE] - middle(EARS), -yaw)
    signals = {
        "yaw": yaw,
        "height": (hips[:, 2] - points[:, SOLES, 2].min(1)) / leg,
        "roll": -np.arctan2(spine[:, 1], spine[:, 2]),
        "look_side": np.arctan2(face[:, 1], np.maximum(face[:, 0], 0.02)),
        "look_up": np.arctan2(face[:, 2], np.hypot(face[:, 0], face[:, 1])),
        "arms": (middle(WRISTS)[:, 2] - shoulders[:, 2]) / leg,
    }
    time, ticks = np.arange(len(points)) / FPS, round(LOOP * FPS)
    loops = int((time[-1] + 0.03) // LOOP) or 1
    once = np.arange(ticks) / ticks * LOOP
    return {k: np.median([np.interp(i * LOOP + once, time, x) for i in range(loops)], 0) for k, x in signals.items()}


def _turned(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)


def closed(x, smooth):
    """Smooth a signal and make its end meet its start."""
    ticks = len(x)
    gap, fade = 2 * x[-1] - x[-2] - x[0], min(ticks // 4, 20)
    x = x - gap * np.clip((np.arange(ticks) - (ticks - fade)) / fade, 0, 1)
    return gaussian_filter1d(x, smooth, mode="wrap")


def draw(skeleton, clip):
    time = np.arange(len(clip["yaw"])) / FPS
    size = -skeleton.home_feet["left"][0][2]  # the duck's leg length
    yaw = closed(clip["yaw"] - np.median(clip["yaw"]), 4)
    roll = np.clip(closed(clip["roll"], 2) - np.median(clip["roll"]), -0.2, 0.2)
    crouch = np.clip((np.percentile(clip["height"], 90) - closed(clip["height"], 1)) * size, 0, 0.03)
    sway = SWAY * np.cos(2 * np.pi * (time / TAPS - RIGHT))
    arms = closed(clip["arms"], 1.5)
    arms = (arms - np.median(arms)) * ARMS
    look_up = closed(clip["look_up"], 2) - np.median(clip["look_up"])

    poses = np.tile(skeleton.home, (len(time), 1))
    poses[:, 1] = sway
    (c, s), (cr, sr) = ((np.cos(angle / 2), np.sin(angle / 2)) for angle in (yaw, roll))
    poses[:, 3:7] = np.stack([c * cr, c * sr, s * sr, s * cr], 1)
    for joint, change in {
        "head_yaw": closed(clip["look_side"], 2) - np.median(clip["look_side"]),
        "head_roll": -roll,
        "head_pitch": -np.clip(look_up, -0.5, 0.5),
        "neck_pitch": -np.clip(arms, -0.5, 0.5),
    }.items():
        at, (low, high) = skeleton.index(joint), skeleton.model.joint(joint).range * 0.95
        poses[:, at] = np.clip(skeleton.home[at] + change, low, high)
    for side in SIDES:
        add_leg(skeleton, poses, side, roll, crouch, tap(skeleton, side, time, sway))
    poses[:, 7:] = gaussian_filter1d(poses[:, 7:], 1.0, axis=0, mode="wrap")
    stand_on_floor(skeleton, poses)
    return poses


def tap(skeleton, side, time, sway):
    """Where a foot is, seen from the body, and how far its toes are up."""
    home, highest = skeleton.home_feet[side][0], RIGHT + (0.5 if side == "left" else 0)
    into = ((time / TAPS - highest + 0.5) % 1 - 0.5) * TAPS
    up = np.cos(np.pi * np.clip(into / TAP, -0.5, 0.5)) ** 1.5
    out = np.cos(np.pi * np.clip((into - 0.06) / (TAP + 0.1), -0.5, 0.5)) ** 2  # later, so the heel lands first
    place = [home[0] + REACH * out, home[1] - sway - SIDES[side] * 0.006 * out, home[2] + LIFT * up]
    return np.stack(place, 1), TOES_UP * out


def add_leg(skeleton, poses, side, roll, crouch, foot):
    """Find the leg angles that put a foot where it should be under the leaning, crouching body."""
    leg, low, high = skeleton.leg(side)
    (places, toes), home = foot, skeleton.home[leg]

    def miss(angles, i):
        pose = skeleton.home.copy()
        pose[leg], pose[3:5] = angles, (np.cos(roll[i] / 2), np.sin(roll[i] / 2))
        skeleton.place(pose)
        place, turned = skeleton.foot(side)[0], skeleton.foot_turned(side)
        tilt = np.arcsin(np.clip(turned[2, 0], -1, 1)) - toes[i]
        turn = np.arctan2(turned[1, 0], turned[0, 0])
        off = (place - places[i] - [0, 0, crouch[i]]) * 100
        return np.r_[off, 0.6 * tilt, 0.3 * turn, 0.4 * turned[2, 1], 0.02 * (angles - home)]

    angles = home
    for _ in range(2):  # twice round, so the loop closes
        for i in range(len(poses)):
            start = np.clip(angles, low + 1e-3, high - 1e-3)
            angles = least_squares(miss, start, bounds=(low, high), args=(i,), max_nfev=12).x
            poses[i, leg] = angles


if __name__ == "__main__":
    duck = Skeleton()
    save("griddy", duck, draw(duck, read_clip(ROOT / "training" / "points" / "griddy.npz")))
