"""Draw Take the L: side kicks on the beat, left and right in turn.

python -m training.examples.take_the_l

The leg he stands on stays upright, because his ankles cannot tilt sideways.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from training.skeleton import FPS, LEG, SIDES, Skeleton, save, stand_on_floor

LOOP = 6.4  # seconds
PAIR = 0.8  # seconds for one kick on each side
LEFT = 0.23  # seconds into the loop when the left foot is highest
KICK = 0.38  # seconds a foot is off the floor
LEAN, SWAY = 0.25, 0.014  # radians and metres the body moves away from the kick
LOOK = 0.5  # share of the lean that the head takes back
KICKED = {"hip_yaw": -0.42, "hip_roll": -0.37, "hip_pitch": -1.52, "knee": 0.4, "ankle": 0.6}  # left leg, highest


def draw(skeleton):
    time = np.arange(round(LOOP * FPS)) / FPS
    swing = np.cos(2 * np.pi * (time - LEFT) / PAIR)
    roll, sway = LEAN * swing, -SWAY * swing
    poses = np.tile(skeleton.home, (len(time), 1))
    poses[:, 1], poses[:, 3], poses[:, 4] = sway, np.cos(roll / 2), np.sin(roll / 2)
    poses[:, skeleton.index("head_roll")] = -LOOK * roll
    for side, sign in SIDES.items():
        half_turn = 0 if side == "left" else 0.5
        into = ((time - LEFT) / PAIR - half_turn + 0.5) % 1 - 0.5
        share = np.cos(np.pi * np.clip(into * PAIR / KICK, -0.5, 0.5)) ** 1.5
        kicked = np.array([sign * KICKED[joint] for joint in LEG])
        add_leg(skeleton, poses, side, sway, share, kicked)
    poses[:, 7:] = gaussian_filter1d(poses[:, 7:], 1.0, axis=0, mode="wrap")
    stand_on_floor(skeleton, poses)
    return poses


def add_leg(skeleton, poses, side, sway, share, kicked):
    """Blend one leg between standing under the leaning body and kicking."""
    leg, low, high = skeleton.leg(side)
    home = skeleton.home_feet[side][0]
    standing = skeleton.home[leg]

    def miss(angles, i):
        pose = skeleton.home.copy()
        pose[3:7], pose[leg] = poses[i, 3:7], angles
        skeleton.place(pose)
        moved, turned = skeleton.foot(side)[0] - home, skeleton.foot_turned(side)
        return np.r_[moved[0] * 100, (moved[1] + sway[i]) * 30, moved[2] * 100, turned[2, :2], turned[1, 0]]

    for i, kick in enumerate(share):
        if kick < 1:
            start = np.clip(standing, low + 1e-3, high - 1e-3)
            standing = least_squares(miss, start, bounds=(low, high), args=(i,)).x
        poses[i, leg] = np.clip(standing * (1 - kick) + kicked * kick, low, high)


if __name__ == "__main__":
    duck = Skeleton()
    save("take_the_l", duck, draw(duck))
