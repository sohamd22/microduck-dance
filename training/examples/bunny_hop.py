"""Draw the Bunny Hop: side to side with both feet together, one hop per beat.

python -m training.examples.bunny_hop

In the air the body follows gravity, so this is a hop his motors could really do.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from training.skeleton import FPS, SIDES, SINK, Skeleton, save

HOPS = 8  # per loop
HOP = 64 / 15 / HOPS  # seconds
FIRST = 0.36  # seconds into the loop when he first takes off, from his right to his left
AIR, BRAKE, PUSH = 0.09, 0.08, 0.13  # seconds in the air, stopping the fall, pushing off again
JUMP = 0.35  # metres per second upwards at take-off
TALL = -0.005  # height of his body at take-off, compared with standing: his knees are still a little bent
SIT = -0.026  # how low he waits, measured from take-off
LIFT = 0.015  # how far his feet come up
ACROSS = 0.040  # how far his feet move sideways
TRAIL = 0.011  # how far the body is behind the feet when they land
GRAVITY = 9.81


def height(u):
    """Height of the body u seconds after take-off, measured from take-off."""
    landing = JUMP * AIR - GRAVITY * AIR**2 / 2
    fall = JUMP - GRAVITY * AIR
    bottom = landing + fall * BRAKE / 2
    if u < AIR:
        return JUMP * u - GRAVITY * u**2 / 2
    if u < AIR + BRAKE:
        t = u - AIR
        return landing + fall * (t - t**2 / 2 / BRAKE)
    if u < HOP - PUSH:
        t = (u - AIR - BRAKE) / (HOP - PUSH - AIR - BRAKE)
        return bottom + (SIT - bottom) * t * t * (3 - 2 * t)
    return SIT * (1 - ((u - HOP + PUSH) / PUSH) ** 2)


def moment(time):
    """Sideways place and lift of the feet, then sideways place and height of the body."""
    hop, u = divmod(time - FIRST, HOP)
    way = 1 if hop % 2 == 0 else -1
    edge = ACROSS / 2 - TRAIL
    if u < AIR:
        t = u / AIR
        feet = ACROSS * (t * t * (3 - 2 * t) - 0.5)
        return way * feet, LIFT * 4 * t * (1 - t), way * edge * (2 * t - 1), height(u)
    speed, floor, t = 2 * edge / AIR, HOP - AIR, u - AIR
    return way * ACROSS / 2, 0, way * (edge + speed * t * (1 - t / floor)), height(u)


def draw(skeleton):
    """A pose for every tick: feet and centre of mass where moment() wants them."""
    legs = {side: skeleton.leg(side) for side in SIDES}
    skeleton.place(skeleton.home)
    middle = skeleton.data.subtree_com[1].copy()
    floor = -skeleton.sole("left") - SINK
    free = [0, 1, 2, *legs["left"][0], *legs["right"][0]]
    low = np.r_[-0.1, -0.1, 0, legs["left"][1], legs["right"][1]]
    high = np.r_[0.1, 0.1, 0.2, legs["left"][2], legs["right"][2]]

    def pose_for(x):
        pose = skeleton.home.copy()
        pose[free] = x[:-1]
        pose[3:5] = np.cos(x[-1] / 2), np.sin(x[-1] / 2)
        pose[skeleton.index("head_roll")] = -0.5 * x[-1]
        return pose

    def miss(x, feet, lift, body, up):
        skeleton.place(pose_for(x))
        com = skeleton.data.subtree_com[1] - middle - [0, body, floor + TALL + up]
        errors = [com * 100, 0.3 * x[-1:]]
        for side in SIDES:
            place, turned = skeleton.foot(side)[0], skeleton.foot_turned(side)
            errors.append((place - skeleton.home_feet[side][0] - [0, feet, floor + lift]) * 100)
            errors.append([2 * turned[2, 0], 2 * turned[2, 1], turned[1, 0]])
        return np.concatenate(errors)

    x = np.r_[0, 0, floor, skeleton.home[free[3:]], 0]
    low, high, poses, errors = np.r_[low, -0.5], np.r_[high, 0.5], [], []
    for tick in range(round(HOPS * HOP * FPS)):
        found = least_squares(miss, np.clip(x, low + 1e-3, high - 1e-3), bounds=(low, high), args=moment(tick / FPS))
        x = found.x
        poses.append(pose_for(x))
        errors.append(np.abs(found.fun[[0, 1, 2, 4, 5, 6, 10, 11, 12]]).max() * 10)
    print(f"target missed by {np.median(errors):.1f} mm typically, {max(errors):.1f} mm at worst")
    return np.array(poses)


if __name__ == "__main__":
    duck = Skeleton()
    drawn = draw(duck)
    drawn[:, 7:] = gaussian_filter1d(drawn[:, 7:], 0.6, axis=0, mode="wrap")
    save("bunny_hop", duck, drawn)
