"""Draw a movement from a few poses on the beat, for the ducks to learn.

python -m training.draw my_dance

Reads "poses" from dances/my_dance.json. Writes the movement to training/targets/ and a film of it to out/. This is
only a drawing: nothing balances until train.py has found a way to do it.

    {"title": "My Dance", "bpm": 75, "beats": 16, "loop": 1, "poses": [
      {"beat": 0, "left_foot": {"up": 5, "out": 3}, "lean": -14},
      {"beat": 0.25},
      {"beat": 0.5, "right_foot": {"up": 5, "out": 3}, "lean": 14},
      {"beat": 0.75}
    ]}

"loop" is how many beats pass before it repeats. A pose says what differs from standing still, in centimetres and
degrees. He moves smoothly from each pose to the next.

    left_foot, right_foot    "up", "forward", "out" (away from the other foot), "toes_up"
    lean, sway               tip or shift the body to his left; negative is right
    crouch                   how far the body sinks
    look_side, look_up       turn the head to his left, or up
    tilt                     tip the head to his left; it already takes back half of every lean
    jump                     {"up": 1.5, "to": 2}: both feet 1.5 up on this beat, landing 2 to the left of the middle.
                             Crouching, pushing off and landing are added for you

He is 25 cm tall, has no arms, cannot cross his feet, and tilts them only up and down. His legs turn and spread about
20 degrees. Lean away from a foot to lift it. 6 is high for a foot, 1.5 for a jump.
"""

import argparse
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from duck_dance.paths import OUT, load_dance
from duck_dance.performers import loop_ticks
from duck_dance.simulator import Duck
from duck_dance.video import film
from training.skeleton import FPS, SIDES, SINK, Skeleton, save

FOOT = {"up": 0.01, "forward": 0.01, "out": 0.01, "toes_up": np.pi / 180}  # to metres and radians
BODY = {"sway": 0.01, "crouch": 0.01} | dict.fromkeys(("lean", "look_side", "look_up", "tilt"), np.pi / 180)
GRAVITY = 9.81
RISE = 2 / 3  # share of a jump that comes from the body going up; he pulls his feet up for the rest
PUSH, BRAKE, EASE = 0.13, 0.08, 0.1  # seconds to push off, to stop the fall, and to get into or out of either
BENT = 0.005  # metres below standing at take-off, so his knees never snap straight
PLANTED = 0.003  # metres: a foot lower than this is on the floor
SLIDE, REACH, FAST = 0.01, 0.005, 18  # when to warn: metres per loop, metres, radians per second


def check(dance):
    for pose in dance["poses"]:
        feet = [pose.get(f"{side}_foot", {}) for side in SIDES]
        unknown = {*pose} - {"beat", "jump", "left_foot", "right_foot", *BODY}
        unknown |= {key for foot in feet for key in foot} - {*FOOT}
        where = f"The pose at beat {pose['beat']}"
        if unknown:
            raise SystemExit(f"{where} has unknown parts: {', '.join(sorted(unknown))}")
        if not 0 <= pose["beat"] < dance["loop"]:
            raise SystemExit(f"{where} is outside the loop of {dance['loop']} beats")
        if all(foot.get("up", 0) > 0 for foot in feet):
            raise SystemExit(f'{where} has both feet up. Use "jump" for that')


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def curve(dance, beats, value):
    """Ease from each pose to the next, and from the last back to the first."""
    poses = sorted(dance["poses"], key=lambda pose: pose["beat"])
    at, values = np.array([pose["beat"] for pose in poses]), np.array([value(pose) for pose in poses], dtype=float)
    before = np.searchsorted(at, beats, side="right") - 1  # -1 is the last pose, from the loop before
    after = (before + 1) % len(poses)
    gap = (at[after] - at[before]) % dance["loop"]
    share = (beats - at[before]) % dance["loop"] / np.where(gap == 0, dance["loop"], gap)
    return values[before] + (values[after] - values[before]) * ease(share)


def add_jumps(dance, beats, height):
    """Add the jumps to the height of the body. Returns that, the height of both feet, and where he stands."""
    poses = sorted((pose for pose in dance["poses"] if "jump" in pose), key=lambda pose: pose["beat"])
    if not poses:
        return height, np.zeros(len(beats)), np.zeros(len(beats))
    seconds = 60 / dance["bpm"]
    up, to = (np.array([pose["jump"].get(key, 0) for pose in poses]) / 100 for key in ("up", "to"))
    air = np.sqrt(8 * RISE * up / GRAVITY)  # seconds he can stay up, going that high
    speed = GRAVITY * air / 2  # at take-off, and again at landing
    starts = np.array([pose["beat"] for pose in poses]) * seconds - air / 2
    since = (beats[:, None] * seconds - starts) % (dance["loop"] * seconds)
    now = since.argmin(1)  # the latest jump
    soon = (now + 1) % len(poses)
    t, left = since.min(1), dance["loop"] * seconds - since[np.arange(len(beats)), soon]

    share = np.clip(t / air[now], 0, 1)
    feet = 4 * up[now] * share * (1 - share)
    place = to[now - 1] + (to[now] - to[now - 1]) * ease(share)

    flying = speed[now] * t - GRAVITY * t**2 / 2
    braking = np.clip(t - air[now], 0, BRAKE)
    landing = -speed[now] * (braking - braking**2 / 2 / BRAKE)
    pushing = -speed[soon] * PUSH / 2 * (1 - np.clip(1 - left / PUSH, 0, 1) ** 2)
    height = height + (landing - BENT - height) * ease(1 - (t - air[now] - BRAKE) / EASE)
    height = height + (pushing - BENT - height) * ease(1 - (left - PUSH) / EASE)
    return np.where(t < air[now], flying - BENT, height), feet, place


def draw(dance, skeleton):
    """Find joint angles for every moment of the loop."""
    beats = np.arange(loop_ticks(dance)) / FPS * dance["bpm"] / 60
    body = {key: unit * curve(dance, beats, lambda pose, key=key: pose.get(key, 0)) for key, unit in BODY.items()}
    height, hop, place = add_jumps(dance, beats, -body["crouch"])
    skeleton.place(skeleton.home)
    floor = -min(skeleton.sole(side) for side in SIDES) - SINK
    poses = np.tile(skeleton.home, (len(beats), 1))
    poses[:, 1] = place + body["sway"]
    poses[:, 3], poses[:, 4] = np.cos(body["lean"] / 2), -np.sin(body["lean"] / 2)
    for joint, change in {
        "head_yaw": body["look_side"],
        "head_pitch": -body["look_up"],
        "head_roll": body["lean"] / 2 - body["tilt"],
    }.items():
        poses[:, skeleton.index(joint)] += change

    legs = {side: skeleton.leg(side) for side in SIDES}
    goals = {}
    for side, sign in SIDES.items():
        foot = {
            key: unit * curve(dance, beats, lambda pose, key=key: pose.get(f"{side}_foot", {}).get(key, 0))  # noqa: B023
            for key, unit in FOOT.items()
        }
        offset = np.stack([foot["forward"], place + sign * foot["out"], floor + hop + foot["up"]], 1)
        goals[side] = skeleton.home_feet[side][0] + offset, foot["toes_up"], foot["up"] < PLANTED

    free = [2, *legs["left"][0], *legs["right"][0]]
    low, high = (np.r_[end, legs["left"][i], legs["right"][i]] for i, end in ((1, 0.0), (2, 0.2)))

    def miss(x, i):
        poses[i, free] = x
        skeleton.place(poses[i])
        errors = [(30 if hop[i] == 0 else 100) * (x[:1] - floor - height[i])]  # a planted foot matters more than height
        for side, (at, toes, planted) in goals.items():
            turned = skeleton.foot_turned(side)
            errors.append(100 * (skeleton.foot(side)[0] - at[i]))
            flat = [turned[2, 0] - np.sin(toes[i]), turned[2, 1], turned[1, 0]]
            errors.append((2 if planted[i] else 0.2) * np.array(flat))
        return np.concatenate([*errors, 0.02 * (x[1:] - skeleton.home[free[1:]])])

    x = poses[0, free] + [floor, *[0] * 10]
    for i in range(len(poses)):
        x = least_squares(miss, np.clip(x, low + 1e-3, high - 1e-3), bounds=(low, high), args=(i,)).x
        poses[i, free] = x
    poses[:, 7:] = gaussian_filter1d(poses[:, 7:], 0.6, axis=0, mode="wrap")
    warn(skeleton, poses, beats, goals)
    return poses


def warn(skeleton, poses, beats, goals):
    """Say where the drawing asks for something he cannot do."""
    problems = {}
    for side, (at, _, _) in goals.items():
        feet = []
        for pose in poses:
            skeleton.place(pose)
            feet.append(skeleton.foot(side)[0])
        feet = np.array(feet)
        on_floor = at[:, 2] - at[:, 2].min() < PLANTED
        slid = np.linalg.norm(np.roll(at, -1, 0) - at, axis=1) * (on_floor & np.roll(on_floor, -1))
        problems[f"the {side} foot slides along the floor"] = (slid == slid.max()) & (slid.sum() > SLIDE)
        problems[f"the {side} foot cannot get where it should be"] = np.linalg.norm(feet - at, axis=1) > REACH
    speed = np.abs(np.roll(poses[:, 7:], -1, 0) - poses[:, 7:]).max(1) * FPS
    problems["a joint has to move faster than his motors can"] = speed > FAST
    for problem, when in problems.items():
        if when.any():
            print(f"careful: {problem} around beat {beats[when.argmax()]:.2f}")


def show(poses, loops=3):
    """Play the drawing, for film()."""
    duck = Duck()
    for pose in np.tile(poses, (loops, 1)):
        duck.data.qpos[:] = pose
        mujoco.mj_forward(duck.model, duck.data)
        yield SimpleNamespace(duck=duck, camera_follow=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dance", help='a file in dances/ that has "poses"')
    name = parser.parse_args().dance
    dance = load_dance(name)
    check(dance)
    skeleton = Skeleton()
    poses = draw(dance, skeleton)
    save(name, skeleton, poses)
    OUT.mkdir(exist_ok=True)
    film(show(poses), OUT / f"{name}_drawing.mp4")
    print(OUT / f"{name}_drawing.mp4")


if __name__ == "__main__":
    main()
