"""The duck's body, for drawing a target movement by hand or from a clip."""

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from duck_dance.paths import TARGETS
from duck_dance.simulator import SCENE, pollen

FPS = 50
SIDES = {"left": 1, "right": -1}
LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
SINK = 0.0023  # metres his soles press into the floor when he stands


class Skeleton:
    """Where every body part is for a given pose. Nothing here balances or falls."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.joints = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        self.home = np.zeros(self.model.nq)
        self.home[3] = 1
        for joint in self.joints:
            rest = pollen.MOUTH_CLOSED if joint == "mouth" else 0
            self.home[self.index(joint)] = pollen.DEFAULT_POSE_BY_NAME.get(joint, rest)
        self._soles = {side: self.model.geom(f"{side}_foot_collision").id for side in SIDES}
        self.feet = {side: self.model.geom_bodyid[geom] for side, geom in self._soles.items()}
        self.place(self.home)
        self.home_feet = {side: self.foot(side) for side in SIDES}

    def index(self, joint):
        """Where a joint's angle sits in a pose."""
        return self.model.joint(joint).qposadr[0]

    def leg(self, side):
        """Where a leg's five angles sit in a pose, and their lowest and highest values."""
        names = [f"{side}_{joint}" for joint in LEG]
        limits = np.array([self.model.joint(name).range for name in names]) * 0.97
        return [self.index(name) for name in names], limits[:, 0], limits[:, 1]

    def place(self, pose):
        self.data.qpos[:] = pose
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def foot(self, side):
        """Position and rotation of a foot."""
        body = self.feet[side]
        return self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy()

    def foot_turned(self, side):
        """Rotation of a foot compared with standing."""
        return self.foot(side)[1] @ self.home_feet[side][1].T

    def sole(self, side):
        """Height of the lowest point of a foot."""
        geom = self._soles[side]
        up, box = self.data.geom_xmat[geom].reshape(3, 3)[2], self.model.geom_aabb[geom]
        return self.data.geom_xpos[geom][2] + up @ box[:3] - np.abs(up) @ box[3:]


def stand_on_floor(skeleton, poses):
    """Raise or lower the body so that the lower foot always touches the floor."""
    for pose in poses:
        pose[2] = 0
        skeleton.place(pose)
        pose[2] = -min(skeleton.sole(side) for side in SIDES) - SINK
    poses[:, 2] = gaussian_filter1d(poses[:, 2], 1.0, mode="wrap")


def save(name, skeleton, poses):
    """Write a looping movement to training/targets/<name>.npz, in the form mjlab's motion tracking reads."""
    places, turns, soles = [], [], []
    for pose in poses:
        skeleton.place(pose)
        places.append(skeleton.data.xpos[1:].copy())
        turns.append(skeleton.data.xquat[1:].copy())
        soles.append([skeleton.sole(side) + SINK for side in SIDES])
    places, turns, soles = np.array(places), np.array(turns), np.array(soles)
    TARGETS.mkdir(exist_ok=True)
    np.savez_compressed(
        TARGETS / f"{name}.npz",
        fps=FPS,
        qpos=poses,
        joint_pos=poses[:, 7:],
        joint_vel=_speed(poses[:, 7:]),
        body_pos_w=places,
        body_quat_w=turns,
        body_lin_vel_w=_speed(places),
        body_ang_vel_w=_turning_speed(turns),
        sole=soles,
        joint_names=skeleton.joints,
        body_names=[skeleton.model.body(i).name for i in range(1, skeleton.model.nbody)],
    )
    left, right = soles.max(0) * 1000
    fastest = np.abs(np.diff(poses[:, 7:], axis=0)).max() * FPS
    print(f"{name}: {len(poses) / FPS:.2f} s loop, feet up to {left:.0f} and {right:.0f} mm,", end=" ")
    print(f"fastest joint {fastest:.1f} rad/s")


def _speed(x):
    return (np.roll(x, -1, 0) - x) * FPS


def _turning_speed(q):
    """Angular velocity in the world frame, from each quaternion to the next."""
    after, undo = np.roll(q, -1, 0), q * [1, -1, -1, -1]
    real = after[..., :1] * undo[..., :1] - (after[..., 1:] * undo[..., 1:]).sum(-1, keepdims=True)
    turn = after[..., :1] * undo[..., 1:] + undo[..., :1] * after[..., 1:] + np.cross(after[..., 1:], undo[..., 1:])
    return 2 * np.where(real < 0, -turn, turn) * FPS
