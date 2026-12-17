"""Drive the simulated Microduck from a script.

Reuses Pollen's own runner (microduck_rl/scripts/infer_policy.py) for the servo model, the observations and
the action handling, so the balance networks see exactly what they see there.
"""

import contextlib
import io
import sys

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.optimize import least_squares

from duck_dance.paths import BALANCE, SIMULATOR

if not SIMULATOR.exists():
    raise SystemExit("The Microduck simulator is missing. Run: bash setup.sh")
sys.path.insert(0, str(SIMULATOR / "scripts"))
import infer_policy as pollen  # noqa: E402

DT = 0.02  # seconds per control tick
PHYSICS_STEPS = 4  # physics steps per control tick
BEND_LAG = 3  # ticks between commanding a hidden joint offset and the joints showing it
NETWORKS = {"stand": "alpha_stand.onnx", "velstand": "velstand.onnx"}
BENDING = ("hip_pitch", "knee", "ankle")  # the joints that raise and lower a foot
SCENE = SIMULATOR / "src/mjlab_microduck/robot/microduck/scene.xml"


class Duck:
    """One simulated duck, moved along in ticks of 20 ms."""

    def __init__(self, seed=0):
        np.random.seed(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            servos = pollen.load_bam_model(pollen.BAM_KP_FW, 7.4, 0.0)
            self.model, self.data, self.servos, _ = pollen.load_mujoco_with_bam(
                str(SCENE), servos, 0.005, 0.1, pollen.BAM_VIN_MIN
            )
            self.runner = pollen.PolicyInference(
                self.model,
                self.data,
                bam_ctrl=self.servos,
                walking_onnx_path=str(BALANCE / NETWORKS["velstand"]),
                use_projected_gravity=True,
                new_cmd_obs=True,
            )
        self.networks = {name: ort.InferenceSession(str(BALANCE / file)) for name, file in NETWORKS.items()}
        self._crouch_angles = self.lift_table(np.linspace(0, 0.035, 15))
        self.reset(seed)

    def reset(self, seed):
        """Back to standing still. The seed picks how late the servos react, which varies on a real robot."""
        runner, data = self.runner, self.data
        runner.bam_delay = pollen.BamCommandDelay(pollen.BAM_DELAY_MIN_LAG, pollen.BAM_DELAY_MAX_LAG, seed=seed)
        mujoco.mj_resetData(self.model, data)
        trunk = runner._trunk_qpos_adr
        data.qpos[trunk : trunk + 7] = [0, 0, 0.12, 1, 0, 0, 0]
        data.qpos[runner.joint_qpos_indices] = runner.default_pose
        mujoco.mj_forward(self.model, data)
        runner.set_mouth(pollen.MOUTH_CLOSED)
        runner.last_action[:] = 0
        targets = runner.full_targets(runner.default_pose)
        self.servos.q_target[:] = targets
        runner.bam_delay.reset(targets)
        self._offsets = [np.zeros(14, dtype=np.float32)] * 10

    def step(self, network="stand", twist=(0, 0, 0), head=(0, 0, 0, 0), roll=0.0, drop=0.0, legs=None):
        """One tick, balanced by one of Pollen's networks.

        twist: forward speed, sideways speed, turning speed. head: neck pitch, pitch, yaw, roll. roll: lean the
        body sideways. drop: metres to crouch. legs: {joint: radians} to add on top.

        The networks ignore height commands and cancel any leg movement they did not ask for. So drop and legs
        are added to the servo targets and subtracted from the joint readings the network sees: it keeps
        balancing without knowing about them.
        """
        runner = self.runner
        runner.ort_session = self.networks[network]
        runner.command = np.array([*twist, *head, 0, 0, 0, roll, 0, 0], dtype=np.float32)
        runner.set_mouth(pollen.MOUTH_CLOSED)
        offset = self._crouch(drop)
        for joint, angle in (legs or {}).items():
            offset[runner.policy_joint_names.index(joint)] += angle
        self._offsets.append(offset)
        pose = runner.default_pose
        runner.default_pose = pose + self._offsets[-1 - BEND_LAG]
        action = runner.infer()
        runner.default_pose = pose + offset
        runner.apply_action(action)
        runner.default_pose = pose
        self.advance()

    def advance(self):
        """Run the physics for one tick with whatever the servos were last told."""
        for _ in range(PHYSICS_STEPS):
            self.runner.bam_delay.apply(self.servos)
            self.servos.update()
            mujoco.mj_step(self.model, self.data)

    def _crouch(self, drop):
        offset = np.zeros(14, dtype=np.float32)
        if drop > 0:
            heights, angles = self._crouch_angles
            names = self.runner.policy_joint_names
            for i, joint in enumerate(BENDING):
                angle = np.interp(drop, heights, angles[:, i])
                offset[names.index("left_" + joint)] = angle
                offset[names.index("right_" + joint)] = -angle
        return offset

    def lift_table(self, heights):
        """Hip, knee and ankle angles that raise a flat foot by each height, straight up."""
        model, data = self.model, mujoco.MjData(self.model)
        foot = model.geom_bodyid[model.geom("left_foot_collision").id]
        joints = [model.joint("left_" + joint).qposadr[0] for joint in BENDING]

        def place(angles):
            data.qpos[:] = 0
            data.qpos[3] = 1
            data.qpos[self.runner.joint_qpos_indices] = self.runner.default_pose
            data.qpos[joints] += angles
            mujoco.mj_forward(model, data)
            return data.xpos[foot].copy(), data.xmat[foot].reshape(3, 3).copy()

        home, level = place(np.zeros(3))
        nudges = ([0, 0, 0], [0.2, 0.4, 0.2], [-0.2, 0.4, -0.2], [0.2, -0.4, 0.2], [-0.2, -0.4, -0.2])
        table, angles = [], np.zeros(3)
        for height in heights:

            def miss(guess, height=height):
                at, turned = place(guess)
                moved = [(at[0] - home[0]) * 100, (at[2] - home[2] - height) * 100]
                return [*moved, *(turned[:, 0] - level[:, 0]), *(turned[:, 1] - level[:, 1])]

            tries = [least_squares(miss, np.clip(angles + nudge, -1.49, 1.49), bounds=(-1.5, 1.5)) for nudge in nudges]
            last = angles
            angles = min(tries, key=lambda r: r.cost + 1e-6 * np.abs(r.x - last).sum()).x
            table.append(angles)
        return np.asarray(heights), np.array(table)

    @property
    def position(self):
        """Where the body is: x, y, z in metres."""
        trunk = self.runner._trunk_qpos_adr
        return self.data.qpos[trunk : trunk + 3].copy()

    @property
    def yaw(self):
        """Which way the body faces, in degrees from -180 to 180."""
        w, x, y, z = self._rotation
        return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    @property
    def fallen(self):
        _, x, y, _ = self._rotation
        return bool(1 - 2 * (x * x + y * y) < 0.6 or self.position[2] < 0.05)  # a deep crouch is 0.068

    @property
    def _rotation(self):
        trunk = self.runner._trunk_qpos_adr
        return self.data.qpos[trunk + 3 : trunk + 7]
