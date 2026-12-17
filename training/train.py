"""Learn to dance to a target movement, with thousands of simulated ducks at once. Needs an NVIDIA GPU.

python -m training.train bunny_hop
python -m training.train bunny_hop --ducks 16 --rounds 2    # check that it runs, on any computer

Writes a network every 250 rounds to runs/<dance>/<time>/. It has the same inputs and outputs as Pollen's own
moves, and hears the beat through the inputs that normally say where to walk and look.
"""

import argparse
import math
import time
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import CurriculumTermCfg, ObservationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking import mdp as tracking
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab_microduck import layout
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks import mdp as microduck
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

from duck_dance.paths import ROOT, TARGETS
from duck_dance.performers import CLOCKS
from training.rewards import FEET, HEAD, TRUNK, rewards

TICKS_PER_ROUND = 24


class Dance(MotionCommand):
    """The target movement, looping for ever instead of jumping elsewhere when it ends."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sole = torch.tensor(np.load(cfg.motion_file)["sole"], dtype=torch.float32, device=env.device)

    def _update_command(self):
        self.time_steps = (self.time_steps + 1) % self.motion.time_step_total
        self.update_relative_body_poses()
        rate = self.cfg.adaptive_alpha
        self.bin_failed_count = rate * self._current_bin_failed + (1 - rate) * self.bin_failed_count
        self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class DanceCfg(MotionCommandCfg):
    def build(self, env):
        return Dance(self, env)


def clocks(env, speeds, pad=0):
    """Where we are in the loop, as hands of clocks that go round this many times per loop."""
    dance = env.command_manager.get_term("motion")
    angle = 2 * math.pi * dance.time_steps[:, None] / dance.motion.time_step_total
    angle = angle * torch.tensor(speeds, device=env.device)
    hands = torch.stack([torch.cos(angle), torch.sin(angle)], -1).flatten(1)
    return torch.nn.functional.pad(hands, (0, pad))


def make_environment(dance, ducks):
    """Pollen's walking task, with its randomised ducks and floors, turned into a dancing task."""
    cfg = make_microduck_velocity_env_cfg()
    cfg.scene.num_envs, cfg.episode_length_s = ducks, 12.0
    for command in ("twist", "head_pose", "body_pose"):
        cfg.commands.pop(command)
    wobble = {"roll": (-0.3, 0.3), "pitch": (-0.3, 0.3), "yaw": (-0.3, 0.3)}
    target = DanceCfg(
        entity_name="robot",
        motion_file=str(TARGETS / f"{dance}.npz"),
        anchor_body_name=TRUNK,
        body_names=(TRUNK, *FEET, HEAD),
        resampling_time_range=(1e9, 1e9),
        sampling_mode="adaptive",  # start anywhere in the dance, most often where it goes wrong
        pose_range={"z": (0, 0.004), "roll": (-0.06, 0.06), "pitch": (-0.06, 0.06), "yaw": (-0.1, 0.1)},
        velocity_range={"x": (-0.1, 0.1), "y": (-0.1, 0.1), **wobble},
        joint_position_range=(-0.04, 0.04),
        debug_vis=False,
    )
    cfg.commands = {"motion": target, **cfg.commands}
    for event in ("reset_base", "reset_robot_joints"):  # the target decides where a try starts
        cfg.events.pop(event)

    for group in ("actor", "critic"):
        inputs = cfg.observations[group].terms
        inputs["command"] = ObservationTermCfg(func=clocks, params={"speeds": CLOCKS[:1], "pad": 1})
        inputs["head_command"] = ObservationTermCfg(func=clocks, params={"speeds": CLOCKS[1:3]})
        inputs["body_command"] = ObservationTermCfg(func=clocks, params={"speeds": CLOCKS[3:]})
    for name, function in {  # the critic may see the whole target, the duck only hears the beat
        "goal": tracking.generated_commands,
        "goal_pos": tracking.motion_anchor_pos_b,
        "goal_ori": tracking.motion_anchor_ori_b,
        "body_pos": tracking.robot_body_pos_b,
        "body_ori": tracking.robot_body_ori_b,
    }.items():
        cfg.observations["critic"].terms[name] = ObservationTermCfg(func=function, params={"command_name": "motion"})

    cfg.rewards = rewards(cfg.rewards)
    smoother = [(0, -0.05), (1000, -0.1), (2000, -0.2), (3000, -0.3)]  # ask for calmer movement as he improves
    cfg.rewards["action_rate_l2"].weight = smoother[0][1]
    stages = [{"step": start * TICKS_PER_ROUND, "weight": weight} for start, weight in smoother]
    cfg.curriculum = {name: cfg.curriculum[name] for name in ("com_range", "head_com_range") if name in cfg.curriculum}
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck.reward_weight, params={"reward_name": "action_rate_l2", "weight_stages": stages}
    )
    ends = ("time_out", "fell_over", "nan_state")
    cfg.terminations = {name: end for name, end in cfg.terminations.items() if name in ends}
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(50)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dance", help="a movement in training/targets")
    parser.add_argument("--ducks", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=4000)
    parser.add_argument("--resume", help="a model_*.pt to carry on from")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=make_environment(args.dance, args.ducks), device=device)
    robot, target = env.scene["robot"], np.load(TARGETS / f"{args.dance}.npz")
    if [*target["body_names"]] != [*robot.body_names] or [*target["joint_names"]] != [*layout.JOINT_NAMES]:
        raise SystemExit("This movement was made for another duck model. Draw it again.")

    agent = deepcopy(MicroduckRlCfg)
    agent.max_iterations, agent.save_interval = args.rounds, 250
    agent.experiment_name = agent.run_name = args.dance
    agent.logger, agent.upload_model = "tensorboard", False
    agent.algorithm.entropy_coef = 0.005
    folder = ROOT / "runs" / args.dance / time.strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MicroduckOnPolicyRunner(wrapped, asdict(agent), str(folder), device)
    if args.resume:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.rounds, init_at_random_ep_len=True)
    env.close()
    print("saved in", folder)


if __name__ == "__main__":
    main()
