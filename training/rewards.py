"""What the duck is paid for while it learns a dance."""

import mujoco
import numpy as np
import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.tracking import mdp as tracking
from mjlab.utils.lab_api.math import quat_apply

from training.skeleton import SIDES, SINK

TRUNK, FEET, HEAD = "trunk_base", ("ankle_left", "ankle_right"), "jaw"
UP = 0.006  # metres: the dancer's foot counts as lifted above this
DOWN = 0.003  # and as on the floor below this


def rewards(old):
    """All rewards. old: the rewards of Pollen's walking task, some of which still apply."""
    motion, touch = {"command_name": "motion"}, {"sensor_name": "feet_ground_contact"}
    feet, head = {**motion, "body_names": FEET}, {**motion, "body_names": (HEAD,)}

    def reward(function, weight, **params):
        return RewardTermCfg(func=function, weight=weight, params=params)

    # Standing still must never pay well, so the biggest rewards are only on offer while the dancer's feet are up.
    paid = {
        "lifting": reward(lifting, 5),
        "hopping": reward(hopping, 20),
        "leaping": reward(leaping, 30),
        "springing": reward(springing, 4),
        "feet_place": reward(feet_place, 1, std=0.035),
        "feet_place_fine": reward(feet_place, 1.5, std=0.014),
        "feet_height": reward(feet_height, 1.5, std=0.010),
        "feet_down": reward(feet_down, 1, **touch),
        "feet_tilt": reward(tracking.motion_relative_body_orientation_error_exp, 1, **feet, std=0.3),
        "head": reward(tracking.motion_relative_body_orientation_error_exp, 1, **head, std=0.3),
        "head_place": reward(tracking.motion_relative_body_position_error_exp, 0.5, **head, std=0.03),
        "joints": reward(joints, 1, std=0.25),
        "where": reward(tracking.motion_global_anchor_position_error_exp, 0.5, **motion, std=0.08),
        "facing": reward(tracking.motion_global_anchor_orientation_error_exp, 2.5, **motion, std=0.4),
        "turning": reward(turning, 0.75, std=1.5),
        "speed": reward(tracking.motion_global_body_linear_velocity_error_exp, 0.75, **motion, std=0.25),
        "sliding": reward(sliding, -0.5, **touch),
    }
    kept = ("action_rate_l2", "dof_pos_limits", "self_collisions", "mouth_tracking")
    return paid | {name: old[name] for name in kept}


def _dance(env):
    return env.command_manager.get_term("motion")


def _feet(dance):
    return [dance.cfg.body_names.index(foot) for foot in FEET]


def _on_floor(env, sensor_name):
    return env.scene[sensor_name].data.found.view(env.num_envs, 2, -1).amax(-1) > 0


def _lift(env):
    """How high the dancer's feet are, and which share of that the duck's feet manage, from 0 to 1."""
    dance = _dance(env)
    if not hasattr(dance, "sole_corners"):
        dance.sole_corners = _sole_corners(env.sim.mj_model, env.device)
    feet, want = _feet(dance), dance.sole[dance.time_steps]
    turns = dance.robot_body_quat_w[:, feet, None].expand(-1, -1, 8, -1)
    corners = quat_apply(turns, dance.sole_corners.expand(env.num_envs, -1, -1, -1))
    have = corners[..., 2].amin(-1) + dance.robot_body_pos_w[:, feet, 2] + SINK
    return want, (have / want.clamp(min=UP)).clamp(0, 1)


def _sole_corners(model, device):
    """The eight corners of the box around each sole, seen from its foot."""
    corners = []
    for side in SIDES:
        geom = next(i for i in range(model.ngeom) if model.geom(i).name.endswith(f"{side}_foot_collision"))
        middle, half, turn = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:], np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
        box = np.array([middle + half * [x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        corners.append(model.geom_pos[geom] + box @ turn.reshape(3, 3).T)
    return torch.tensor(np.array(corners), dtype=torch.float32, device=device)


def _feet_error(env):
    """Where the dancer's feet are minus where the duck's are, seen from the body."""
    dance = _dance(env)
    return (dance.body_pos_relative_w - dance.robot_body_pos_w)[:, _feet(dance)]


def lifting(env):
    """While the dancer stands on one foot: for getting the other one up."""
    want, share = _lift(env)
    up = want > UP
    return (share * up).sum(-1) * (up.sum(-1) == 1)


def hopping(env):
    """While the dancer is in the air: for getting both feet up. The lower foot sets the score."""
    want, share = _lift(env)
    return share.amin(-1) * (want > UP).all(-1)


def leaping(env):
    """While the dancer is in the air: for travelling the same way, with both feet up."""
    dance = _dance(env)
    feet = _feet(dance)
    want = dance.body_lin_vel_w[:, feet, :2].mean(1)
    have = dance.robot_body_lin_vel_w[:, feet, :2].mean(1)
    share = (want * have).sum(-1) / want.square().sum(-1).clamp(min=0.01)
    return share.clamp(0, 1) * hopping(env)


def springing(env, above=0.12):
    """While the dancer pushes off: for moving the body up as fast as they do."""
    dance = _dance(env)
    want, have = dance.anchor_lin_vel_w[:, 2], dance.robot_anchor_lin_vel_w[:, 2]
    return (have / want.clamp(min=above)).clamp(0, 1) * (want > above)


def feet_place(env, std):
    """Feet where the dancer's are, seen from the body. The worse foot sets the score."""
    return torch.exp(-_feet_error(env).square().sum(-1).amax(-1) / std**2)


def feet_height(env, std):
    return torch.exp(-_feet_error(env)[..., 2].square().amax(-1) / std**2)


def feet_down(env, sensor_name):
    """Each foot on the floor when the dancer's is, and off it when theirs is not."""
    dance = _dance(env)
    want, down = dance.sole[dance.time_steps], _on_floor(env, sensor_name)
    return torch.where(want < DOWN, down, torch.where(want > UP, ~down, True)).float().mean(-1)


def joints(env, std):
    dance = _dance(env)
    return torch.exp(-(dance.joint_pos - dance.robot_joint_pos).square().mean(-1) / std**2)


def turning(env, std):
    """Turning as fast as the dancer. The duck cannot sense which way it faces, only how fast it turns."""
    dance = _dance(env)
    return torch.exp(-(dance.anchor_ang_vel_w - dance.robot_anchor_ang_vel_w)[:, 2].square() / std**2)


def sliding(env, sensor_name):
    """How fast feet that touch the floor move along it."""
    dance = _dance(env)
    speed = dance.robot_body_lin_vel_w[:, _feet(dance), :2].square().sum(-1)
    return (speed * _on_floor(env, sensor_name)).sum(-1).clamp(max=1)
