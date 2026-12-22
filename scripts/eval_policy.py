import argparse
import json
from pathlib import Path

import numpy as np


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--policy", type=str, default="student", choices=["student", "teacher"])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--npz", type=str, default=None)
    return parser.parse_args()


def main():
    args = get_args()

    import isaacgym  # noqa: F401  (must be imported before torch)
    import torch
    from mini_gym.envs.base.legged_robot_config import Cfg
    from mini_gym.envs.mini_cheetah.mini_cheetah_config import config_mini_cheetah
    from mini_gym.envs.mini_cheetah.velocity_tracking import VelocityTrackingEasyEnv
    from mini_gym.envs.wrappers.history_wrapper import HistoryWrapper
    from mini_gym_learn.ppo.actor_critic import ActorCritic

    torch.manual_seed(0)
    np.random.seed(0)

    config_mini_cheetah(Cfg)
    Cfg.env.num_envs = args.num_envs
    Cfg.env.record_video = False
    Cfg.env.episode_length_s = 120.0

    # deterministic, flat-ground evaluation
    Cfg.terrain.mesh_type = "plane"
    Cfg.terrain.curriculum = False
    Cfg.terrain.measure_heights = False
    Cfg.terrain.teleport_robots = False
    Cfg.commands.command_curriculum = False
    Cfg.commands.heading_command = False
    Cfg.commands.resampling_time = 1e6
    Cfg.noise.add_noise = False
    Cfg.domain_rand.push_robots = False
    Cfg.domain_rand.randomize_friction = False
    Cfg.domain_rand.randomize_restitution = False
    Cfg.domain_rand.randomize_base_mass = False
    Cfg.domain_rand.randomize_com_displacement = False
    Cfg.domain_rand.randomize_motor_strength = False
    Cfg.domain_rand.randomize_Kp_factor = False
    Cfg.domain_rand.randomize_Kd_factor = False

    env = VelocityTrackingEasyEnv(sim_device="cuda:0", headless=True, cfg=Cfg)
    device = env.device

    def fixed_commands(env_ids):
        env.commands[env_ids, 0] = args.vx
        env.commands[env_ids, 1] = 0.0
        env.commands[env_ids, 2] = args.wz
        env.commands[env_ids, 3] = 0.0

    env._resample_commands = fixed_commands

    wrapped = HistoryWrapper(env)
    obs = wrapped.reset()

    model = ActorCritic(
        env.num_obs, env.num_privileged_obs, wrapped.num_obs_history, env.num_actions
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    vx_log, wz_log, height_log = [], [], []
    resets = 0
    print("command vx=%.2f m/s, wz=%.2f rad/s | policy=%s | steps=%d"
          % (args.vx, args.wz, args.policy, args.steps))

    with torch.no_grad():
        for step in range(args.steps):
            batch = {k: v.to(device) for k, v in obs.items()}
            if args.policy == "student":
                actions = model.act_inference(batch)
            else:
                actions = model.act_teacher(batch["obs"], batch["privileged_obs"])
            obs, _, _, _ = wrapped.step(actions)

            resets += int(env.reset_buf.sum().item())
            vx_log.append(env.base_lin_vel[:, 0].mean().item())
            wz_log.append(env.base_ang_vel[:, 2].mean().item())
            height_log.append(env.root_states[:, 2].mean().item())
            if step % 100 == 0:
                print("  t=%4d  vx=%+.2f  wz=%+.2f  z=%.2f"
                      % (step, vx_log[-1], wz_log[-1], height_log[-1]))

    vx = np.asarray(vx_log)
    wz = np.asarray(wz_log)
    height = np.asarray(height_log)
    lo = max(args.warmup, args.steps // 2)

    def summarize(x):
        return {
            "mean": round(float(x.mean()), 4),
            "steady": round(float(x[lo:].mean()), 4),
            "max": round(float(x.max()), 4),
            "min": round(float(x.min()), 4),
            "std": round(float(x.std()), 4),
        }

    result = {
        "policy": args.policy,
        "command": {"vx": args.vx, "wz": args.wz},
        "steps": args.steps,
        "num_envs": args.num_envs,
        "vx": summarize(vx),
        "wz": summarize(wz),
        "tracking_rmse_vx": round(float(np.sqrt(np.mean((vx[lo:] - args.vx) ** 2))), 4),
        "mean_height": round(float(height.mean()), 4),
        "reset_steps": resets,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    if args.npz:
        np.savez(args.npz, vx=vx, wz=wz, height=height)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()