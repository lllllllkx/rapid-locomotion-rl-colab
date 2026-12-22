import isaacgym
assert isaacgym
import torch
from mini_gym.envs.base.legged_robot_config import Cfg
from mini_gym.envs.mini_cheetah.mini_cheetah_config import config_mini_cheetah
from mini_gym.envs.mini_cheetah.velocity_tracking import VelocityTrackingEasyEnv


def main():
    config_mini_cheetah(Cfg)
    Cfg.env.num_envs = 64
    Cfg.env.record_video = False
    Cfg.terrain.mesh_type = "plane"
    Cfg.terrain.curriculum = False
    Cfg.terrain.teleport_robots = False
    Cfg.domain_rand.push_robots = False

    env = VelocityTrackingEasyEnv(sim_device="cuda:0", headless=True, cfg=Cfg)
    env.reset()
    for i in range(20):
        env.step(torch.zeros(env.num_envs, env.num_actions, device=env.device))
        print("Simulating step", i)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()