import argparse
from pathlib import Path

import isaacgym
assert isaacgym

from ml_logger import logger
from mini_gym import MINI_GYM_ROOT_DIR
from mini_gym.envs.base.legged_robot_config import Cfg
from mini_gym.envs.mini_cheetah.mini_cheetah_config import config_mini_cheetah
from mini_gym.envs.mini_cheetah.velocity_tracking import VelocityTrackingEasyEnv
from mini_gym.envs.wrappers.history_wrapper import HistoryWrapper
from mini_gym_learn.ppo import Runner, RunnerArgs

parser = argparse.ArgumentParser()
parser.add_argument('--iters', type=int, default=20)
parser.add_argument('--num_envs', type=int, default=1024)
args = parser.parse_args()

# 不把 checkpoint 上传到 ml_dash 服务器
logger.upload_file = lambda *a, **k: None
# 关闭视频录制（headless 没有图形上下文）
RunnerArgs.save_video_interval = 0
logger.configure(logger.utcnow('rapid-locomotion/%Y-%m-%d/train/%H%M%S.%f'),
                 root=Path(f'{MINI_GYM_ROOT_DIR}/runs'))

config_mini_cheetah(Cfg)
Cfg.env.num_envs = args.num_envs
Cfg.env.record_video = False

env = VelocityTrackingEasyEnv(sim_device='cuda:0', headless=True, cfg=Cfg)
env = HistoryWrapper(env)
runner = Runner(env, device='cuda:0')
runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=True, eval_freq=100)
print('SHORT TRAINING DONE')