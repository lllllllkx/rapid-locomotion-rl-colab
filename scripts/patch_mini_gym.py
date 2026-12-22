"""对官方仓库补丁：headless 图形设备 + 无相机时跳过相机渲染。
幂等，重复执行会打印 [skip]。用法：在 rapid-locomotion-rl 仓库根目录执行
    python scripts/patch_mini_gym.py
"""
from pathlib import Path


def patch(path, old, new, label):
    p = Path(path)
    s = p.read_text()
    if new in s:
        print('[skip] 已经打过补丁:', label)
        return
    if old not in s:
        raise SystemExit('[error] %s 结构与预期不符，请检查文件是否被改动过' % label)
    p.write_text(s.replace(old, new))
    print('[ok] 已打补丁:', label)


patch(
    'mini_gym/envs/base/base_task.py',
    """        self.graphics_device_id = self.sim_device_id
        if self.headless == True:
            self.graphics_device_id = self.sim_device_id""",
    """        self.graphics_device_id = self.sim_device_id
        if self.headless == True:
            self.graphics_device_id = -1""",
    'base_task.py headless 图形设备',
)

patch(
    'mini_gym/envs/base/legged_robot.py',
    """        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.render_all_camera_sensors(self.sim)""",
    """        self.gym.refresh_rigid_body_state_tensor(self.sim)
        if not self.headless:
            self.gym.render_all_camera_sensors(self.sim)""",
    'legged_robot.py 相机渲染',
)
