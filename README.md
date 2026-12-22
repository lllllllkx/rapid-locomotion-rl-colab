# Rapid Locomotion via Reinforcement Learning · Colab 复现评测链路

基于 RSS 2022 论文 **Rapid Locomotion via Reinforcement Learning**（MIT Improbable AI Lab）开源仓库 [Improbable-AI/rapid-locomotion-rl](https://github.com/Improbable-AI/rapid-locomotion-rl)，在 **Google Colab（Tesla T4）+ NVIDIA Isaac Gym Preview 4** 上完成的一整套可复现实验流程：

- 在 Colab 里搭出 **Python 3.8 + torch 1.10 + Isaac Gym Preview 4** 的可用环境（headless、GPU PhysX）；
- 用官方预训练权重 `ac_weights_003999.pt` 做**固定指令评测**：3.9 m/s 冲刺、5.7 rad/s 原地自转；
- 解析官方仓库随附的 **outputs.log**（383.1M 环境步、2.58 h 墙钟）；
- 可选：跑 **20 次迭代的短程训练**，只验证 PPO + RMA 训练链路可执行。

仓库内容 = 1 个带完整输出的 notebook + 从中抽出的 4 个独立脚本 + 2 张结果图 + 运行环境 JSON。**原实验报告（docx/html）与课程材料不在本仓库。**

---

## 一、结论速览

| 任务 | 指令 | 同步真值 / 参考 | 本次仿真实测 | 相对差异 |
|---|---|---|---|---|
| 冲刺（Student） | vx = 3.9 m/s | 3.9 m/s（论文实机） | **4.0746 m/s**（稳态） | +4.5% |
| 冲刺（Teacher） | vx = 3.9 m/s | — | 4.0679 m/s（稳态） | — |
| 原地自转（Student） | wz = 5.7 rad/s | 5.7 rad/s（论文实机） | **5.6332 rad/s**（稳态） | −1.2% |

补充指标（同一批评测，`results/eval_summary.json`）：

| 指标 | Sprint-Student | Sprint-Teacher | Spin-Student |
|---|---|---|---|
| 全程平均 vx | 3.8949 m/s | 3.8702 m/s | −0.0306 m/s |
| 稳态平均 vx | 4.0746 m/s | 4.0679 m/s | −0.0533 m/s |
| vx 最大值 / 标准差 | 4.1332 / 0.6153 | 4.1125 / 0.6321 | 0.1577 / 0.0439 |
| 稳态平均 wz | −0.1112 rad/s | −0.1496 rad/s | **5.6332 rad/s** |
| `tracking_rmse_vx` | 0.1761 | 0.1687 | 0.0564（注意：是 vx 的 RMSE） |
| 平均机体高度 | 0.2469 m | 0.2551 m | 0.2803 m |
| 评测期重置次数 | 0 | 0 | 0 |

官方训练日志（仓库自带 `outputs.log`，**不是**本次 T4 运行产生的）：

| 指标 | 值 |
|---|---|
| 日志记录点 / 最终迭代 | 400 / 3990 |
| 累计环境步 | 383.1 M |
| 墙钟耗时 | 2.58 h |
| episode return | 0.00 → 6.98（峰值 7.94） |
| command area | 0.006 → 0.204（×34.0） |

![评测曲线](figures/fig1_eval_curves.png)

*图 1　(a) 冲刺任务 600 步前向速度曲线，Student 与 Teacher 几乎重合；(b) 自转任务 400 步偏航角速度曲线（50 Hz 控制）。*

![训练日志](figures/fig2_training_curves.png)

*图 2　官方训练日志解析：(a) episode return 随环境步上升并在 7 附近平台化；(b) command area 从 0.006 单调扩张到 0.204。*

---

## 二、先把边界说清楚

这一条比上面任何数字都重要：

1. 本次评测用的是**官方预训练权重**，不是从随机初始化重训出来的策略。所以这是"环境适配 + 预训练策略评测"，不是"论文规模训练复现"。
2. 训练曲线来自**官方仓库历史上的 `outputs.log`**，Colab 上并没有跑完 383M 步；短程训练只有 20 次迭代，与 383M 步相差数个量级，只能说明训练程序能跑起来，不能用于评价策略性能。
3. 论文的 3.9 m/s / 5.7 rad/s 是**真实 Mini Cheetah 硬件**测量值。本仓库的 4.07 / 5.63 是**仿真平地、零域随机化、无噪声**下的稳态值。两者同量级，但不是同条件实验，不能据此声称完成了 sim-to-real 复现。
4. Teacher 与 Student 在冲刺稳态上差 0.0067 m/s，只说明"在这一个任务、这一组速度指标上接近"，不足以证明两者在所有状态与任务上等价。

---

## 三、实验环境

| 项目 | 实际配置 |
|---|---|
| 平台 / GPU | Google Colab，NVIDIA Tesla T4（15360 MiB，驱动 580.82.07） |
| 仿真器 | NVIDIA Isaac Gym **Preview 4**（源码 `pip install -e`，headless，GPU PhysX） |
| Python | 独立 Conda **3.8.18**（Colab 内核为 3.13，仅用于驱动 notebook） |
| PyTorch / CUDA | 1.10.0+cu113 |
| NumPy | 1.23.5 |
| params-proto | **2.10.2**（不能用 3.x） |
| Gym | 0.26.2 |
| 权重 | 官方 `ac_weights_003999.pt`（约 2.31 MiB） |
| 官方仓库 commit | `f5143ef` |

## 四、策略结构

| 模块 / 输入 | 维度或结构 | 说明 |
|---|---|---|
| `obs` | 42 | 重力方向、速度指令、关节位置/速度、上一时刻动作等 |
| `obs_history` | 630 | 15 帧 × 42 维历史观测 |
| `privileged_obs` | 18 | 训练阶段仅供 Teacher |
| Environment Factor Encoder | 18→256→128→18，ELU | 从特权量估计环境因子 |
| Adaptation Module | 630→256→32→18，ELU | Student 用历史观测估计同一表征 |
| Actor MLP | 60→512→256→128→12 | 60 = 42 obs + 18 估计因子 |
| Critic MLP | 60→512→256→128→1 | — |

---

## 五、Notebook 目录

`rapid_locomotion_rl_colab.ipynb`（20 个代码单元，保留全部执行输出）

| 节 | 内容 |
|---|---|
| 0–1 | 全局配置（路径、checkpoint、指令参数）、检查 GPU/内存/磁盘 |
| 2 | 上传 Isaac Gym Preview 4 安装包（Colab 需手动上传，仓库不含安装包） |
| 3–4 | Conda 建 Python 3.8 环境；安装 torch 1.10.0+cu113 与锁定版本依赖 |
| 5 | 安装 Isaac Gym 并验证 `gymtorch`（首次 import 触发 ninja 编译） |
| 6 | 克隆官方仓库 + 应用 2 处源码补丁 + 扫描自带权重 |
| 7 | 冒烟测试 `smoke_test.py`：64 环境、零动作、20 步 → `SMOKE TEST PASSED` |
| 8–9 | 评测脚本 `eval_policy.py`；执行三组固定指令评测 |
| 10 | 画速度/角速度跟踪曲线 → `results/eval_curves.png` |
| 11 | 解析官方 `outputs.log` → `results/training_curves.png` |
| 12 | 可选短程训练 `train_short.py`（1024 环境 × 20 次迭代） |
| 13 | 保存运行环境记录 JSON（即本仓库 `results/eval_summary.json`） |
| 14 | 结果汇总、指标口径、复现边界与常见问题 |

---

## 六、跑通过程中踩到的坑（可直接复用）

| 现象 | 根因 | 处理 |
|---|---|---|
| `gymtorch` 编译报找不到 ninja | torch 的 `verify_ninja_availability()` 只查 `PATH`，Colab 内核 `PATH` 不含 `/opt/conda/bin` | 所有子进程统一走 `run()`，内部硬编码 `PATH=/opt/conda/bin:$PATH` |
| 编译成功但 import 报 `GLIBCXX_3.4.32` 缺失 | 编译用系统 gcc 13，加载时却被 `LD_LIBRARY_PATH=/opt/conda/lib` 指向 conda 旧版 libstdc++ | `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` |
| headless 下创建环境报图形设备错误 | `graphics_device_id` 仍指向 GPU | 补丁：headless 时置 `-1`（`scripts/patch_mini_gym.py`） |
| 无相机但仍在调 `render_all_camera_sensors` | 渲染调用未做 headless 判断 | 补丁：`if not self.headless:` 再渲染 |
| plane 地形报 `x_offset` 不存在 / 传送机器人异常 | `x_offset` 只有 Terrain 类才赋值，plane 不实例化 Terrain | 配置层修：`Cfg.terrain.teleport_robots = False` |
| `params-proto` 报 `'type' object is not subscriptable` | 3.x 用了 `tuple[Any, bool]` 语法且删除了 `neo_proto` | 锁定 `params-proto==2.10.2` |
| 补丁脚本第二次运行报 `assert old string not found` | 非幂等 | 补丁改为幂等：先查 `new` 存在则 `[skip]`，再查 `old` |
| 内核 Python 3.13 与 Isaac Gym 要求的 ≤3.9 打架 | 两套环境混用，`pip` 装到了错误解释器 | Isaac Gym 相关一律 `/opt/conda/bin/python` 子进程执行，`pip` 显式 `-m pip` |

---

## 七、指标口径（复用时最容易出错的地方）

- 评测为 4 个并行环境；冲刺 600 步、预热 120 步，自转 400 步、预热 80 步（50 Hz 控制）。
- **稳态统计起点** `lo = max(warmup, steps // 2)`：冲刺从第 300 步起，自转从第 200 步起。
- **`tracking_rmse_vx` 恒为前向线速度 `vx` 的 RMSE**。自转实验里它等于 0.0564，**不是**偏航角速度 `wz` 的跟踪误差；不要把它标成角速度误差。
- 自转任务的横向漂移看 `vx` 均值（−0.0306 m/s）与稳态值（−0.0533 m/s），不是看 RMSE。

---

## 八、如何运行

1. 打开 `rapid_locomotion_rl_colab.ipynb`（Colab 运行时选 **GPU**）。
2. 准备好 Isaac Gym Preview 4 安装包 `IsaacGym_Preview_4_Package.tar.gz`（NVIDIA 开发者下载，需登录；**本仓库不提供**），在第 2 节手动上传。
3. 按第 3–5 节顺序执行环境准备，看到 `gymtorch` 编译通过即成功。
4. 第 6 节克隆仓库并打补丁；权重由官方仓库自带，无需另外下载。
5. 第 7 节跑冒烟测试，输出 `SMOKE TEST PASSED` 表示仿真链路正常。
6. 第 9–11 节跑三组评测并出图；第 12 节（可选）跑短程训练。
7. Colab 运行时重置后需从第 2 节重来（`/content` 会被清空）。

单独使用抽出的脚本（在已装好 Isaac Gym 的 Python 3.8 环境里）：

```bash
# 在 rapid-locomotion-rl 仓库根目录
python scripts/patch_mini_gym.py                 # 幂等源码补丁
python scripts/smoke_test.py                     # 环境冒烟测试
python scripts/eval_policy.py \
    --checkpoint runs/rapid-locomotion/example/train/201852.132488/checkpoints/ac_weights_003999.pt \
    --vx 3.9 --wz 0 --steps 600 --warmup 120 --policy student \
    --out results/sprint_student.json --npz results/sprint_student.npz
python scripts/train_short.py --iters 20 --num_envs 1024
```

> `scripts/` 里的三个脚本与 notebook 中 `%%writefile` 写出的版本一致，并已包含 notebook 后续补充的 `teleport_robots = False` 修复。

---

## 九、仓库结构

```
rapid-locomotion-rl-colab/
├── rapid_locomotion_rl_colab.ipynb   # 主 notebook（含全部执行输出）
├── scripts/
│   ├── patch_mini_gym.py             # headless / 相机渲染 2 处幂等补丁
│   ├── smoke_test.py                 # 64 环境冒烟测试
│   ├── eval_policy.py                # 固定指令评测（student / teacher）
│   └── train_short.py                # 20 次迭代短程训练
├── figures/
│   ├── fig1_eval_curves.png          # 冲刺 / 自转跟踪曲线
│   └── fig2_training_curves.png      # 官方训练日志曲线
├── results/
│   └── eval_summary.json             # 运行环境 + 三组评测指标（转自 notebook 输出）
├── requirements.txt
└── README.md
```

## 十、未收录内容说明

| 未收录 | 原因 |
|---|---|
| 实验报告（`Rapid_Locomotion_RL_可视化增强版实验报告.docx`、`rapid-locomotion-rl-report.docx/.html`） | 课程作业文本，按作者要求不公开 |
| Isaac Gym Preview 4 安装包（`IsaacGym_Preview_4_Package.tar.gz`） | NVIDIA 许可条款限制，需自行从官方下载；且体积远超仓库合理范围 |
| 官方仓库源码与官方预训练权重 | 属于 [Improbable-AI/rapid-locomotion-rl](https://github.com/Improbable-AI/rapid-locomotion-rl)，notebook 内直接 `git clone`，不重复托管 |
| `results/*.npz` 原始时序、评测过程截图 | 体积大、与 `figures/` 重复；如需可用 `eval_policy.py --npz` 自行生成 |
| 短程训练的 checkpoint / 日志 | Colab 运行时重置后已丢失，属过程性产物 |

## 十一、参考文献

1. Margolis, G. B., Yang, G., Paigwar, K., Chen, T., & Agrawal, P. *Rapid Locomotion via Reinforcement Learning.* RSS, 2022.
2. Kumar, A., Fu, Z., Pathak, D., & Malik, J. *RMA: Rapid Motor Adaptation for Legged Robots.* RSS, 2021.
3. [Improbable-AI/rapid-locomotion-rl](https://github.com/Improbable-AI/rapid-locomotion-rl)（官方实现）
4. NVIDIA. *Isaac Gym Preview 4 Documentation and Package.*
