# DS-MRNav

[English](README.md) | [简体中文](README_zh-CN.md)

论文官方代码：

> **DS-MRNav: Distributed Multi-Robot Navigation with Static Obstacles via a Decoupled-State Dual-Stream Framework**
>
> 已被 *IEEE Robotics and Automation Letters (RA-L)* 接收，2026。

## 测试环境

本项目已在以下系统上测试通过：

- Ubuntu 20.04、22.04
- Python 3.8
- PyTorch 2.x
- Gym 0.20.0

## 安装

创建环境后，根据本机 CPU/CUDA 安装对应的 PyTorch：

```bash
conda create -n dsmrnav python=3.8
conda activate dsmrnav
# 在此安装适合当前 CPU/CUDA 平台的 PyTorch。
```

Gym 0.20.0 需要以下旧版构建工具：

```bash
pip install "setuptools==65.5.0" "pip==21.3.1" wheel
pip install gym==0.20.0
```

仓库已包含 DS-MRNav 使用的修改版 `intelligent-robot-simulator`。使用以下命令安装模拟器、DS-MRNav 和本地 Gym 环境：

```bash
./setup.sh
```

## 评测

运行 4 台机器人的空旷场景：

```bash
python ds_mrnav/policy_test/test_open_space.py
```

运行 6 台机器人的静态障碍物场景：

```bash
python ds_mrnav/policy_test/test_obstacle.py
```

两条命令默认渲染 100 局，并在 CUDA 可用时自动使用 CUDA。障碍物地图由 `ds_mrnav/policy_test/obstacle_world.yaml` 配置。

常用参数包括 `--robot-number`、`--num-episodes`、`--seed`、`--device {auto,cpu,cuda}`、`--no-render`、`--save` 和 `--show-traj`。完整参数请运行脚本并添加 `--help`。例如：

```bash
python ds_mrnav/policy_test/test_open_space.py --num-episodes 10 --no-render
python ds_mrnav/policy_test/test_obstacle.py --device cuda --show-traj
```

结果写入 `ds_mrnav/policy_test/outputs/`。

## 训练

静态流 CNN 在强化学习前离线预训练，并在策略训练期间保持冻结。使用随仓库提供的地图重新训练 Risk Encoder：

```bash
python ds_mrnav/policy_train/train_risk_encoder.py \
  --maps-dir maps --epochs 2000 --samples 350000 \
  --save ds_mrnav/policy_train/best_model_light.pth
```

导航策略采用论文中的课程训练流程：

| 阶段 | 初始权重 | 机器人 | 地图 | PPO epoch | 地图切换 |
| --- | --- | ---: | --- | ---: | --- |
| 动态避碰 | 新策略 | 4 | Map0（空旷） | 500 | 不切换 |
| 静态避障 | 阶段 1 | 4 | Maps 1–4 | 800 | 每 50 个 epoch |
| 高密度交互 | 阶段 2 | 6 | Maps 1–4 | 1000 | 每 25 个 epoch |

为每个阶段配置 `ds_mrnav/policy_train/train.py` 中的 `TrainConfig`，并在 `ds_mrnav/policy_train/train_world.yaml` 中设置初始地图，然后运行：

```bash
python ds_mrnav/policy_train/train.py
```

发布策略使用 `orca_hp` 动态观测和冻结的 Risk Encoder。阶段切换时加载上一阶段的策略 checkpoint。训练快照保存到 `ds_mrnav/policy_train/model_save/`，该目录不会纳入 Git。

## 引用

正式出版信息可用后将补充完整元数据：

```bibtex
@article{henryliu2026dsmrnav,
  title   = {DS-MRNav: Distributed Multi-Robot Navigation with Static Obstacles via a Decoupled-State Dual-Stream Framework},
  author  = {henryliu and others},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026}
}
```

机器可读的引用信息见 `CITATION.cff`。

## 许可证与致谢

DS-MRNav 使用 MIT 许可证，详见 `LICENSE` 和 `NOTICE`。

本项目基于 [hanruihua/rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav)，并包含修改后的 [hanruihua/intelligent-robot-simulator](https://github.com/hanruihua/intelligent-robot-simulator)。相关上游版权和许可证声明均予以保留。
