# 3.75 km 拉伸网格全面回退试验

[settings.py](settings.py) 选择 C768、30 层、三格 halo，拉伸中心为 146°E、35°N，拉伸因子为 0.3。3.75 km 指加密区的近似分辨率。试验使用历史海岸处理、正压 RK3、历史温盐平流及逐日强迫。散度与涡度黏性系数均为 0.005，常规水平动量黏性为零，GM90 关闭。正压和斜压步长分别为 5 秒和 100 秒。

在 `full_rollback=True` 下，温盐、海面高度等标量在立方球每个面四个 3×3 角点区使用 `wet_boundaries` 的湿点插值。非对角位置只使用有正权重的湿点。对角位置在两个方向的四点模板都完整时保留四阶外推，支持不完整时只对相邻的有效样本求平均，没有有效近邻时填 0。该规则只改动角点，普通边界、速度旋转、几何场及历史动量格式保持原样。从旧版本的完整状态重启时，应先按新规则重新生成标量角点，保留面内数据和跨步历史量。

历史正压 LMARS 使用一次重力加速度将海面高度差换算为压力势差。波速为零时采用零导数，避免在干格上计算平方根的奇异导数。正波速处沿用原解析导数，正向公式不变。

从 2000 年 1 月 1 日起冷启动，目标为 2007 年 1 月 1 日，共 2,557 天。第 731 天结束时强制分段。下一段重建输运面速度，并在第一步重置上一步正压平流的使用标志，黏性系数保持不变。其他时段从存档恢复时继续使用上一步平流。

[分块驱动](dynamics.py) 调用仓库中的 `OceanModel.bind_stages` 和 `full_rollback` 历史核。3 卡时每卡负责两个面。24 卡时每面切成 2×2 块，在三个动量阶段的黏性差分之前，都通过 [split_viscosity](../c1536/bridge.py) 同步 C/D 网格的横向邻点。整面 namelist 入口与该分布式驱动分开使用。

## 版本与存档

原试验使用 `37175d4` 加试验目录中的历史算子。这里将同一组算法接入仓库的 `full_rollback` 路径。新驱动使用自身源码和初始化清单的摘要，需先生成配套的初始场。原试验目录中的存档继续由原驱动读取。分块转换只改变布局，不改变物理版本或替换初始化摘要。Fortran 使用独立的 NetCDF 重启格式。

## 准备输入

从仓库根目录执行下列示例。使用已安装仓库依赖的 Python 环境，包括 JAX、NumPy 和 netCDF4。将 C768 拉伸网格输入放在 `input-C768/`，计算节点需共享工作目录和输出路径。下列原始输入需另备。

- `duogrid_ocean_full_C768.npz` 提供与海洋输入同一套拉伸网格的度量和重映射系数。
- `data/vertical_grd.nc` 提供垂向网格。
- `data/grid.tile{tile}.nc`、`data/kmt.tile{tile}.nc`、`data/ts.tile{tile}.nc` 和 `data/frc.tile{tile}.nc` 分别提供六个面的网格、海底地形、初始温盐和月气候态强迫。将 `{tile}` 替换为 1 至 6。

在内存充足的 CPU 节点上准备一次整面初场。新建的 `output/init` 供所有后续分段共用。运行时会核对初始化清单、配置和源码摘要。

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_ENABLE_X64=1
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=6 \
  python -m experiments.str500_dv200.prepare --input input-C768 --output output/init
```

## 运行和续算

[run.sh](run.sh) 从当前环境继承 Python 及 Slurm 站点设置。提交时按本地集群指定账户、分区、内存及 GPU 类型。默认使用 JAX 通信。要复现 NCCL 通信，在具备 CUDA 和 NCCL 的环境中执行以下两行。

```bash
LICOM_PYTHON="$(command -v python)" bash src/native_halo/build.sh nccl
export LICOM_HALO_BACKEND=nccl
```

下面展示两种独立的冷启动方式。每次运行使用新的输出目录。每个作业段会在达到请求天数、历史分段日、目标日或接近作业时限时结束。

```bash
sbatch -N 1 -n 3 --ntasks-per-node=3 --gres=gpu:3 experiments/str500_dv200/run.sh \
  --init output/init --output output/part1 --days 341

sbatch -N 6 -n 24 --ntasks-per-node=4 --gres=gpu:4 experiments/str500_dv200/run.sh \
  --init output/init --output output/cold24
```

每隔 30 个模拟日及每段结束时保存 11 个 FP64 场，包括 `utf/vtf` 和 `prev_advx/prev_advy`。以 `latest.json` 指向的完整存档为准。若首段因时限仅完成 100 天，以下示例用相同卡数接续到第 341 天。根据实际已存天数调整 `--days` 和路径。此驱动每次提交一段。

```bash
sbatch -N 1 -n 3 --ntasks-per-node=3 --gres=gpu:3 experiments/str500_dv200/run.sh \
  --init output/init --resume output/part1 --output output/part2 --days 241
```

将三卡第 341 天存档转换为 24 卡时，先确认来源目录的 `latest.json` 对应第 294,624 步。转换按原生格点切片，包含每侧三格 halo。续算必须使用原始的初始化目录。下例假定 `part2` 已达到该步。

```bash
python experiments/str500_dv200/remap.py --source output/part2 --output output/seed24
sbatch -N 6 -n 24 --ntasks-per-node=4 --gres=gpu:4 experiments/str500_dv200/run.sh \
  --init output/init --resume output/seed24 --output output/part3
```

`status.json` 给出实时进度和恢复核对结果，`diagnostics.jsonl` 记录全局量及异常。黑潮区覆盖 130–160°E、25–45°N，`kuro/` 下按月末和存档日输出快照及逐日末值的分段平均。合并同月多段时按 `idx` 对齐原生格点，按 `count` 加权，仅使用已存档的时段。

## 无输入数据的 CPU 验证

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 LICOM_HALO_BACKEND=jax
python -m unittest experiments.str500_dv200.test_driver
python -m experiments.str500_dv200.test_remap --jax
python -m unittest discover -s tests -p test_full_rollback.py
PYTHONPATH="src:tests:." JAX_ENABLE_X64=1 JAX_NUM_CPU_DEVICES=24 python -m unittest test_rollback_corners test_ocean_halo test_ocean_remap
for n in 3 24; do
  XLA_FLAGS=--xla_force_host_platform_device_count=$n python -m experiments.str500_dv200.check_layout
done
XLA_FLAGS=--xla_force_host_platform_device_count=24 python -m experiments.str500_dv200.check_halo
```

这些检查覆盖分段日历、重启读写、两种分块布局、完整海洋计算图、强迫、诊断和合成海岸场上的黏性 halo。实际 GPU 传输和长期稳定性需从运行记录中确认。
