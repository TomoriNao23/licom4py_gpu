# C1536真实海洋54卡积分

这里提供独立的Slurm多进程入口，使用仓库的真实海洋动力核、湿格边界插值、散度和涡度黏性。只在该入口中启用面内3×3分块和C、D格交错速度补充交换。常规真实海洋入口的分辨率和默认开关保持不变。

## 试验设置

两组均从2115-01-01零点冷启。使用C1536原生六面网格、KMT、温盐和2026-02-24月平均气候态强迫。正压步长6s，斜压步长150s，GM90开启，恢复时间10天，LMARS2波速3m/s。每面切成3×3块，每块512×512，有3圈重叠格。每个进程使用1张A100 80GB，共18个节点、54张卡。

| 试验 | AM_HOR (m²/s) | 散度R | 涡度R | WET |
|---|---:|---:|---:|---|
| control | 7500 | 关闭 | 关闭 | 开 |
| new | 0 | 1/108 | 1/432 | 开 |

`new`为默认参数，可用`--div-r`和`--vort-r`传入分数或十进制数。这里的对照只改变动量黏性。网格及几何度量、干湿分布、初场、热通量和风应力保持一致。两种R均为无量纲数。

## 运行步骤

运行脚本采用Levante的Slurm账户、模块和A100节点配置。使用当前仓库的JAX源码，`LICOM_ENV`指向包含`env.sh`和`.venv`的运行环境，`C1536_ROOT`指向数据根目录，具体文件名见[settings.py](settings.py)。数据文件和二进制库需自行准备。作业使用FP64，集群验证环境为JAX 0.12.1。

在仓库根目录为该环境重新编译NCCL传输库。旧版仅支持两个通信计划。

```bash
export LICOM_ENV=/work/mh0033/m301344/licom
export C1536_ROOT=/work/mh0033/m301344/licom4_scale/C1536
export LICOM_SOURCE=$PWD
(cd "$LICOM_ENV" && source ./env.sh && export LICOM_PYTHON="$LICOM_ENV/.venv/bin/python" && bash "$LICOM_SOURCE/src/native_halo/build.sh" nccl)
cd experiments/c1536
```

先生成整面初场，核验6个原生强迫文件的SHA256、每面7个变量及12×1536×1536尺寸。初始化将保留每天插值所需的12个月强迫，输出目录为`init-作业号`。原生强迫未就绪时会直接报错。如确需重复旧强扩展试验，可对准备和运行两者均显式设置`C1536_FRC=c768`，使用每格复制成2×2的C768强迫。两组清单会明确记录来源。自定义原生强迫目录用`C1536_FRC_DIR`。

```bash
prepare_id=$(sbatch --parsable prepare.sh)
control_id=$(sbatch --parsable --dependency=afterok:$prepare_id --kill-on-invalid-dep=yes --time=00:15:00 run.sh "init-$prepare_id" --case control --days 3 --reserve 120)
new_id=$(sbatch --parsable --dependency=afterok:$prepare_id,afterany:$control_id --kill-on-invalid-dep=yes run.sh "init-$prepare_id" --case new)
```

两组使用同一份初始化清单，启动时核对参数。默认长积分请求12小时，按实际Slurm结束时间和最近一天耗时预留最后一个完整日及至少240秒写盘时间。两组都在第1至3日每天02时及次日零点输出诊断，之后每天零点一次。实际完成天数以`status.json`中的`days`和`stop_reason`为准。若队列提前中断，可从已发布的最近检查点继续。

```bash
sbatch run.sh "init-$prepare_id" --case new --resume "run-$new_id-new"
python3 compare.py "run-$control_id-control" "run-$new_id-new" > paired.csv
```

默认续跑必须匹配同一初始化清单和物理参数。只有显式加`--branch`才允许在同一日界热启状态上切换动量黏性，其他物理参数仍须相同。对照必须取自相同起点、相同强迫和相同诊断时次。比较表最后一列为新方案减对照。

## 输出与验证

每个作业使用独立的`run-作业号-试验`目录，`diagnostics.jsonl`只写全局归约统计。速度转换为东、北分量后计算模长。三维动能按静态水体体积加权，表层动能按湿点面积加权。格点残差取表层中心速度减四个邻点均值后的矢量均方根，按中心面积加权，仅保留五点均湿且不跨面边的格点。同一面分块接缝利用已交换的相邻原始格点。干点速度、封闭面输运及最小总水深可用于检查岸线异常。

每15天及任务正常结束在日界轮换保存两套重启文件。每个进程保存9个独立数组及所在分块，包含3层halo。其余历史场和零计数器按`licom.ocean_step.midnight`重建。所有进程完成写盘后才原子更新`latest.json`。恢复时须保留原始`init-作业号`、54进程和3×3分块。

原版整面入口不支持当前配置。`bridge.py`将三维分块参数显式传给动量和示踪物入口。NCCL传输使用仓库的`native_halo.py`与重新编译的`liblicom_nccl.so`。额外的两个通信计划负责同面x、y分块接缝。启动前会核对各节点GPU驱动一致。可设置`TRANSPORT=jax`使用仓库自带JAX通信。

`check_seams.py`在54个逻辑CPU上比较整面与分块交换后的全部边缘和交角。`check_aux.py`分别用54逻辑CPU核对表层统计、单CPU核对午夜轮转写入和恢复。`check_step.py`使用C192真实海洋热启对比整面与3×3分片整步。短测只覆盖程序路径，长期稳定性以实际积分诊断为准。

### 异常保护

程序在每一步检查主要状态场是否有限，识别首个异常步并写入`status.json`。每次诊断额外检查最小总水深是否非正，三维或正压最大流速是否超过20m/s，海面异常绝对值是否超过20m，以及干点速度、正压干点速度或封闭面的法向速度是否超过10⁻¹⁰m/s。超过阈值时写入触发项和数值，以`guard_stop`状态停止，并保留最近一次已完成的有效重启。冷启动初速为零，边界条件要求干格和封闭面归零。海岸检查留有浮点舍入容差。瞬时最大流速阈值只用于识别极端异常。

### 接缝验证

在湿干交界处，黏性差分会读取切向相邻的交错速度。跨面同步和压强修正后，面内相邻分块保留的副本仍可能是旧值。`bridge.split_viscosity`将同一朝向的法向、切向速度成对传给相邻分块，保持面外边界值不变。

用C192真实热启动、150s和6s步长在CPU上复核。在未补充交换时，第1步最大海面高度差为8.24×10⁻⁷m，最大u分量差为1.13×10⁻⁵m/s。只同步法向C格还会留下差异。补齐C、D格后，在跨午夜测试中第1步及第3步，整面和每面3×3分块的21个状态变量逐值一致。此测试将时钟置于23:57:30，首步在日界用9个独立数组重建状态，刷新下一日强迫后再走两步。该检查不涉及GPU互连或高分辨率长期稳定性。

```bash
CHECK_MIDNIGHT=1 sbatch check_step.sh
export PYTHONPATH="$LICOM_SOURCE/src" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 LICOM_HALO_BACKEND=jax
JAX_NUM_CPU_DEVICES=54 python check_seams.py /work/mh0033/m301344/licom4_c192/duogrid_ocean_full_C192.npz
JAX_NUM_CPU_DEVICES=54 python check_aux.py
JAX_NUM_CPU_DEVICES=1 python check_aux.py
```
