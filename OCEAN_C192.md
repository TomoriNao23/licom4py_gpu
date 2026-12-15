# LICOM4 真实海洋 C192、C384 和 C768 的 JAX 移植与复跑

最近修改于 2026 年 12 月 15 日（柏林时间）。

## 海陆边界与动量黏性

[散度和涡度黏性十年配置](scripts/namelist.c192.dv_10y)沿用7500试验的热启动、地形和湿格处理。只改变动量黏性，关闭常规水平黏性并分别取散度系数1/108和涡度系数1/432。见[30天筛选结果、续算和对照方法](md/momentum_viscosity.md#c192仅保留散度和涡度黏性)。

[手工地形十年试验](scripts/namelist.c192.manual7500_10y)设置`wet_boundaries = true`，只用连通的湿格重构温盐、压力和速度，封闭面输运为零。热启动地形抬底后保留有效湿层间的速度差，恢复原来的正压平均流速。运行这个配置需要对应的手工地形文件、网格、强迫和热启动数据，路径见`[input]`。示例时段为2115年初至2125年初。原有C192、C384和C768配置保留各自的物理参数。

`am_hor`控制常规水平黏性。额外的散度黏性和涡度黏性分别由`use_div_visc`与`use_vort_visc`控制，默认均为0。正压和斜压共享两项设置。详见[黏性算法和短期验证](md/momentum_viscosity.md)。

## 代码结构与本次调整

- [入口](src/licom/main.py)和 [namelist](src/licom/readnamelist/namelist_data.py) 仍然管理试验。运行、测速脚本通过 [ocean_cli.py](scripts/ocean_cli.py) 处理共用选项。只有显式给出的参数才覆盖 namelist。直接传入数据根目录时，分辨率、时间步长与黏性缺省值由 [ocean_model.py](src/licom/ocean_model.py) 统一提供。
- [ocean_files.py](src/licom/initial/ocean_files.py) 读取六面文件，核对坐标、层厚和变量形状。[ocean.py](src/licom/initial/ocean.py) 处理冷启动、重启和逐日强迫。冷启动及外强迫使用实用盐度，重启使用模式盐度异常。重启的速度和海面高度必须同时存在。
- [ocean_step.py](src/licom/ocean_step.py) 是完整外强迫模式唯一的物理推进顺序。每步依次执行 READYT、垂混、READYC、正压、斜压、温盐和对流调整。[ocean_perf.py](src/licom/ocean_perf.py) 只负责设备放置、批次执行和定位首次异常。更新算子先后顺序时只需改动 `advance_interval`。
- [bclinic.py](src/licom/momentum/bclinic.py) 集中管理完整海洋的 RK2 动量积分。`barotropic()` 在每个正压子步累加两套高度，保留末次更新前的边速度。`baroclinic()` 完成三维压强积分、半步与整步速度更新、垂向隐式求解及深度平均流速校正。
- [initialize](src/licom/initial/ocean.py) 在积分时返回 21 个跨步字段。校验脚本额外保留初始垂向速度和各边速度等中间量，共 34 个字段。初始化和日界共用历史场重置逻辑，日界保留 `utf/vtf`。
- 一批时间步最多到下一个午夜。有限值检查通过后才提交新状态、强迫和时间。零时按 Fortran 的 `ctrl_base.next_step` 重置历史场和计数器。下一个有效步按新日期更新强迫。如果该步失败，重试仍从同一日期和同一套状态出发。
- [垂向累加](src/licom/operators/ocean_remap.py) 在 C192 双设备布局下按每组 5 层展开循环。每个设备处理 3 个面，局部带 halo 数组形状为 `(3, 30, 198, 198)`。VINTEG、READYT 的密度矩和 READYC 的水柱校正共享该策略，仍按海面至海底的顺序逐项累加。其他布局保持原循环，不增加 namelist 参数。
- [ocean_snapshot.py](src/licom/mymodule/ocean_snapshot.py) 写出原生网格诊断场，去掉三层 halo，保留单位、物理配置和来源路径。快照缺少完整的历史状态，不可直接用于续算。[ocean_reference.py](scripts/ocean_reference.py) 将分面 Fortran 流文件组装到同一坐标顺序，在线和离线比较共用一套差值计算。

小规模回归可在项目根目录执行以下命令。完整的 Fortran 交叉校验需要按下文指定源码位置。

```bash
PYTHONPATH=src:scripts:tests:. JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2 \
python -m unittest -v test_ocean_cli test_ocean_inputs test_ocean_model test_ocean_perf test_ocean_namelist
```

## 适用范围

C192 是立方球六面，每面 **192×192**，水平共 221,184 点，垂向独立设置为 30 层。每边 3 个 halo，三维内存顺序为 `(tile,z,i,j)`。当前测试的六面地形共有 155,631 个湿柱、4,183,501 个湿格。初始模式时刻 2115-01-01 00 时。所有对照用 FP64。

W92 与完整海洋共用 `src/licom/main.py` 入口。W92 延用原有调度与诊断配置。两条路径的正压速度均按 Fortran `vector_trans_barotr` 的次序进行输运重构、LMARS 速度修正、D 格迎风、C 格共边同步。三维 `vector_trans` 在 D 格迎风之前同步 C 格共边。

## 用现有 Namelist 管理真实海洋试验

W92 和真实海洋共用 `src/licom/readnamelist/` 中的 `Namelist.create()`、`LoaderMixin`、`TimeConfig`、校验器和步数计算。入口 `src/licom/main.py` 读取 `[run_params] case`，当值为 `ocean` 时调用完整海洋驱动。W92 原文件 `scripts/namelist` 保持不变。通过项目已有的 `NAMELIST` 变量选择实验文件，或用环境变量 `LICOM_NAMELIST` 指定路径。

在 DKRZ 的 `/work/mh0033/m301344/licom` 可使用原命令。C192 示例为五年热启动，C384、C768 示例均为两小时冷启动。每个 `make run` 运行一个试验。示例均设置为双卡。批处理时限应覆盖整个试验。

```bash
make status NAMELIST=scripts/namelist.c192
make run NAMELIST=scripts/namelist.c192
make run NAMELIST=scripts/namelist.c384
make run NAMELIST=scripts/namelist.c768
make benchmark NAMELIST=scripts/namelist.c192
```

`make benchmark` 在 `case = ocean` 时对 resident 和 loop 各取三组 12 步样本，输出到 `BENCHMARK_DIR/ocean.json`。单卡 CUDA C768 仅测 loop，以避免 resident 超出显存。W92 保留原有布局基准。需要临时指定步数、设备或 Fortran 对照时，可使用下面的脚本。脚本和 Make 入口读取同一份 Namelist。命令行显式值仅覆盖本次运行。

```bash
source env.sh
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONPATH=src:scripts:.
py=.venv/bin/python
cfg=scripts/namelist.c192
"$py" scripts/run_ocean.py --namelist "$cfg" --dry-run
"$py" scripts/run_ocean.py --namelist "$cfg" --steps 72 --output output/check_day1.nc
"$py" scripts/bench_ocean.py --namelist "$cfg" --devices 1 --modes resident loop --steps 12 --samples 3 --max-error 0
```

**[run_params]**  `hot` 选择热启动。斜压与温盐共用 `baroclinic_dt`，正压步长为 `barotropic_dt`，单位为秒。每次耦合的正压子步数按两者的比值计算。斜压步长须整除 7,200 s。`mode = auto` 按分辨率和卡数选择下表的执行方式，可显式指定 reference、resident 或 loop。`report_every` 为进度检查间隔步数。

**[time_params]**  起始日期为 `start_year`、`start_month` 和 `start_day`，海洋试验从零时起算。用原来的 `integration_years`、`integration_months`、`integration_days`、`integration_hours`、`integration_minutes`、`integration_seconds` 组合时长。从 2115 年元旦起的五个公历年包含 2116 闰日，共 1,826 天、131,472 步。

**[grid] 和 [gpu_mesh]**  每面边长 `nx = ny`，取 192、384 或 768，`npz = 30`、`halo = 3`。完整海洋按整面分片，`px = py = node = process = 1`。默认 `halo_backend = jax`，`pdev` 可取 1、2、3 或 6。海光 ROCm 可选 [`halo_backend = rccl`](#huan-rccl)，要求 2、3 或 6 张本地 DCU。

**[output]**  `snapshot` 相对配置文件目录解析，`{end}` 按原有日历计算的结束时刻展开。驱动仅写一个终态物理快照，已有文件受到保护。生产作业的历史量重启和中间快照由数据目录下 `continuation/annual/jobs` 的独立驱动保存。

**[input]**  `root` 可使用绝对路径、相对配置文件的路径或已定义的环境变量。其余输入相对 root 解析。逐面文件用 `{tile}` 表示 1 至 6，重启文件可用 `{date}` 表示起始日 YYYYMMDD。

| 配置项 | 实际读入 |
|---|---|
| metrics | 离线生成的 NPZ 网格几何、变换和跨面交换系数 |
| vertical | 层界面、状态方程及参考剖面 |
| grid、kmt | 六面网格文件和湿层数地形 |
| forcing | 逐月外强迫场，按日期插值 |
| restart | 仅 hot=true 时读取的六面重启场 |
| ts | 仅 hot=false 时读取的初始温盐，冷启动速度为零 |

**[physics]**  以下是两套示例实际参与计算的参数。未知参数会报错。关闭 GM 时跳过该分支的全部参数。程序在启动日志和 NetCDF 属性中只记录生效的选项。

| 配置项 | 示例值 | 调用位置和作用 |
|---|---:|---|
| am_hor | 60000 m²/s | login01 水平动量黏性，作用于 READYC 和动量 RK 阶段 |
| restoring_days | 10 天 | 温盐表面恢复，两者共用 1 / (天数 × 86400) |
| lmars2_speed | 3 m/s | 斜压 LMARS2 压力梯度耗散 |
| iso_ldd97 | true | GM 开启时的等密面斜率限制 |
| iso_bf | true | 采用 BF 厚度扩散分支 |
| ahisop | 1000 m²/s | 等密度扩散，进入横向、交叉和隐式垂向项 |
| gm_bf_scale | 2000 m²/s | BF 分支上部各层的厚度扩散尺度，最底层沿用模式初值 |

`[physics]` 中的 `isopyc_gm` 控制整个 GM90 分支。关闭后可删除上述表格最后四项。若保持 GM 开启并关闭 BF，用 `gm_constant` 替代 `gm_bf_scale`，常数分支默认 500 m²/s。两种系数互斥。热启动只列 restart，冷启动只列 ts。Canuto 垂混和对流使用本版本的实际实现，没有未连接的占位开关。默认的物理系数复现这套 login01 算例，调整参数后需为 Fortran 准备相应对照。

### 兼容的命令行用法

以下是仅使用 `--root` 时的 C192 设置。共用 60 s 正压步、1,200 s 斜压和温盐步、7,200 s 外步。正压每步 RK2，20 个正压子步组成一轮耦合，海面平均包含起点。控制器按外步的结束日期在日首更新强迫，在午夜重置计数器和历史场。

| 设置 | 初值 | 涡旋参数化 |
|---|---|---|
| 默认 | test_216 的六面 TT / SS，静止海洋 | 关闭 |
| `--hot` | case-250703_ng3 的六个 21150101 重启文件 | GM、LDD97、BF 开启 |
| `--hot --no-gm` | 同一套重启 | 关闭 GM |

### 物理版本

DKRZ 的 `licom4` 为 21db802。login01 在 `/data/yyq/data01/mls/paper01/c192/licom` 的工作树基于 199e9fb，包含本地改动。六进程参考程序在 DKRZ 用同一套 FMS 和 Intel 编译器重建，按实际工作树的源码差异构建变体。使用每面一个 MPI 进程，保留输入的水平网格和垂向层数。原算例的并行布局、历史二进制和所有长期输出没有逐一复现。

在两份源码中，水平黏性和斜压 LMARS2 波速有明确差异。给定 `AM_HOR=60000`，DKRZ 版本将水平黏性项再乘 `a_da/dtc`，C192 内区该因子约 121 万到 278 万。两组实场都在首轮正压后出现非有限速度。只切换黏性公式的热启动副本与 login01 版到正压为止的 14 个正压场内区逐点相同。后续斜压波速仍有差别。运行入口因此采用 login01 的水平黏性和 3 m/s 斜压波速。底层算子保留 DKRZ 的 `a_da/dtc` 和 `celerity/NBB` 选项，便于另作参数试验。两处 Fortran 原工程和默认 W92 namelist 均保留。

<a id="huan-rccl"></a>

## 海光 DCU 的原生 RCCL 通信

2026-12-14。使用单节点单进程，由 JAX 按整面分片。原生库在 HIP 流上分别交换三层 halo 和物理共边，跨卡数据按邻居打包，卡内数据直接复制。C192 的 2 卡和 3 卡配置已实测，6 卡仅验证了分片和路由。

在计算节点可见的 AI 区目录操作。编译和运行须使用同一个 JAX 环境，包含对应的 `jaxlib` FFI 头文件和 `netCDF4`。站点默认使用 `/opt/dtk`，其他 DTK 安装可设置 `DTK_ROOT` 并加载匹配的运行库。更新 DTK 或 JAX 后重新编译。

```bash
export LICOM_SITE=huan JAX_PLATFORMS=rocm
source ./env.sh
make native-rccl
```

使用现有 C192 热启动配置的副本。下例假设网格度量、`inputdata/` 和 `ng3/INPUT/` 都在项目根目录的 `data/` 下。将 `root` 改为实际输入根目录。用 `integration_seconds` 替换原来的五年时长，得到跨午夜的 75 步试验。输出快照路径须尚未存在。

```bash
cfg=scripts/namelist.c192.rccl
sed -e 's|^root = .*|root = ../data|' \
    -e 's/^integration_years = .*/integration_seconds = 90000/' \
    -e 's/^halo_backend = .*/halo_backend = rccl/' \
    -e 's/^pdev = .*/pdev = 2/' \
    -e 's|^snapshot = .*|snapshot = ../output/C192_rccl_{end}.nc|' \
    scripts/namelist.c192 > "$cfg"
make status NAMELIST="$cfg"
make run NAMELIST="$cfg"
```

应在日志中看到 `Halo transport: rccl (native HIP, ...)`，退出前的 `RCCL groups` 会列出各卡成功提交的跨卡通信组数之和。完整积分中 `halo` 与 `boundary` 均应大于零。缺少动态库、平台不符或环境变量 `LICOM_HALO_BACKEND` 与 namelist 冲突时程序会报错。做对照时保持其余参数不变，使用 `halo_backend = jax` 并另选输出路径。

在 DTK 25.04.4、JAX 0.4.34、RCCL 2.22.3 的海光节点上，使用 C192 真实地形、2115 年热启动、外强迫和 GM90 进行两轮交叉测试。每轮在同一节点先后运行两个后端，第二轮交换启动顺序。2 卡和 3 卡的 8 次积分在第 1、6、72 和 75 步的 21 个状态量及 9 个强迫量逐位一致。末时刻回读的 7 个物理场也一致。这些验证只覆盖 25 个模式小时。

## 输入和参考数据

DKRZ 代码在 `/work/mh0033/m301344/licom`。数据根目录为 `/work/mh0033/m301344/licom4_c192`，与源码分开。使用者在该目录可检查以下文件。

- `inputdata/` 内含垂向网格、六面 supergrid、kmt、逐月强迫、温盐初值共 25 个文件。来源为 login01 的 `/data/yyq/Cube_Ocean/inputdata`。
- `ng3/` 内含热启动配置、六个重启和六个网格诊断文件。两组分别有 `SHA256SUMS`。冷启动配置另存于 `cold/input.nml`。
- `duogrid_ocean_full_C192.npz` 提供来自同版 Fortran 的面度量、A/B/C/D 格系数、边带与角点插值表。没有覆盖 `field/duogrid_C192.npz`。实际读入还验证六面 NetCDF supergrid 与 A 格中心坐标。
- `refbuild/README.md` 说明逐场参考程序。首步用 `login01_run`、`login01_hot`、`login01_hot_nogm`。第 6 步用 `six_run`、`six_hot`、`six_hot_nogm`。第 72 步用 `day72_hot`。早期临时目录 `daily_hot` 的可执行文件与两小时版本相同，不能用作日对照。
- `before/` 保存被修改的既有 JAX 文件。代码和测试未提交 Git。没有把重启和参考计算的二进制写进代码库。

## 启动命令

以下命令在已分配的 DKRZ 计算节点上执行。CPU 设置 `JAX_PLATFORMS=cpu`。使用 NVIDIA GPU 时设成 `cuda`，按实际分配指定 `--devices 1` 或 `--devices 2`。当前采用单进程 JAX 整面分片，设备数必须为 6 的约数。硬件不足时会报错。

```bash
cd /work/mh0033/m301344/licom
root=/work/mh0033/m301344/licom4_c192
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
(cd "$root/inputdata" && sha256sum -c SHA256SUMS)
(cd "$root/ng3" && sha256sum -c SHA256SUMS)
"$py" scripts/run_ocean.py --root "$root" --steps 6 --compare "$root/refbuild/six_run"
"$py" scripts/run_ocean.py --root "$root" --steps 6 --hot --no-gm --compare "$root/refbuild/six_hot_nogm"
"$py" scripts/run_ocean.py --root "$root" --steps 6 --hot --compare "$root/refbuild/six_hot"
```

`--steps` 以 1,200 s 为单位。用 `--output` 可写一个无 halo 的原生格点 NetCDF 快照，路径已存在时程序拒绝覆盖。速度为立方球基底，实际盐度在湿点按 `35 + 1000*s` 恢复。快照含模式时刻、kmt、坐标、层中深度、海面高度、正压与三维流速及温盐。它用于对照，未包含全部续算历史变量。

```bash
export JAX_PLATFORMS=cuda
"$py" scripts/run_ocean.py --root "$root" --hot --steps 72 --compare "$root/refbuild/day72_hot" --output "$root/check_${SLURM_JOB_ID}.nc"
"$py" scripts/compare_ocean_snapshot.py "$root/ocean_v2_ng3_21150102T0000.nc" "$root/refbuild/day72_hot"
```

如需由参考流文件重建独立的 NPZ，使用 `"$py" scripts/ocean_reference.py "$root/refbuild/login01_hot" "$root/grid_rebuilt.npz"`。网格转换只需在预处理时做一次。

## 逐场检查

```bash
export JAX_PLATFORMS=cpu
args=(--inputdata "$root/inputdata" --grid "$root/duogrid_ocean_full_C192.npz" --physics login01)
hot=(--reference "$root/refbuild/login01_hot" --restart "$root/ng3/INPUT/21150101.000000.licom_res.tile{tile}.nc" --gm)
"$py" scripts/check_ocean.py "${args[@]}" --reference "$root/refbuild/login01_run" --through inputs
"$py" scripts/check_ocean.py "${args[@]}" "${hot[@]}" --through inputs
XLA_FLAGS=--xla_cpu_max_isa=AVX "$py" scripts/check_ocean.py "${args[@]}" "${hot[@]}" --through convection
```

最后一条是严格诊断，逐点判据为 `|J−F| ≤ 1e−11 + 1e−11 |F|`。温度与压力幂计算采用补偿乘法，月强迫插值先计算月长的倒数。首步 CPU AVX 和 A100 双精度对照均已通过，冷热启动各 8,574,590 个温盐垂混系数的超限计数均为零。加 `--replay-mixing` 会临时换用 Fortran 的系数，帮助定位后续误差。正常积分始终由 JAX 计算系数。

按 Fortran 实际写入范围比较。顶底边界应力只查湿柱，akmt 与 akt 只查 `k < kmt` 的界面。Fortran 未定义的工作数组位置在 JAX 中明确清零。保留了原源码 `boundary_y=25` 分支对 `i−3` 的判断。等密面初始化将总深累加量显式从零开始。对单层格点的 k−1 访问采用表层延拓。三维体积场的诊断最大差按全体内区格点计算，湿点 RMS 不作面积或体积加权，盐度差统一还原到实用盐度单位。

## 单元测试与原 Fortran 算子对照

```bash
module load gcc/11.2.0-gcc-11.2.0
export JAX_NUM_CPU_DEVICES=9 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export LICOM4_SRC=/work/mh0033/m301344/licom4/src/LICOM
export LICOM4_READYC_SOURCE=$LICOM4_SRC/momentum/readyc.F90
export LICOM4_LOGIN01_HMIX=$root/refbuild/login01_src/LICOM/momentum/hmix_momentum.F90
export LICOM4_INVTRI_SOURCE=$LICOM4_SRC/operators/invtri.F90
export LICOM4_OCN_BASE=$LICOM4_SRC/ocn/ocn_base.F90
export LICOM4_EXTEND_SOURCE=$LICOM4_SRC/duogrid/duogrid_extend_var.F90
export LICOM4_REMAP_SOURCE=$LICOM4_SRC/operators/remap.F90
export LICOM4_ISOPYC_SOURCE=$LICOM4_SRC/isopyc/isopyc_base.F90
"$py" -m unittest discover -s tests -v
```

部分算子测试在临时目录编译原始数值过程，将 FMS 调用替换为匹配的测试回调。六面真实场对照使用完整 FMS。两种检查分别覆盖局部算法和实际通信。

## C384、C768 与加速运行

C768 每面 768×768，六面共 3,538,944 个水平格点、2,499,679 个湿柱，使用独立 30 层。网格、地形、初始温盐和外强迫来自 Huan 的原生 C768 文件。配置使用冷启动、GM90、斜压和温盐步长 300 s、正压步长 15 s。一个 7,200 s 外步共 24 次更新。水平动量黏性 `am_hor` 暂取 15,000 m²/s，按 C384 的 60,000 m²/s 随水平格距平方缩放。此值用于 CPU 和 GPU 对照，尚未做长期物理标定。

C384 用六个 384×384 面，30 层，地形、温盐初值、强迫和网格均取自原生 C384 文件。共有 623,498 个湿柱。默认冷启动、GM90 开启，步长 600 s 和 30 s。C192 与 C384 的外步均为 7,200 s。支持显式传入 `--am-hor`、`--restoring-days`、`--dtc`、`--dtb`。这些参数需与对照试验一致。热启动默认日期仍为 2115 年 1 月 1 日，C384 需要显式提供六个重启文件的路径模板。

```bash
scale=/work/mh0033/m301344/licom4_scale/C384
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONPATH=src:scripts:.
"$py" scripts/run_ocean.py --root "$scale" --resolution 384 --devices 2 --gm \
    --steps 12 --mode resident --report-every 12 --compare "$scale/step12" --max-error 1e-7
"$py" scripts/run_ocean.py --root "$root" --hot --gm --mode loop --steps 72 --report-every 72 \
    --compare "$root/refbuild/day72_hot"
"$py" scripts/bench_ocean.py --root "$root" --hot --gm --modes reference resident loop \
    --devices 1 --steps 24 --samples 3 --max-error 0
```

`--mode reference` 为原始逐步调度。`resident` 使网格和垂向系数常驻设备，按批次取回逐步有限值检查结果。`loop` 还把时间循环编译到设备上。两条路径均在午夜自动分段、刷新强迫、重置历史，失败时报告最早异常步。用 `--report-every` 指定进度输出及同步间隔。常规快照只含物理场，不含全套历史量。连续积分和整日检查点工具见数据目录下 `continuation/annual/jobs`。

### 默认调度和设备

在原来配置文件里修改 `[gpu_mesh]` 下的 `pdev`，保留 `[run_params]` 下的 `mode = auto`。驱动按下表运行，不在启动时重新测速。表中选择来自 A100 SXM4 80 GB 的全模式实测。重跑第一日或两小时对照时请用尚不存在的输出文件。

| 配置 | 1 卡 | 2 卡 | 3 卡 |
|---|---|---|---|
| scripts/namelist.c192 | loop | resident | loop |
| scripts/namelist.c384 | loop | resident | resident |
| scripts/namelist.c768 | loop | resident | loop |

六个面按整面均分，每卡持有 6、3 或 2 个面。六卡布局未在 Levante 单节点验证，默认沿用 resident。C384 三卡两条路径速度接近。更换设备或编译环境时可以直接指定运行方式。临时检查三卡的实际参数可执行 `python scripts/run_ocean.py --namelist scripts/namelist.c768 --devices 3 --dry-run`，需先按上文设置环境。

CUDA 完整海洋的 Make 入口采用 JAX 默认显存分配器。C768 在 Levante GPU 分区默认申请 80 GB A100 并使用 0.94 的显存比例，保留用户显式指定的设备约束和显存参数。单卡 C768 的 resident 在默认分配器下出现过显存不足，建议选 loop。直接执行 Python 脚本时请在未设置旧版比例变量的环境中设置 `XLA_CLIENT_MEM_FRACTION=0.94`。W92 延用原有显存设置。

## 尚未覆盖

当前入口使用现有 Namelist、逐月离线气候强迫、30 层和 RK2。真实海洋入口尚未接通多节点 MPI/NCCL、实时耦合输入或异步三维日月输出。短期对照不能推断多年稳定性。

## GM90 与进程分块

同一套 Fortran 在面内分块时会漏掉面边与分块线交点的第一层标量 halo 和相应的超网格投影。修复见 [LICOM4 c1b1024](https://github.com/TomoriNao23/licom4/commit/c1b1024ccd66fa65af153a28e9d319ccc1999844)。GitHub 分支的 C192 首步测试覆盖 6、24、54 和 216 个 MPI 进程。上述六进程参考的关键输出在修复前后逐字节相同。

JAX 的 `ext_scalar` 在面内分片且传递海洋角点或海陆掩膜时，将已插值的面边条带转给同面的相邻分片。整面分片、现有 W92 均跳过此项。设置 `JAX_NUM_CPU_DEVICES=54` 可对两种面内划分额外执行六面通信测试。真实海洋入口 `OceanModel` 仍按整面分片。MPI 和合成 JAX 分块试验各有独立的比较基准。

首步严格检查通过后，日积分仍有局地差异。按 login01 物理自由积分 72 步，单张 A100 相对六进程 Fortran 的温度湿点 RMS 为 1.92405×10⁻⁵ °C，局部峰值为 0.01551 °C。第三日 RMS 为 3.45764×10⁻⁴ °C。纯 Fortran 初温加一个浮点间隔的第三日 RMS 为 5.08464×10⁻⁴ °C。原始对流与分块诊断保存在数据目录下 `VALIDATION.md`，更新的精度与加速结果见 `continuation/RESULTS.md`。

[同面矢量交换修复 7091d26](https://github.com/TomoriNao23/licom4/commit/7091d2646943b314c7f50fb35a8126dc943ab82c) 在 Fortran 初始化时通过一次 FMS 交换保存来源网格的变换矩阵。动态交换只传两个速度分量，只有跨面时才旋转。JAX 的面内分片测试对同面分量采用原值复制。真实海洋入口不需要面内拆分。

在 DKRZ 做最终回归时，若要编译修复后的 Fortran 边界例程与 JAX 比较，可在单元测试命令前执行以下设置。54 个逻辑 CPU 设备用于测试分片语义。

```bash
export LICOM4_EXTEND_SOURCE=$root/refbuild/rankdiag/cached/src/LICOM/duogrid/duogrid_extend_var.F90
export JAX_NUM_CPU_DEVICES=54
```
