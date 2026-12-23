## Licom JAX Version移植说明

<span style="font-family: 'Caveat', cursive; font-size: 20px;">
  Chtholly 2026.8.16
</span>

#### C768 拉伸网格全面回退试验

[3.75 km 试验及续算说明](experiments/str500_dv200/README.md)涵盖历史海岸处理、RK3、散度和涡度黏性各 0.005，以及三卡到 24 卡的重启转换。普通海洋配置默认关闭 `full_rollback`。

#### 2026.12.15 海陆边界与动量黏性

[C1536真实海洋54卡试验](experiments/c1536/README.md)使用每面3×3分块，补齐沿岸黏性所需的C、D格速度交换，支持逐日强迫、轮换重启和同初值的两组黏性对比。需要重新编译NCCL传输库。

新增[C192十年对照试验](md/momentum_viscosity.md#c192仅保留散度和涡度黏性)。[新配置](scripts/namelist.c192.dv_10y)将常规水平黏性设为0，散度、涡度系数分别取1/108和1/432。配套脚本支持每日诊断、断点续算和三组同日快照比较。

W92和真实海洋均支持在`[physics]`中独立设置`use_div_visc`与`use_vort_visc`，默认均为0。首次在W92启用前需检查网格是否包含B点坐标。见[配置、离散方法与对照试验](md/momentum_viscosity.md)及[C192海陆边界说明](OCEAN_C192.md)。

#### 1.文件结构
```mermaid
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart TB
    P["LICOM.JAX"]

    P --> SRC["src<br/>代码"]
    P --> N["scripts/namelist<br/>模式运行参数"]
    P --> M["Makefile<br/>模式运行控制脚本"]

    SRC --> D["duogrid_c<br/>fortran生成网格动态库"]
    SRC --> I["initial_field<br/>python序列化网格"]
    SRC --> L["licom<br/>JAX 模式代码"]
```

##### (1) ```src/duogrid_c``` 生成网格参数的动态运行库
  (a) 使用fortran生成网格  
  (b) 将生成网格绑定c接口供python外部调用  
  (c) 通过cmake编译成动态链接库如lib/libduogrid_coordinate.dylib  

##### (2) ```src/initial_field``` python调用c动态库读取网格参数后进行序列化
  (a) 给定分辨率,python调用lib/libduogrid_coordinate.dylib,生成网格参数的numpy数组  
  (b) 将生成的numpy数组序列化为例如field/duogrid_C96.npz,对于对于每个需要使用指定分辨率的生成网格参数文件  

##### (3) ```src/licom``` jax模式代码

##### (4) ```scripts/namelist``` 模式运行参数

##### (5) ```Makefile``` 模式运行控制脚本




#### 2. 积分入口与状态管理

[main.py](src/licom/main.py) 读取一次 namelist，再按 `case` 选择积分路径。两条路径使用同一套 [namelist 读取与校验](src/licom/readnamelist/) 和 [立方球通信](src/licom/kernel/communication.py)。

| Case | State definition | Driver | Momentum |
| --- | --- | --- | --- |
| `w92case2` | [initialize_w92](src/licom/initial/w92_field.py) | [Schedule](src/licom/mymodule/schedule.py) | [barotr.py](src/licom/momentum/barotr.py) · RK2 / RK3 |
| `ocean` | [initialize](src/licom/initial/ocean.py) | [advance_interval](src/licom/ocean_step.py) | [bclinic.py](src/licom/momentum/bclinic.py) · RK2 |

两条路径都用 `model.state` 和 `model.grid` 按名称访问状态与网格。W92 的 [barotropic_state](src/licom/datatype/momentum_data.py) 分配二维场，输出变量从当前状态中选择。RK2 与 RK3 共用 [单阶段物理计算](src/licom/momentum/barotr_pure.py)。从 Python 运行 W92 时，先创建 `run = Initial(cfg)`，调用 `run.schedule.run()` 后从 `run.momentum.state["h0"]` 读取海面高度。

完整海洋的正压子循环和斜压更新分别调用 `barotropic`、`baroclinic`。初始化时选定跨步保留的字段，每步返回同一结构。真实地形、外强迫、GM90 和温盐积分的运行与检验见 [完整海洋说明](OCEAN_C192.md)。

#### 3. 立方球网格通信

[设备分片和通信](md/SPMD_JIT_Architecture.md) 说明两条路径的 `shard_map` 边界。以下面内切分选项用于 W92。完整海洋按整面切分。

`src/licom/kernel/face_routes.py` 在配置阶段生成跨面的设备配对和边带索引，`communication.py` 执行交换，`cube.py` 完成旋转、插值及物理面角点处理。C 网格棱线平均只传一行有效值。标量与速度的 halo 使用三层边带，速度的两个分量一起发送。

双卡各持三个完整面时，每张卡直接读取同卡边，一次交换发给另一张卡的六条边。这种布局下，每个完整面的四条 halo 边带分别插值，连同角区一次拼回整面。四卡按 `(pdev, px, py) = (1, 2, 2)` 切分时，每张卡在六个面上各持一个象限。程序在配置阶段求出边带和角区的来源及方向，运行时用一次 `lax.all_to_all` 把边带和所需的角区直接送给目标设备。立方体物理顶点按原来的插值规则处理。

其余 `2×2` 切分和九卡 `(1, 3, 3)` 先合并收集跨面边带。每个面沿两个方向至少分三块且总卡数超过九张时，按相邻设备分批交换跨面边带。这些布局随后沿东西、南北依次传边带，并在第二次交换中传播角区。




#### 4. W92 积分与异步输出

##### 模型的架构设计主要分为三部分:(1)初始化阶段与(2)时间积分阶段 (3)异步I/O

(1)初始化阶段主要完成数据结构与通信算法的构建.首先是数据结构初始化,系统将所有GPU硬件资源逻辑化,组织为(ptile, px, py)的三维网格拓扑结构.接着Host读取全局网格参数与初始物理场,并通过JAX的Sharding分片机制,根据各变量的数据维度特征,将其分片并驻留至拓扑中对应的GPU显存中.其次是通信算法初始化,系统通过预先定义立方球网格中的面间与面内两类拓扑规则,预构建每张GPU局地Halo区的边界交换通信路由表  
(2) 正压积分由 `shard_map` 和 JIT 编译。调度器根据取样、诊断和积分终点选择固定长度的 RK 子步循环。各段长度相同时，整个循环的次数在编译时确定。长度不同时，整块子步仍使用固定循环，仅按需要传入块数或尾步数。一次运行中，每个进程复用同一个积分可执行程序。

(3) 到达取样步后，主线程对所需变量的本地分片调用 `copy_to_host_async()`，随后可以提交下一段积分。CPU 工作线程等待数据就绪，去除每个子块自己的 halo，计算诊断和平均值。每个进程最多保留两批待处理快照，队列满时等待最早一批完成。多进程运行时，各进程通过单独的主机 TCP 连接向进程 0 汇总诊断统计量和已完成的输出场。NetCDF 文件由进程 0 的一个后台线程按时间顺序写入。`[async_io]` 的 `async_threads` 控制每个进程的后台线程数。

##### 核心部分GPU多卡划分和通信的实现位于src/licom/kernel


#### 5.运行

##### (1)获取代码
```bash
git clone git@github.com:TomoriNao23/licom4py_gpu.git
```

##### (2)安装依赖 cmake, makefile, python, jax. Nvidia平台参考
```bash
sudo apt update
sudo apt install python3.10-venv cmake makefile -y

python3 -m venv jax_env

source jax_env/bin/activate

pip install -U pip

pip install -U "jax[cuda12]” -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

#####  (3)编译动态库
```bash
cd ./src/duogrid_c
mkdir build
cd build
cmake ..
make -j4
```

#####  (4)根据scripts/namelist序列化网格参数并运行模式
```bash
#进入根目录
make field
make
```

#### DKRZ 和 Huan 的 Slurm 运行配置

在项目根目录运行。`env.sh` 负责选择站点并加载运行环境，Makefile 集中设置分区、账户和资源申请。登录节点执行 `make run` 会提交作业，已有 allocation 中执行同一条命令会启动 `srun`。默认 JAX 与可选 NCCL、RCCL 后端使用 `--mpi=none`，GPU-aware MPI 后端使用 `--mpi=pmix_v3`。多进程通过 `jax.distributed.initialize` 建立通信。在 DKRZ，Makefile 为每个多进程 Slurm 步骤预留协调器端口。随项目提供的 `scripts/namelist` 默认在单节点用一个进程运行 C1536，使用一张卡。运行其他布局时用 `make run NAMELIST=路径` 选择配置。

| 站点 | 加速器环境 | GPU 分区 / GRES | CPU 模拟分区 |
|---|---|---|---|
| `dkrz`（Levante） | 项目 `.venv`、JAX CUDA | `gpu` / `gpu`，默认账户 `mh0033_gpu` | `compute`，默认账户 `mh0033` |
| `huan`（海光） | GCC 13.1.0、`/opt/dtk/env.sh`、`~/jax_041` | `aidcu` / `dcu` | `cpu_parallel` |

站点自动识别，也可以在 source 或 make 前设置 `export LICOM_SITE=dkrz` 或 `export LICOM_SITE=huan`。`make status` 显示当前配置。交互使用项目 Python 时，执行 `source ./env.sh`。覆盖分区、卡型或每进程 CPU 数可分别设置 `LICOM_PARTITION`、`LICOM_GPU_TYPE`、`LICOM_CPUS_PER_TASK`。

`scripts/namelist` 的 `[gpu_mesh]` 中，`node` 表示物理节点数，`process` 表示所有节点的进程总数，`pdev × px × py` 表示使用的设备总数。节点间平均分配进程，每个进程管理相同数量的设备。网格生成器用 `nx` 构造正方形面，因此要求 `nx = ny`。跨面旋转连接要求 `px = py`，每个面的边长须能被分块数整除。六个面在 `pdev` 个设备组间均分，可取 `pdev = 1、2、3、6`。

| 运行布局 | node | process | pdev | px | py |
|---|---:|---:|---:|---:|---:|
| 1 个进程管理 2 张卡 | 1 | 1 | 2 | 1 | 1 |
| 2 个进程各管理 1 张卡 | 1 | 2 | 2 | 1 | 1 |
| 1 个进程管理 4 张卡 | 1 | 1 | 1 | 2 | 2 |
| 4 个进程各管理 1 张卡 | 1 | 4 | 1 | 2 | 2 |
| 2 个节点各用 1 个进程、1 张卡 | 2 | 2 | 2 | 1 | 1 |
| 2 个节点各用 4 个进程、4 张卡 | 2 | 8 | 2 | 2 | 2 |
| 2 个节点各用 3 张卡，每张卡独占一个完整的面 | 2 | 6 | 6 | 1 | 1 |
| 8 个节点各用 4 张卡，每张卡负责三个面的子块 | 8 | 32 | 2 | 4 | 4 |

`make run NAMELIST=路径` 运行模式，`make simulation NAMELIST=路径` 在 CPU 上按同一布局验证多进程。已有的网格文件保存在 `field/duogrid_C<分辨率>.npz`。

##### NetCDF 输出与诊断

在 `scripts/namelist` 的 `[output]` 段选择变量和输出频率。下面的配置保存海面高度与正压流速的月平均、月末瞬时场、年平均和年末瞬时场。

```ini
[output]
experiment = w92
monthly_output = mean, slice
yearly_output = mean, slice
last_status =
variable = h0, ub, vb
```

| 参数 | 可选值 | 含义 |
|---|---|---|
| `monthly_output` | `mean`、`slice`、`day`、空 | `mean` 保存月平均，`slice` 保存每个月末的瞬时场，`day` 保存日平均。兼容旧写法 `month`（月平均） |
| `yearly_output` | `mean`、`slice`、空 | `mean` 保存年平均，`slice` 保存每个年末的瞬时场。也可用 `year` 表示年平均 |
| `last_status` | `day`、`month`、`slice`、空 | 最近一个完整日或月的平均场，或最后一个积分步末的瞬时场 |
| `experiment` | 试验名称、空 | 将名称写入文件名和 NetCDF 全局属性 |
| `variable` | 逗号或空格分隔的状态变量名 | 从 W92 的 `momentum.state` 选择，例如 `h0, ub, vb`。留空关闭 NetCDF 输出 |

月、年两个选项各自独立，支持用逗号或空格选择多项，留空即关闭该频率。参数名也可写作 `monthly output`、`yearly output` 和 `last status`。省略整个输出段时只做原有诊断。只选最后一天或最后一月的平均时，仅在该完整日或月采集小时样本。

每个日平均用该日 01:00 至次日 00:00 的 24 个整点。对每个整点，选择距离最近的正压子步末状态。恰好等距时取较早的已积分子步。各日等权组成月平均和年平均，闰年的年平均包含 366 个日平均。只输出完整日历周期的平均。

月末和年末的瞬时场取截至下月或下年首日 00:00、该周期内最后一个已积分的正压子步。即使从月中或年中起算，只要积分到达相应边界且期间内有子步末状态，也会写出瞬时场。单选瞬时场时仅在相应子步取样。同一子步用于多个产品时共用一次设备到主机拷贝。`last_status = slice` 单独保存整次积分的最终状态。

上例生成项目根目录下的 `output/licom_output_w92.nc`。省略或留空 `experiment` 时，文件名为 `output/licom_output.nc`。程序按需创建 `output/`，从其他目录启动也写入此处。可用环境变量 `LICOM_OUTPUT_FILE` 为不同试验指定独立路径，例如 `LICOM_OUTPUT_FILE=output/w92.nc make run NAMELIST=scripts/namelist`。进程 0 先将完成的记录写到同目录的临时文件，所有进程完成后再将其更名为目标文件。

NetCDF4 按配置创建组。月平均和月末瞬时场分别保存在 `monthly` 和 `monthly_slice`，年平均和年末瞬时场分别保存在 `yearly` 和 `yearly_slice`。其他产品使用 `daily`、`last_day`、`last_month`、`last_slice`。每个变量按 `(time, tile, i, j)` 排列，保留六个立方球面的原始方向。平均组的 `time_bounds` 给出完整日历区间，`sample_count` 给出计入的小时样本数。月末和年末瞬时组的 `time` 是实际正压子步时间，`period_end` 是对应的日历边界，`sample_count` 为 1。网格坐标来自 `field/duogrid_C<分辨率>.npz`。

##### 六个立方球面插值到全球经纬网格

`postprocess/regrid.py` 读取模型输出中的所有时间记录和所选变量。下面的命令用 4 个 CPU 核处理上例的试验，生成 `output/licom_output_w92_latlon.nc`。通过 `-o 路径` 可另选输出文件名。

```bash
.venv/bin/python postprocess/regrid.py output/licom_output_w92.nc --workers 4
```

脚本使用 `login01:/data/yyq/data01/mls/test_analysis/c192_merge_posh.csh` 指定的 FRE `conserve_order1` 标量插值。每个目标格的值按与源格的重叠面积加权平均，缺测源格从面积和中剔除。权重文件包含经纬度中心和边界，需要[单独准备](postprocess/weights/README.md)，放在 `postprocess/weights/` 或通过 `--weights` 指定。脚本根据六个面的边长选择下表对应的权重。速度分量沿用参考脚本的标量处理，输出的 `ub`、`vb` 仍表示模式原来的局地分量。

| 原网格 | 全球经度数 × 纬度数 |
|---|---|
| C48 | 144 × 72 |
| C96 | 360 × 180 |
| C192 | 720 × 360 |
| C384 | 1536 × 768 |

C192 的格点中心为东经 0.25° 至 359.75°、纬度 −89.75° 至 89.75°，间隔均为 0.5°。输出沿用原文件的试验名、时间组和平均区间，水平维度为 `(grid_yt, grid_xt)`。计算按目标纬度带并行，单个变量的一个时刻也能使用多个 CPU 核。Slurm 作业可用 `--cpus-per-task=4` 申请核数。省略 `--workers` 时，脚本按作业的 CPU 配额和实际可用核数选择线程数。

##### 单节点多卡的长短积分计时

在基础 namelist 中选定单节点、至少两张卡的网格。以下命令对两种进程布局分别执行两次独立积分。短、长积分从相同初始场起步。每个进程布局独立计算 `(T长 − T短) / (长天数 − 短天数)`，单位是秒/模拟日。默认短跑 1 天、长跑 2 天。

```bash
make benchmark NAMELIST=scripts/namelist SHORT_DAYS=1 LONG_DAYS=2
```

DKRZ 的 C1536 四进程初始化需要为同节点上的多个进程预留主机内存。可在上述命令前加 `SBATCH_MEM_PER_NODE=100G`，并传入 `LICOM_CPUS_PER_TASK=8`。

一次资源分配内复用同一组卡，两种布局分到相同数量的 CPU 核。每种布局先做一次不计时的单正压步预运行，用于预读运行环境。随后四次正式积分均启动全新的进程，并关闭持久编译缓存。每次计时前预读同一网格。长、短积分使用相同块长，取两者斜压步数的最大公约数，只做初末诊断，关闭 NetCDF 输出。两段积分都包含首次 JIT，作差抵消相近的启动和编译开销。独立运行之间仍可能有波动。每段积分时长需要是斜压步长的整数倍，斜压步长需要是正压步长的整数倍。

默认结果目录是 `logs/benchmark-<作业号>/`，也可设置 `BENCHMARK_DIR` 为新的输出目录。目录中分别保留预运行和正式运行的 namelist、日志，以及 `result.json`。`wall_s` 包含模式启动、初始化、积分、诊断及进程退出，计时从当前 allocation 中调用 `make run` 到全部进程结束。`schedule_s` 对应原程序打印的 `Schedule.run time`。`long_minus_short` 给出两种计时各自的差值，`wall_speedup` 等于单进程的整次耗时差除以多进程的整次耗时差。写出结果前，程序按相同模拟时刻比较两种布局下 `h0`、`ub` 和 `vb` 的最大值、最小值和均值。

#### 在 namelist 中选择 halo 通信

默认通信后端为 `jax`。真实海洋试验（`case = ocean`）可在海光 DCU 上用 `make native-rccl` 编译原生邻居通信，并在原有 `[gpu_mesh]` 中选择 `halo_backend = rccl`。参见[海光 RCCL 编译与真实海洋短测](OCEAN_C192.md#huan-rccl)。

W92 试验支持 `jax`、`mpi` 或 `nccl`。下面的设置在 DKRZ 一个节点上启动四个进程，每个进程绑定一张 GPU。

```ini
[gpu_mesh]
node = 1
process = 4
pdev = 1
px = 2
py = 2
halo_backend = mpi
```

在项目目录中编译所选 CUDA 后端一次，随后使用同一个运行入口。将上例的 `node` 改为 2 会在两个节点上各启动两个进程。 DKRZ 的 `gpu` 分区同时提供 40 GB 与 80 GB A100。跨节点默认由 Slurm 挑选同一种型号，以满足 JAX 对节点拓扑的一致性要求。

```bash
make native-mpi
make run NAMELIST=scripts/namelist
```

| Backend | Platform and layout | Halo exchange |
|---|---|---|
| `jax` | Huan DCU, DKRZ NVIDIA GPU or CPU, supported layouts | JAX collectives, including one process driving multiple devices |
| `rccl` | Huan DCU, ocean only, one process, 2/3/6 DCUs | HIP stream, packed neighbor transfers for halos and shared edges |
| `mpi` | W92 on DKRZ NVIDIA GPUs, one per process, `px=py`, `pdev=1/2/3/6` | GPU-aware MPI with edge and corner neighbors |
| `nccl` | W92 on DKRZ NVIDIA GPUs, one process per GPU or multiple GPUs per process | Grouped NCCL sends and receives on CUDA streams. Single-node `(pdev, px, py) = (1, 2, 2)` uses dedicated collectives. Build with `make native-nccl`. |

MPI 在初始化时从立方球拓扑生成两份邻接表。完整 halo 按接收块的方向打包四边和有效对角，物理立方体顶点沿用模型的原值。C-grid 通量同步只打包物理面接缝。每次交换先挂出各邻居的 `MPI_Irecv`，再向每个有数据的远端进程提交一个 `MPI_Isend`，最后用 `MPI_Waitall` 等待完成。同一进程内的块通过 GPU 设备内复制交换数据。NCCL 的邻居路径复用相同的几何打包方案，以设备 ordinal 缓存各 GPU 的收发表，且在本卡复制本地块。节点间 JAX 初始化由 Slurm 和 `jax.distributed.initialize` 完成。

DKRZ 的 `env.sh` 为 MPI 加载 `openmpi/4.1.8-nvhpc-25.3` 和配套的 UCX。MPI 启动时检查线程级别、CUDA 支持和进程顺序，直接收发 GPU 缓冲区。NCCL 版编译使用项目 Python 环境的 CUDA 12 和 NCCL 头文件，`ncclAlltoAll` 需要 NCCL 2.28.3 或更新版本。W92 可在 `make run` 命令上用 `LICOM_HALO_BACKEND` 覆盖 namelist。真实海洋试验要求两者一致。


DKRZ 的 MPI 使用同一个 GPU-aware 点对点插件。单节点多进程时，启动环境默认设置 `UCX_TLS=self,sm,cuda`，使节点内 GPU 消息可以直接通过 CUDA IPC 交换。两个 A100 进程间 36–216 KiB 的消息曾被 UCX 自动路由至 InfiniBand 网卡。单节点单进程保留原始传输设置。

跨节点时，八节点 32 卡（每节点四卡）设置 `UCX_RNDV_THRESH=1M`，其余多节点布局使用 `intra:auto,inter:1M`。节点间仍可使用 InfiniBand。显式设置的 `UCX_TLS` 和 `UCX_RNDV_THRESH` 优先于站点默认。
