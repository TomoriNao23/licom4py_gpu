## Licom JAX Version移植说明

<span style="font-family: 'Caveat', cursive; font-size: 20px;">
  Chtholly 2026.8.16
</span>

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




#### 2.移植步骤(以正压为例)

##### step 1.参考src/licom/datatype/momentum_data.py,为MomentumData类定义GPU数组

##### step 2.参考src/licom/momentum/barotr_pure.py,将正压计算改写成jax纯函数

##### step 3.参考src/licom/momentum/barotr.py, 参考函数_barotr_rk2_core,使用上一部分定义的纯函数,将正压积分过程抽象为 _function(state, consts, *python_variable)
  (1) state 为正压积分中需要更新的定义在GPU上的jax数组(tensor)字段,例如u, h0  
  (2) consts 为正压积分中无需更新,只被引用的GPU上的jax数组(tensor)字段,例如rdx,rdy  
  (3) *python_variable 为正压积分中使用的python端参数变量列表,例如dtb,nbb

##### step 4.src/licom/mymodule/schedule.py 执行侧完善
  (1) 为STATE_KEYS,CONST_SOURCES 补充完整字段  
  (2) schedule_core函数添加JIT块内部调用的所有过程的纯函数  
  (3) configure函数中使用src/licom/kernel/spmd.py的autopack函数将momentum的指针打包  
  (4) configure函数中使用src/licom/kernel/spmd.py的make_spmd_jit函数编译  




#### 3.TODO

##### (1) 目前完成了正压的移植和W92case2测试,后续需要移植redayc, readyt, bclinc, tracter, (isopyc, vmix)

##### (2) 功能性缺少netcdf结果输出,添加参考src/licom/mymodule/diag.py,该部分按照异步多线程交由host侧处理

##### (3) 立方球网格通信

`src/licom/kernel/face_routes.py` 在配置阶段生成跨面的设备配对和边带索引，`communication.py` 执行交换，`cube.py` 完成旋转、插值及物理面角点处理。C 网格棱线平均只传一行有效值。标量与速度的 halo 使用三层边带，速度的两个分量一起发送。

双卡各持三个完整面时，每张卡直接读取同卡边，一次交换发给另一张卡的六条边。这种布局下，每个完整面的四条 halo 边带分别插值，连同角区一次拼回整面。四卡按 `(pdev, px, py) = (1, 2, 2)` 切分时，每张卡在六个面上各持一个象限。程序在配置阶段求出边带和角区的来源及方向，运行时用一次 `lax.all_to_all` 把边带和所需的角区直接送给目标设备。立方体物理顶点按原来的插值规则处理。

其余 `2×2` 切分和九卡 `(1, 3, 3)` 先合并收集跨面边带。每个面沿两个方向至少分三块且总卡数超过九张时，按相邻设备分批交换跨面边带。这些布局随后沿东西、南北依次传边带，并在第二次交换中传播角区。




#### 4.设计思路

##### 模型的架构设计主要分为三部分:(1)初始化阶段与(2)时间积分阶段 (3)异步I/O

(1)初始化阶段主要完成数据结构与通信算法的构建.首先是数据结构初始化,系统将所有GPU硬件资源逻辑化,组织为(ptile, px, py)的三维网格拓扑结构.接着Host读取全局网格参数与初始物理场,并通过JAX的Sharding分片机制,根据各变量的数据维度特征,将其分片并驻留至拓扑中对应的GPU显存中.其次是通信算法初始化,系统通过预先定义立方球网格中的面间与面内两类拓扑规则,预构建每张GPU局地Halo区的边界交换通信路由表  
(2)初始化完成后,程序进入主体时间积分阶段.首先,所有离散化方程均被重构为无副作用的JAX纯函数,并基于shard_map建立函数的数据切片签名,在编译阶段显式声明每个计算函数的数据输入、输出及分布方式,使每个计算函数仅作用于单张GPU的局地数据块,计算过程仅访问本地显存数据,避免跨卡全局内存访问.这一过程精确控制数据流向与通信边界,将跨设备数据交换严格限制在必要的Halo区更新和边界通量同步环节.随后,通过fori_loop控制流封装完整时间循环.JIT编译后,多个时间步被融合到同一轮执行图中,积分过程无需逐步返回Python解释器进行调度,而是在GPU上连续执行.仅在诊断变量输出、历史场保存及运行监控等必要节点触发Host端同步,有效降低解释器开销和CPU-GPU通信成本.JAX端高级抽象代码最终被降级为针对目标GPU架构的高性能静态机器码,从而实现大规模异构平台上的高效并行时间积分推进  
(3)对于异步I/O卸载设计,在GPU侧,所有迭代步骤被封装为无副作用的JAX纯函数,并通过jax.for_loop配合jax.jit(shard_map)将多个时间步迭代融合为一个完整的计算轮次.在一个轮次内,所有计算均连续驻留于GPU设备端执行,不发生Host参与和数据回传,从而最大程度发挥JIT编译后的计算效率.当一个Round完成后,GPU仅对需要输出的诊断变量和状态变量进行统一打包,并立即发起显存到主机内存的异步数据拷贝(Trigger Device-to-Host Async Copy).数据传输请求提交后,GPU无需等待数据复制结束,而是直接进入下一轮时间积分计算,实现计算过程与数据传输过程的解耦.在Host侧采用多任务队列与线程池机制构建了完善的异步I/O流水线.系统通过队列实现数据的缓冲与分发:主线程持续收集GPU回传的模拟结果,封装为任务对象并入队；后台线程池则作为消费者,从队列中并发提取任务,依次完成诊断变量后处理、系统日志记录以及NetCDF格式的数据落盘.这种流式处理设计确保了前后端数据交接的平滑与高效  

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

在项目根目录运行。`env.sh` 负责选择站点并加载运行环境，Makefile 集中设置分区、账户和资源申请。登录节点执行 `make run` 会提交作业，已有 allocation 中执行同一条命令会启动 `srun`。默认 JAX 与可选 NCCL 后端使用 `--mpi=none`，GPU-aware MPI 后端使用 `--mpi=pmix_v3`。多进程通过 `jax.distributed.initialize` 建立通信。在 DKRZ，Makefile 为每个多进程 Slurm 步骤预留协调器端口。随项目提供的 `scripts/namelist` 默认在单节点用一个进程运行 C1536，使用一张卡。运行其他布局时用 `make run NAMELIST=路径` 选择配置。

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

##### 单节点多卡的长短积分计时

在基础 namelist 中选定单节点、至少两张卡的网格。以下命令对两种进程布局分别执行两次独立积分。短、长积分从相同初始场起步。每个进程布局独立计算 `(T长 − T短) / (长天数 − 短天数)`，单位是秒/模拟日。默认短跑 1 天、长跑 2 天。

```bash
make benchmark NAMELIST=scripts/namelist SHORT_DAYS=1 LONG_DAYS=2
```

DKRZ 的 C1536 四进程初始化需要为同节点上的多个进程预留主机内存。可在上述命令前加 `SBATCH_MEM_PER_NODE=100G`，并传入 `LICOM_CPUS_PER_TASK=8`。

一次资源分配内复用同一组卡，两种布局分到相同数量的 CPU 核。每种布局先做一次不计时的单正压步预运行，用于预读运行环境。随后四次正式积分均启动全新的进程，并关闭持久编译缓存。每次计时前预读同一网格。长、短积分使用相同块长，取两者斜压步数的最大公约数，只做初末诊断。两段积分都包含首次 JIT，作差抵消相近的启动和编译开销。独立运行之间仍可能有波动。每段积分时长需要是斜压步长的整数倍，斜压步长需要是正压步长的整数倍。

默认结果目录是 `logs/benchmark-<作业号>/`，也可设置 `BENCHMARK_DIR` 为新的输出目录。目录中分别保留预运行和正式运行的 namelist、日志，以及 `result.json`。`wall_s` 包含模式启动、初始化、积分、诊断及进程退出，计时从当前 allocation 中调用 `make run` 到全部进程结束。`schedule_s` 对应原程序打印的 `Schedule.run time`。`long_minus_short` 给出两种计时各自的差值，`wall_speedup` 等于单进程的整次耗时差除以多进程的整次耗时差。写出结果前，程序按相同模拟时刻比较两种布局下 `h0`、`ub` 和 `vb` 的最大值、最小值和均值。

#### 在 namelist 中选择 halo 通信

`[gpu_mesh]` 中的 `halo_backend` 可取 `jax`、`mpi` 或 `nccl`。默认值为 `jax`。下面的设置在 DKRZ 一个节点上启动四个进程，每个进程绑定一张 GPU。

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

| halo_backend | 设备和布局 | halo 交换 |
|---|---|---|
| `jax` | Huan DCU、DKRZ NVIDIA GPU 或 CPU，各种受支持的网格布局 | 通过 JAX 编译器执行通信，可用一个进程驱动多卡 |
| `mpi` | DKRZ NVIDIA GPU，每个进程一张卡，`px=py`，`pdev` 取 1、2、3 或 6 | GPU-aware MPI 直接向实际拥有相邻边条和对角块的进程收发 |
| `nccl` | DKRZ NVIDIA GPU，支持上述面间与面内分解，可单进程多卡或每进程一卡 | 在 JAX 的 CUDA 流上按实际邻居合并 `ncclSend` 和 `ncclRecv`。单节点四卡 `(pdev, px, py) = (1, 2, 2)` 沿用专用集体通信。首次使用前运行 `make native-nccl` |

MPI 在初始化时从立方球拓扑生成两份邻接表。完整 halo 按接收块的方向打包四边和有效对角，物理立方体顶点沿用模型的原值。C-grid 通量同步只打包物理面接缝。每次交换先挂出各邻居的 `MPI_Irecv`，再向每个有数据的远端进程提交一个 `MPI_Isend`，最后用 `MPI_Waitall` 等待完成。同一进程内的块通过 GPU 设备内复制交换数据。NCCL 的邻居路径复用相同的几何打包方案，以设备 ordinal 缓存各 GPU 的收发表，且在本卡复制本地块。节点间 JAX 初始化由 Slurm 和 `jax.distributed.initialize` 完成。

DKRZ 的 `env.sh` 为 MPI 加载 `openmpi/4.1.8-nvhpc-25.3` 和配套的 UCX。MPI 启动时检查线程级别、CUDA 支持和进程顺序，直接收发 GPU 缓冲区。NCCL 版编译使用项目 Python 环境的 CUDA 12 和 NCCL 头文件，`ncclAlltoAll` 需要 NCCL 2.28.3 或更新版本。临时试验也可在 `make run` 命令上指定 `LICOM_HALO_BACKEND`，它优先于 namelist。


DKRZ 的 MPI 使用同一个 GPU-aware 点对点插件。单节点多进程时，启动环境默认设置 `UCX_TLS=self,sm,cuda`，使节点内 GPU 消息可以直接通过 CUDA IPC 交换。两个 A100 进程间 36–216 KiB 的消息曾被 UCX 自动路由至 InfiniBand 网卡。单节点单进程保留原始传输设置。

跨节点时，八节点 32 卡（每节点四卡）设置 `UCX_RNDV_THRESH=1M`，其余多节点布局使用 `intra:auto,inter:1M`。节点间仍可使用 InfiniBand。显式设置的 `UCX_TLS` 和 `UCX_RNDV_THRESH` 优先于站点默认。
