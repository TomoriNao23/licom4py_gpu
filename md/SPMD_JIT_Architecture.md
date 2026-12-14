# LICOM 积分与设备通信

更新于 2026-12-15

[入口](../src/licom/main.py) 读取 namelist，初始化并行环境后按 `case` 分流。两条路径都把物理场和网格显式传给 `shard_map`，每个设备在自己的分片上执行同一份计算。JIT 在外层编译并复用可执行程序。

## W92 正压试验

[初始化](../src/licom/initial/w92_field.py) 直接生成状态字典和网格字典。JAX 把字典当作 pytree，按各数组的分片生成相同结构的输入与输出规格。调度器从实际状态验证变量名，按名称选取诊断场和输出场。

| Group | Count | Use |
| --- | ---: | --- |
| Current and previous values | 6 | RK stage inputs |
| Edge velocities, wave speeds and advection | 10 | Last-stage diagnostics |
| Coupling terms | 7 | Fixed within a block |
| Grid arrays | 18 | Read-only inputs |

[Schedule](../src/licom/mymodule/schedule.py) 根据诊断、输出和积分终点划分时间段。[make_spmd_jit](../src/licom/kernel/spmd.py) 从数组分片生成输入和输出规格。动态步数是复制的标量。[RK 内核](../src/licom/momentum/barotr.py) 在追踪时展开 RK2 或 RK3 的阶段，时间推进使用 `lax.fori_loop`。每个子步内，上个时间层保持不变，最后一个阶段才同步质量通量。变量输出和异步诊断只取本次需要的字段。

## 真实地形与外强迫

[OceanModel](../src/licom/ocean_model.py) 通过 [mapped](../src/licom/initial/ocean_driver.py) 封装各个物理阶段。单进程按整面分片，设备数可取 1、2、3、6。每张卡保留完整水柱，垂向三对角求解用本地数据。C192 双卡和三卡时，每卡三维场含 halo 的形状分别为 `(3, 30, 198, 198)` 和 `(2, 30, 198, 198)`。垂向剖面和标量参数在各设备复制。

[advance_interval](../src/licom/ocean_step.py) 定义唯一的单步物理顺序。[bclinic.py](../src/licom/momentum/bclinic.py) 先推进正压子循环，随后更新三维速度。温盐更新和对流调整完成后，按[初始化](../src/licom/initial/ocean.py)返回的状态字典保留 21 个字段。日界重置历史值和计数器，保留输运量。设备批次在日界结束，下一步取新日期的强迫。

## 数据交换

- [通信层](../src/licom/kernel/communication.py) 处理三层 halo 和 C 网格共边同步。二维正压的 D 网格迎风插值在共边同步之前，三维速度变换的顺序相反，见 [ocean_remap.py](../src/licom/operators/ocean_remap.py)。
- 整面切分时，双卡 JAX 路径通过 `ppermute` 交换打包边带。三卡和六卡的 `all_gather` 收集边带。RCCL 路径按照预先建立的邻接关系交换。
- 真实海洋每步检查七个物理场是否有限，涉及跨设备归约。批次结束后主机读取检查结果。诊断与快照按输出配置回传数据。
- W92 的面内划分和主机端异步输出另见[分片规则](global2local_shard.md)及 [README](../README.md)。
