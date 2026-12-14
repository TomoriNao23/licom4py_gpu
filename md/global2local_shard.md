# W92 网格分片与局地计算

更新于 2026-12-14

[GPU_Mesh](../src/licom/kernel/gpu_mesh.py) 以 `(tile, x, y)` 为网格轴，形状为 `(pdev, px, py)`，设备总数等于三者之积。六个立方球面沿 `tile` 划分。例如 `(6, 2, 2)` 共用 24 张卡，每卡持有一个面的四分之一。

## 数组维度

[Global2Local.get_spec](../src/licom/kernel/g2l.py) 识别首维为六的面轴。对于带垂向层的四维物理量，跳过层轴。内存中两个空间轴的网格标记依次为 `y`、`x`，与 Mesh 的轴声明顺序不同。垂向和矢量分量保持完整。

| Array | Local shape | PartitionSpec |
| --- | --- | --- |
| Surface | `(faces, nx_h, ny_h)` | `('tile', 'y', 'x')` |
| Volume | `(faces, npz, nx_h, ny_h)` | `('tile', None, 'y', 'x')` |
| Interface | `(faces, npz + 1, nx_h, ny_h)` | `('tile', None, 'y', 'x')` |
| Rotation | `(faces, nx_h, ny_h, 2, 2)` | `('tile', 'y', 'x', None, None)` |

## 重叠切片

输入网格已带整面外侧的 halo。设 halo 宽度为 `h`，每块的含边带长度为 `nx_h = nx_local + 2*h` 和 `ny_h = ny_local + 2*h`。相邻块在初始输入上读取重叠区域，随后在各自设备上持有独立的 halo。

```python
# distribute_pre_padded 的两个空间轴
target_shape[axis_1] = py * nx_h
target_shape[axis_2] = px * ny_h
slc[axis_1] = slice(iy * nx_local, iy * nx_local + nx_h)
slc[axis_2] = slice(ix * ny_local, ix * ny_local + ny_h)
```

`jax.make_array_from_callback` 按分片请求读取数据。后续时间步由[通信层](../src/licom/kernel/communication.py) 更新边带和共边。完整海洋的整面划分以及两条路径的编译边界见 [SPMD 积分与通信](SPMD_JIT_Architecture.md)。
