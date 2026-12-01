---
title: "第9章：GPU 编程语言与经典算子实战"
description: "用 Triton、CuTe DSL、cuTile 和 TileLang 编写同一组算子，从索引和尾块走到分块 GEMM、融合 Attention 和 GPU 算子面试。"
pubDate: 2026-12-01
category: "cuda-optimization"
order: 90
tags: ["Triton", "CuTe DSL", "cuTile", "TileLang", "GPU 算子", "面试"]
---

如果把长度 1031 的两个向量相加，按 256 个元素分一块，最后一块只有 7 个有效元素。同一个问题可以有四种准确的表达：构造地址向量并带 mask 读取，为每个线程分配一组元素并检查边界，按 tile 坐标从张量加载，或者在一个 block 内写带条件的并行循环。本章让四份程序处理同一批形状，再看这些差异怎样影响归约和矩阵乘法。

## 1. 选择一条路径动手

| 如果你已经会… | 从这里开始 | 在 GPU 上交付什么 |
|---|---|---|
| PyTorch 张量与广播 | [9.1 Triton 从程序块到经典算子](./9.1-Triton从程序块到经典算子.md) | 从 program ID 和地址向量写到行归约、带 stride 的分块 GEMM，并查看 PTX |
| CUDA 线程、共享内存和同步 | [9.2 CuTe DSL 从布局到经典算子](./9.2-CuTe-DSL从布局到经典算子.md) | 从 layout 和 tile 定位到 warp Softmax、共享内存 GEMM，再对照 Ampere MMA atom |
| NumPy 式张量运算，希望从整块数据出发 | [9.3 cuTile 从 Tile 到经典算子](./9.3-cuTile从Tile到经典算子.md) | 用 tile 坐标加载、按维归约、矩阵乘加，并处理转置存储的权重 |
| 想显式写出 global→shared→fragment 的计算过程 | [9.4 TileLang 从并行循环到分块 GEMM](./9.4-TileLang从并行循环到分块GEMM.md) | 在 kernel 中安排 block、逻辑并行、边界填充与跨 K 累加 |
| 准备 GPU 算子面试或想检验自己能否独立实现 | [9.5 融合 Attention 与 GPU 算子面试](./9.5-融合Attention与GPU算子面试.md) | 现场推导再实现流式前向，完成 18 道追问和一套 45 分钟模拟面试 |

第一次接触 GPU 时，先读 [CUDA 编程模型](./1.2-CUDA编程模型.md) 了解 grid、block 与 warp，再读 [访存优化](./2.2-内存访问优化.md)。已经学过 [7.1 Triton 编程框架](./7.1-Triton编程框架.md) 的读者可直接从 9.1 的非整除 GEMM 或 9.2 的布局对照开始。无需同时安装四个框架才能跟一条路线。

## 2. 四种框架分别让你控制什么

| 框架 | 一个工作块的坐标 | 描述计算的主要对象 | 本章代码里值得跟踪的细节 |
|---|---|---|---|
| Triton | `tl.program_id` | 一个 program 内的索引张量、广播、load/store 与 reduction | stride 的单位、mask 和 `other` 的取值、`tl.dot` 的输入布局 |
| NVIDIA CuTe DSL | CTA 与 thread 索引、tile 坐标 | layout、tensor、copy 与 MMA atom，线程持有的元素 | 从逻辑坐标算物理偏移，从线程布局找每个线程拥有的 fragment |
| NVIDIA cuTile Python | `ct.bid` | 以 tile 为单位的 load/store、padding、reduce 与 MMA | tile index 和元素 offset 的单位不同，前端和 Tile IR 工具链共同限制可用架构 |
| TileLang | `T.Kernel` 给出的 block ID | `T.Parallel`、不同层次的缓冲以及 tile 指令 | 哪些中间值在 shared，哪些由线程分持，累加何时清零或写回 |

CuTe DSL 属于 CUTLASS 的 Python DSL，cuTile Python 是 CUDA Tile 编程模型的语言前端，TileLang 由 tile-ai 项目维护。三者的包名和运行时各不相同。[CUTLASS CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html) · [NVIDIA cuTile Python](https://docs.nvidia.com/cuda/cutile-python/) · [TileLang](https://github.com/tile-ai/tilelang) · [Triton 教程](https://triton-lang.org/main/getting-started/tutorials/index.html)

## 3. 为什么用这三组输入

| 算子 | 共同的验收形状 | 手算问题 | 专门捕捉的错误 |
|---|---|---|---|
| 向量加 | FP32，长度 1031 | 按 256 切块，最后的有效地址为 1024…1030 | grid 向下取整漏算，尾块读写越界 |
| 稳定行 Softmax | 5 行 × 137 列 | 全相等时每列输出 $1/137$，有效行和为 1 | 把 padding 当候选项、归约了错误维度、指数溢出 |
| 矩阵乘法 | $A[37,41]B[41,29]$ | $C[36,28]$ 恰有 41 项贡献；若 $B_K=16$，最后一轮只有 9 项 | K 尾部脏值、B 转置两次、输出精度或 stride 约定不一致 |

每篇另测自己的边界，如非连续视图、全负行、行间距、单元素或整 tile。读对照表时要同时看输入、累加和输出类型。同一矩阵若最后转回 FP16，单看最大绝对误差并不能和 FP32 写回的实现直接排高低。

## 4. 从终端复现，再回到网页读代码

以仓库根目录为工作目录，先确认当前解释器及设备：

```bash
python -c "import sys,torch; print(sys.executable, torch.__version__); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
```

选定已具备相应依赖的环境，然后运行该框架的一条命令。文件中同时有 kernel、调用端、参考计算和断言。[本章实验目录](https://github.com/gyyixr/AIInfraGuide/tree/main/labs/gpu_dsl)

```bash
python labs/gpu_dsl/triton_ops.py
python labs/gpu_dsl/cute_ops.py
python labs/gpu_dsl/cutile_ops.py
python labs/gpu_dsl/tilelang_ops.py
python labs/gpu_dsl/stream_attention.py
```

本章验证环境为 RTX 3090（SM86）、PyTorch 2.13.0+cu132。对应前端分别为 Triton 3.7.1、CuTe DSL 4.7.0、cuTile Python 1.5.0 和 TileLang 0.1.12。CuTe DSL 与其余框架可使用不同虚拟环境；cuTile 还需要与目标 GPU 匹配的编译工具，本次使用 tileiras 13.2.78。切换设备或 CUDA 工具链后，先运行小输入并核对 reference，再比较性能。

## 5. 把一次验收做完整

1. **先给出契约。** 标明张量 shape、stride、dtype、设备、有限或非有限输入、输出 dtype；明确零长度输入和全 mask 行的处理策略。
2. **再验结果。** 用小而不规则的形状，高精度计算参考值，观察最大误差的位置。把第一个失败的输入缩成只跨过一个 tile 边界的例子。
3. **查生成代码。** 将 kernel 名和编译目标绑定，核对实际加载、归约和矩阵指令。对比 CuTe 的 SIMT 与 TensorOp 两条路径时尤其需要这一步。
4. **最后计时。** 预热、同步、固定精度和布局，分别记录 JIT/调参的冷启动成本与稳态设备执行时间。需要性能定位时继续读 [第 8 章性能分析工具链](./第8章-性能分析工具链.md)。

读到最后，可以用同一个问题自测：如果把 GEMM 的 K 从 32 改为 41，你能在四种框架的源码里各指出哪一行负责无效输入、哪一行完成累加、哪一行保证 C 只写一次吗？
