# GPU DSL 经典算子实验

每个脚本可独立运行。先激活包含该框架和 CUDA 版 PyTorch 的环境，在仓库根目录运行对应命令。脚本自行生成小张量，与参考计算对照。阅读顺序见[模块二第 9 章](../../docs/guides/模块二-CUDA编程与算子优化/第9章-GPU编程语言与经典算子实战.md)。

| 入口 | 版本（本次实测） | 验证内容 |
|---|---|---|
| `python labs/gpu_dsl/triton_ops.py` | Triton 3.7.1 | 向量加、行 Softmax、FP16 输入与 FP32 累加的 GEMM，尾块和 stride。可另用 `--inspect` 或 `--bench` |
| `python labs/gpu_dsl/cute_ops.py` | nvidia-cutlass-dsl 4.7.0 | local tile、warp 归约和 shared-memory SIMT GEMM；Ampere TensorOp 对照的固定源码和独立运行方式见 9.2 |
| `python labs/gpu_dsl/cutile_ops.py` | cuda-tile 1.5.0，tileiras 13.2.78 | tile 加法、行 Softmax、两种 B 存储方式的 MMA |
| `python labs/gpu_dsl/tilelang_ops.py` | TileLang 0.1.12 | 并行循环、fragment 归约及非整除分块 GEMM |
| `python labs/gpu_dsl/stream_attention.py` | Triton 3.7.1 | 单头流式 Attention 前向；非因果/因果、FP64 参考与可见性检查 |

GPU 为 RTX 3090（SM86），驱动 610.88，PyTorch 2.13.0+cu132。四份基础实现均覆盖长度 1031 的加法、5×137 的行 Softmax、M=37/N=29/K=41 的矩阵乘。输出类型、布局、额外测试、实测误差以各脚本和正文的表格为准。

复用本项目 WSL 环境时，CuTe DSL 使用 `cutedsl`，其余实测使用 `torch-cu132` 或具有对应包的等价环境。若 TileLang 在该 WSL 环境中找不到 nvcc，指定本机实际 CUDA Toolkit 根目录并将其 `bin` 加入 PATH；临时目录需要是可写的 Linux 路径。例如：

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
TMPDIR=/tmp TMP=/tmp TEMP=/tmp python labs/gpu_dsl/tilelang_ops.py
```

各节安装与源码入口：[Triton](../../docs/guides/模块二-CUDA编程与算子优化/9.1-Triton从程序块到经典算子.md)、[CuTe DSL](../../docs/guides/模块二-CUDA编程与算子优化/9.2-CuTe-DSL从布局到经典算子.md)、[cuTile](../../docs/guides/模块二-CUDA编程与算子优化/9.3-cuTile从Tile到经典算子.md)、[TileLang](../../docs/guides/模块二-CUDA编程与算子优化/9.4-TileLang从并行循环到分块GEMM.md)、[融合 Attention 与面试](../../docs/guides/模块二-CUDA编程与算子优化/9.5-融合Attention与GPU算子面试.md)。
