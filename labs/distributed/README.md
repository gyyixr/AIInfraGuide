# 分布式训练实验

两层证据分别运行，不把数学模拟写成真实多 GPU 实测。

## 标准库数学实验

```bash
python3 -m unittest discover -s labs/distributed -p 'test_*.py' -v
python3 labs/distributed/mechanics_lab.py --output labs/distributed/results/latest-mechanics.json
```

也可用 `npm run test:distributed` 与 `npm run lab:distributed`。覆盖四 rank Ring 的六轮消息、两路 TP 前向/反向矩阵、在线 softmax 分块合并及局部均值反例。5 项检查通过；参考输出为 `results/reference-mechanics.json`。这些是单进程数学模拟，不执行网络/GPU通信。

## 两进程 CPU/Gloo

准备一个装有 PyTorch 和 Gloo 支持的 Python 环境后：

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  labs/distributed/ddp_lab.py --output labs/distributed/results/latest-ddp.json
```

或者 `AIINFRA_PYTHON=/path/to/environment/bin/python npm run lab:ddp`，将路径替换为自己的解释器。默认 `npm run lab:ddp` 使用 `python3`；runner 不安装依赖。

此实验真实启动两个 CPU/Gloo 进程，检查 AllReduce、AllGather、ReduceScatter、All-to-All，以及 DDP `no_sync`、不等有效元素数 3/5 的梯度缩放、全局裁剪、AdamW 三步、跨 rank 参数一致性。单进程 oracle 的 model+optimizer 内存恢复也被检查，不属于磁盘或分布式事务恢复。

参考环境 Python 3.12.13 / PyTorch 2.13.0+cu132，但本实验所有 tensor 在 CPU 上。参考输出在 `results/reference-ddp.json`：正确梯度最大误差约 1.11e-16；错误的局部均值平均偏差约 0.06208。设备、数据和容差仅对应本教学任务。

站点对应第 2.2、3.2、4.3、6.2、9.2 及 11.2 节。没有执行 NCCL、多 GPU FSDP/TP/PP/CP/EP，不能用这里的结果推断其性能或完整模型质量。

## 分布式蒸馏

[后训练第 12.4 节](../../docs/guides/模块五-LLM-RL后训练/12.4-蒸馏流水线与两进程验收.md)配套的四 token 学生从当前快照采样，按数据域向冻结教师取分。两个 CPU/Gloo 进程把 sampled-token 梯度与串行解析参考逐参数对齐，涵盖有效数为 2/5 和 0/4 的两步更新。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 labs/distributed/distillation_lab.py --output labs/distributed/results/latest-distillation.json
```

[参考输出](results/reference-distillation.json)包含正确归约的误差及先取 rank 内均值产生偏差的负对照。

### 比较七种训练配方

[后训练第 12.9 节](../../docs/guides/模块五-LLM-RL后训练/12.9-七种蒸馏配方的可复现实验.md)训练单层因果 Transformer，在可枚举的双域任务上比较离线与学生前缀、稠密与采样散度、按域路由与同位置混合。

```bash
python labs/distributed/distillation_recipes.py --steps 120 --seeds 7 17 27 --output labs/distributed/results/latest-distillation-recipes.json
```

[三种子参考输出](results/reference-distillation-recipes.json)保留独立运行的数据与中间检查点。
