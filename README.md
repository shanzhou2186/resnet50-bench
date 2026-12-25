# ResNet-50 CPU benchmark

[English](#english) | [中文](#中文)

## English

Each run compares PyTorch and OpenVINO on Linux. The benchmark is not limited to four cores. **As a rule of thumb, use one inference thread per selected physical core.**

### Quick start

Run from the extracted repository directory using Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
taskset -c 0-3 python benchmark.py --batch-size 16 --threads 4
```

The first run downloads torchvision's ResNet-50 ImageNet-1K V2 weights. Both backends use the same weights and seeded synthetic input (`batch x 3 x 224 x 224`). No dataset is required. `--batch-size` defaults to 16. `--precision` defaults to `fp32`; use `bf16` or `fp16` on supported hardware.

### CPU selection and threads

Run `lscpu -e=CPU,SOCKET,CORE` and select one logical CPU ID per distinct `(SOCKET, CORE)` pair. The quick start assumes CPUs 0-3 represent four different cores. Use `taskset -c` or `numactl -C` to change the selection. Without either, the script inherits the process's allowed CPUs.

By default, both backends use the number of distinct physical cores Linux reports in that selection. `--threads` overrides the count without changing CPU affinity. Set it explicitly if topology is unavailable or hidden by a VM.

```bash
numactl -C 0,2,4,6 python benchmark.py --batch-size 8 --threads 4 --precision bf16
taskset -c 4-11 python benchmark.py --batch-size 32 --precision fp16
```

**Alibaba Cloud example:** If an 8-vCPU Intel Xeon instance maps to four physical cores with two hardware threads each, start with `--threads 4`. Sibling threads share the core's Intel AMX execution resources. If sibling pairs are `(0,1), (2,3), (4,5), (6,7)`, use `-C 0,2,4,6` as above. Check the instance specifications and topology: 8 vCPUs do not always mean four physical cores. Verify the best thread count on your instance.

### Results

The script prints JSON. `images_per_second` reports throughput for each backend and `openvino_over_pytorch` is their throughput ratio. Values above 1 favor OpenVINO. `top1_agreement` and `logits_max_abs_diff` compare backend outputs on synthetic inputs, not ImageNet accuracy.

By default each backend warms up five times. Six timed rounds alternate backend order, with 20 batches per backend per round. Throughput uses the median per-batch time across rounds. Timing excludes model loading, conversion, compilation and input preparation. Use `python benchmark.py --help` for timing options.

## 中文

每次运行都会在 Linux 上依次测试 PyTorch 和 OpenVINO。测试不限于 4 个核心。**一般建议将推理线程数设为本次使用的物理核数，即每个物理核一个推理线程。**

### 快速开始

在解压后的项目目录中使用 Python 3.11 执行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
taskset -c 0-3 python benchmark.py --batch-size 16 --threads 4
```

首次运行会下载 torchvision 的 ResNet-50 ImageNet-1K V2 预训练权重。两个后端使用相同权重和固定随机种子生成的输入（`batch x 3 x 224 x 224`），无需准备数据集。`--batch-size` 默认为 16。`--precision` 默认为 `fp32`，硬件支持时也可选 `bf16` 或 `fp16`。

### 绑核与线程数

运行 `lscpu -e=CPU,SOCKET,CORE` 查看拓扑，每组不同的 `(SOCKET, CORE)` 选择一个逻辑 CPU 编号。快速开始示例假设 CPU 0–3 分属四个物理核。可用 `taskset -c` 或 `numactl -C` 指定其他 CPU；不指定时，脚本继承当前进程允许使用的 CPU 范围。

默认情况下，脚本根据 Linux 报告的拓扑，在所选 CPU 范围内按物理核去重，并将两个后端的推理线程数设为该核数。`--threads` 只覆盖线程数，不改变绑核范围。如果无法读取拓扑或虚拟机隐藏了实际拓扑，请显式指定线程数。

```bash
numactl -C 0,2,4,6 python benchmark.py --batch-size 8 --threads 4 --precision bf16
taskset -c 4-11 python benchmark.py --batch-size 32 --precision fp16
```

**阿里云示例：** 如果 8 vCPU 的 Intel Xeon 实例对应 4 个物理核，每核 2 个硬件线程，建议优先使用 `--threads 4`。同一物理核的两个超线程共享该核的 Intel AMX 执行资源。如果超线程配对为 `(0,1)、(2,3)、(4,5)、(6,7)`，可按上例使用 `-C 0,2,4,6`。并非所有 8 vCPU 实例都对应 4 个物理核，请核对实例规格和拓扑，在目标实例上实测最佳线程数。

### 结果解读

脚本输出 JSON。`images_per_second` 表示每秒处理的图像数，`openvino_over_pytorch` 表示 OpenVINO 与 PyTorch 的吞吐量之比，大于 1 表示 OpenVINO 更快。`top1_agreement` 和 `logits_max_abs_diff` 分别表示两个后端在合成输入上的首选类别一致率和输出分数最大绝对差，不代表 ImageNet 准确率。

默认每个后端预热 5 次，再测试 6 轮，每轮交换后端执行顺序，每个后端执行 20 个批次。吞吐量按各轮平均单批耗时的中位数计算，不包含模型加载、转换、编译和输入准备。运行 `python benchmark.py --help` 查看计时参数。