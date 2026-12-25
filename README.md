# ResNet-50 CPU benchmark

Compare PyTorch and OpenVINO on Linux using four physical CPU cores (logical CPUs 0-3), four inference threads, and batch size 16. The script checks the CPU topology and sets process affinity automatically. CPUs 0-3 must be available and map to distinct physical cores.

## Quick start

Run from the extracted repository directory using Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python benchmark.py
```

The first run downloads torchvision's ResNet-50 ImageNet-1K V2 weights. Both backends use the same weights and seeded synthetic input (`16 x 3 x 224 x 224`). No dataset is required. FP32 is the default. On compatible hardware, also try:

```bash
python benchmark.py --precision bf16
python benchmark.py --precision fp16
```

## Results

The script prints JSON. `images_per_second` reports throughput for each backend and `openvino_over_pytorch` is their throughput ratio. Values above 1 favor OpenVINO. `top1_agreement` and `logits_max_abs_diff` compare backend outputs on synthetic inputs, not ImageNet accuracy.

By default each backend warms up five times. Six timed rounds alternate backend order, with 20 batches per backend per round. Throughput uses the median per-batch time across rounds. Timing excludes model loading, conversion, compilation and input preparation. Use `python benchmark.py --help` for timing options.