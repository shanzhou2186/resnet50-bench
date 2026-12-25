"""Compare ResNet-50 CPU inference on four physical cores."""

import argparse
import json
import os
import statistics
from pathlib import Path
from time import perf_counter


def configure_cpu():
    cpus = set(range(4))
    if not cpus <= os.sched_getaffinity(0):
        raise RuntimeError('CPUs 0-3 must be available to this process')
    cores = set()
    for cpu in cpus:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        cores.add(tuple((topology / key).read_text().strip() for key in ('physical_package_id', 'core_id')))
    if len(cores) != 4:
        raise RuntimeError('CPUs 0-3 must map to four different physical cores')
    os.sched_setaffinity(0, cpus)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '4'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['fp32', 'bf16', 'fp16'], default='fp32')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--rounds', type=int, default=6)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.rounds) < 1:
        parser.error('warmup, iterations and rounds must be positive')
    configure_cpu()

    import numpy as np
    import openvino as ov
    import torch
    import torchvision
    from torchvision.models import ResNet50_Weights, resnet50

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights, progress=False).eval()
    images = torch.randn(16, 3, 224, 224)
    inputs = images.numpy()
    precision = {'fp32': 'f32', 'bf16': 'bf16', 'fp16': 'f16'}[args.precision]
    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
    with torch.no_grad():
        graph = ov.convert_model(model, example_input=images, input=list(images.shape))
    compiled = ov.Core().compile_model(graph, 'CPU', {
        'INFERENCE_PRECISION_HINT': precision, 'INFERENCE_NUM_THREADS': 4,
        'NUM_STREAMS': 1, 'ENABLE_CPU_PINNING': False, 'PERFORMANCE_HINT': 'LATENCY',
    })
    if compiled.get_property('INFERENCE_PRECISION_HINT') != getattr(ov.Type, precision):
        raise RuntimeError('OpenVINO did not accept the requested precision')
    request = compiled.create_infer_request()

    def infer_ov():
        return request.infer(inputs, share_inputs=True, share_outputs=True)[0]

    def infer_torch():
        return model(images)

    timings = {'pytorch': [], 'openvino': []}
    with torch.inference_mode(), torch.autocast('cpu', dtype=dtype, enabled=args.precision != 'fp32'):
        for _ in range(args.warmup):
            logits = infer_torch()
            output = infer_ov()
        reference = logits.float().numpy()
        if output.shape != reference.shape or output.shape != (16, 1000):
            raise ValueError('Unexpected output shape')
        if not np.isfinite(reference).all() or not np.isfinite(output).all():
            raise ValueError('Non-finite logits')
        delta = np.abs(reference - output)
        agreement = float((reference.argmax(1) == output.argmax(1)).mean())
        backends = [('pytorch', infer_torch), ('openvino', infer_ov)]
        for index in range(args.rounds):
            for name, infer in (backends if index % 2 == 0 else reversed(backends)):
                start = perf_counter()
                for _ in range(args.iterations):
                    infer()
                timings[name].append((perf_counter() - start) / args.iterations)

    rates = {name: len(images) / statistics.median(times) for name, times in timings.items()}
    print(json.dumps({
        'model': str(weights), 'input_shape': list(images.shape), 'cpus': sorted(os.sched_getaffinity(0)),
        'threads': {'pytorch': torch.get_num_threads(), 'openvino': compiled.get_property('INFERENCE_NUM_THREADS')},
        'versions': {'torch': torch.__version__, 'torchvision': torchvision.__version__, 'openvino': ov.__version__},
        **vars(args), 'images_per_second': rates, 'openvino_over_pytorch': rates['openvino'] / rates['pytorch'],
        'round_images_per_second': {name: [len(images) / elapsed for elapsed in times] for name, times in timings.items()},
        'logits_max_abs_diff': float(delta.max()), 'top1_agreement': agreement,
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()