"""Compare ResNet-50 CPU inference using the process CPU affinity."""

import argparse
import json
import os
import statistics
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cpus = sorted(os.sched_getaffinity(0))
    parser.add_argument('--batch-size', type=int, default=16, help='Images per inference (default: 16)')
    parser.add_argument('--threads', type=int, help='Inference threads (default: selected physical core count)')
    parser.add_argument('--precision', choices=['fp32', 'bf16', 'fp16'], default='fp32')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--rounds', type=int, default=6)
    args = parser.parse_args()
    if min(args.batch_size, args.warmup, args.iterations, args.rounds) < 1:
        parser.error('batch size, warmup, iterations and rounds must be positive')
    if args.threads is None:
        try:
            siblings = {
                Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()
                for cpu in cpus
            }
        except OSError:
            parser.error('Cannot read CPU topology. Specify --threads explicitly.')
        args.threads = len(siblings)
    if not 1 <= args.threads <= len(cpus):
        parser.error(f'--threads must be between 1 and {len(cpus)} for the current CPU affinity')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(args.threads)

    import numpy as np
    import openvino as ov
    import torch
    import torchvision
    from torchvision.models import ResNet50_Weights, resnet50

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights, progress=False).eval()
    images = torch.randn(args.batch_size, 3, 224, 224)
    inputs = images.numpy()
    precision = {'fp32': 'f32', 'bf16': 'bf16', 'fp16': 'f16'}[args.precision]
    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
    with torch.no_grad():
        graph = ov.convert_model(model, example_input=images, input=list(images.shape))
    compiled = ov.Core().compile_model(graph, 'CPU', {
        'INFERENCE_PRECISION_HINT': precision, 'INFERENCE_NUM_THREADS': args.threads,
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
        if output.shape != reference.shape or output.shape != (args.batch_size, 1000):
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
        **vars(args), 'model': str(weights), 'input_shape': list(images.shape), 'cpus': cpus,
        'threads': {'pytorch': torch.get_num_threads(), 'openvino': compiled.get_property('INFERENCE_NUM_THREADS')},
        'versions': {'torch': torch.__version__, 'torchvision': torchvision.__version__, 'openvino': ov.__version__},
        'images_per_second': rates, 'openvino_over_pytorch': rates['openvino'] / rates['pytorch'],
        'round_images_per_second': {name: [len(images) / elapsed for elapsed in times] for name, times in timings.items()},
        'logits_max_abs_diff': float(delta.max()), 'top1_agreement': agreement,
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()