#!/usr/bin/env python3
"""Arduino UNO Q performance runner for FP16/INT8 ONNX variants.

Derived from scripts/uno_q_benchmark.py. Only model path, model SHA256 and
precision label change; preprocessing, protocol (50 warmups + 1000 measured,
100 images x10 cyclic), session construction and timing scope
(session.run only) are identical. External orchestrator records INA226 energy.
"""
import argparse
import collections
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, '/work')
from benchmark.preprocessing import preprocess_yolo

ROOT = Path('/work')
MODEL_NAMES = {'yolo26n': 'YOLO26n', 'yolo26s': 'YOLO26s'}
MANIFEST_SHA = 'cf3446558c0561d165e9ef13b59b4f93baaad9883c051da84793e6ac6f0c875a'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODEL_NAMES, required=True)
    parser.add_argument('--precision', choices=['FP16', 'INT8'], required=True)
    parser.add_argument('--model-file', required=True, help='path under /work/models')
    parser.add_argument('--sha256', required=True, help='expected SHA256 from provenance JSON')
    args = parser.parse_args()
    model_name = MODEL_NAMES[args.model]
    model_file = Path(args.model_file)
    manifest_file = ROOT / 'data/subsets/coco_val2017_100_seed26.json'
    image_dir = ROOT / 'data/dataset/benchmark_val2017_100'
    model_sha = sha(model_file)
    assert model_sha == args.sha256.lower(), f'Model SHA mismatch: {model_sha}'
    assert sha(manifest_file) == MANIFEST_SHA, 'Manifest SHA mismatch'
    entries = json.loads(manifest_file.read_text(encoding='utf-8'))['images']
    assert len(entries) == 100
    inputs = []
    for i, e in enumerate(entries):
        assert e['index'] == i
        p = image_dir / e['file_name']
        frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert frame is not None, f'Failed to decode {p}'
        assert (frame.shape[1], frame.shape[0]) == (e['width'], e['height'])
        x, _ = preprocess_yolo(frame, new_shape=(640, 640))
        assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
        inputs.append(x)
    # Same default ORT session construction as the FP32 runner.
    # If ORT cannot build/run this precision on this CPU, log the evidence and exit 2.
    try:
        session = ort.InferenceSession(str(model_file), providers=['CPUExecutionProvider'])
        assert session.get_providers() == ['CPUExecutionProvider']
        inp = session.get_inputs()[0]
        out = session.get_outputs()[0]
        print('UNO_Q_IO', inp.name, inp.type, list(inp.shape), out.name, out.type, list(out.shape), flush=True)
        assert (inp.name, list(inp.shape)) == ('images', [1, 3, 640, 640])
        assert (out.name, list(out.shape)) == ('output0', [1, 84, 8400])
    except Exception:
        print('UNO_Q_UNSUPPORTED', flush=True)
        traceback.print_exc()
        sys.exit(2)
    print('UNO_Q_PREPARED', flush=True)
    warmup_indices = [i % 100 for i in range(50)]
    measured_indices = [(50 + i) % 100 for i in range(1000)]
    assert collections.Counter(measured_indices) == {i: 10 for i in range(100)}
    for i in warmup_indices:
        output = session.run(['output0'], {'images': inputs[i]})[0]
    print('UNO_Q_MEASURED_START', flush=True)
    total = 0.0
    for i in measured_indices:
        x = inputs[i]
        feed = {'images': x}
        start = time.perf_counter()
        output = session.run(['output0'], feed)[0]
        end = time.perf_counter()
        elapsed = end - start
        assert np.isfinite(elapsed) and elapsed > 0
        total += elapsed
    print('UNO_Q_MEASURED_END', flush=True)
    assert output.shape == (1, 84, 8400) and output.dtype == np.float32
    assert np.isfinite(output).all()
    result = {
        'device_id': 'arduino_uno_q', 'model': model_name, 'precision': args.precision,
        'runtime': f'ONNX Runtime {ort.__version__}',
        'execution_provider': 'CPUExecutionProvider', 'input_size': '640x640',
        'warmups': 50, 'measured_inferences': 1000, 'subset_images': 100,
        'total_session_run_s': total, 'official_latency_ms': total / 1000 * 1000,
        'official_fps': 1000 / total,
        'model_file': model_file.name, 'model_sha256': model_sha, 'manifest_sha256': MANIFEST_SHA,
        'reported_machine': platform.machine(), 'timing_scope': 'session.run_only',
        'measured_image_counts': 10,
    }
    print('UNO_Q_RESULT_JSON=' + json.dumps(result, separators=(',', ':')), flush=True)
    print('UNO_Q_BENCHMARK_PASS', flush=True)


if __name__ == '__main__':
    main()
