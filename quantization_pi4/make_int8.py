#!/usr/bin/env python3
"""Create an independent INT8 (QDQ, static) ONNX variant from the frozen FP32 artifact.

Method (user decision 2026-12-06): onnxruntime.quantization.quantize_static,
QuantFormat.QDQ, CalibrationMethod.MinMax, per_channel=True, activations and
weights QInt8 (S8S8). Calibration: 200 COCO val2017 images read directly from
val2017.zip, excluding the 100 images of the frozen subset, chosen with
random.Random(26). Preprocessing = benchmark.preprocessing.preprocess_yolo
(same as the benchmark). Never overwrites existing files.
"""
import argparse
import hashlib
import json
import platform
import random
import sys
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

FP32_SHA = {
    "yolo26n": "3e610963aaa009ee447b1de98545b9e325c1144b67d35b3350ef9616077d95c5",
    "yolo26s": "57358515d16ffd20d6534d217ca62616441ba8ccaa93cf677a1023a2d44c80ec",
}
MANIFEST_SHA = "cf3446558c0561d165e9ef13b59b4f93baaad9883c051da84793e6ac6f0c875a"
SEED = 26
N_CALIB = 200


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class ZipReader(CalibrationDataReader):
    def __init__(self, zpath, names, preprocess):
        self.zpath, self.names, self.pre, self.i = zpath, names, preprocess, 0

    def get_next(self):
        if self.i >= len(self.names):
            return None
        with zipfile.ZipFile(self.zpath) as z:
            buf = np.frombuffer(z.read(self.names[self.i]), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit("cannot decode %s" % self.names[self.i])
        tensor, _ = self.pre(img, new_shape=(640, 640))
        if tensor.shape != (1, 3, 640, 640) or tensor.dtype != np.float32:
            raise SystemExit("bad tensor %s %s" % (tensor.shape, tensor.dtype))
        self.i += 1
        if self.i % 20 == 0:
            print("calibration images: %d/%d" % (self.i, len(self.names)), flush=True)
        return {"images": tensor}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(FP32_SHA), required=True)
    ap.add_argument("--root", default="/workspace")
    ap.add_argument("--exclude-output-concat", action="store_true",
                    help="keep only the node that produces output0 (final Concat) in FP32")
    a = ap.parse_args()
    root = Path(a.root)
    import types; pkg = types.ModuleType("benchmark"); pkg.__path__ = [str(root / "benchmark")]; sys.modules["benchmark"] = pkg  # avoid onnxruntime/transformers/benchmark.py shadowing
    sys.path.insert(0, str(root))
    from benchmark.preprocessing import preprocess_yolo

    src = root / "models" / a.model / "artifacts" / (a.model + "_fp32.onnx")
    dst = root / "models" / a.model / "artifacts" / (a.model + "_int8.onnx")
    man = root / "models" / a.model / "manifests" / "int8_onnx.json"
    subset = root / "data" / "subsets" / "coco_val2017_100_seed26.json"
    zpath = root / "data" / "dataset" / "downloads" / "val2017.zip"
    for p in (dst, man):
        if p.exists():
            raise SystemExit("REFUSING to overwrite existing file: %s" % p)
    src_sha = sha(src)
    if src_sha != FP32_SHA[a.model]:
        raise SystemExit("FP32 SHA mismatch: %s" % src_sha)
    if sha(subset) != MANIFEST_SHA:
        raise SystemExit("subset manifest SHA mismatch")
    zip_sha = sha(zpath)

    excluded = {im["file_name"] for im in json.load(open(subset))["images"]}
    if len(excluded) != 100:
        raise SystemExit("expected 100 subset images, got %d" % len(excluded))
    with zipfile.ZipFile(zpath) as z:
        pool = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    candidates = [n for n in pool if Path(n).name not in excluded]
    calib = sorted(random.Random(SEED).sample(candidates, N_CALIB))
    overlap = len({Path(n).name for n in calib} & excluded)
    if overlap:
        raise SystemExit("calibration overlaps subset: %d" % overlap)
    print("pool %d, excluded %d, candidates %d, calibration %d, overlap %d"
          % (len(pool), len(pool) - len(candidates), len(candidates), len(calib), overlap), flush=True)

    with tempfile.TemporaryDirectory() as td:
        pre = Path(td) / (a.model + "_fp32_preproc.onnx")
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        pre_sha = sha(pre)
        exclude = []
        if a.exclude_output_concat:
            prod = [n for n in onnx.load(str(pre)).graph.node if "output0" in n.output]
            if len(prod) != 1 or prod[0].op_type != "Concat":
                raise SystemExit("unexpected output0 producer: %s" % [(n.op_type, n.name) for n in prod])
            exclude = [prod[0].name]
            print("excluding output0 producer: %s (%s)" % (prod[0].name, prod[0].op_type), flush=True)
        quantize_static(
            str(pre), str(dst), ZipReader(zpath, calib, preprocess_yolo),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=exclude,
        )
    if sha(src) != src_sha:
        raise SystemExit("FP32 source changed during quantization")

    m8 = onnx.load(str(dst))
    onnx.checker.check_model(m8)
    ops = Counter(n.op_type for n in m8.graph.node)
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    x = np.zeros((1, 3, 640, 640), dtype=np.float32)
    y = sess.run(["output0"], {"images": x})[0]
    DT = {v: k for k, v in onnx.TensorProto.DataType.items()}
    record = {
        "schema_version": 1,
        "artifact_type": "onnx_int8_static_quantization",
        "model": a.model.replace("yolo", "YOLO"),
        "precision": "INT8",
        "source": {"filename": src.name, "sha256": src_sha},
        "artifact": {"filename": dst.name, "size_bytes": dst.stat().st_size, "sha256": sha(dst)},
        "quantization": {
            "tool": "onnxruntime.quantization.quantize_static",
            "pre_process": "onnxruntime.quantization.shape_inference.quant_pre_process(skip_symbolic_shape=True; static 1x3x640x640, ONNX shape inference + ORT graph optimization)",
            "pre_processed_fp32_sha256": pre_sha,
            "quant_format": "QDQ",
            "calibrate_method": "MinMax",
            "per_channel": True,
            "activation_type": "QInt8",
            "weight_type": "QInt8",
            "extra_options": {},
            "exclude_output_concat": a.exclude_output_concat,
            "exclude_reason": "user decision 2026-12-06: full QDQ collapsed class scores to 0 (final Concat mixes boxes 0-690 and scores 0-1 in one INT8 scale)" if a.exclude_output_concat else None,
            "nodes_to_exclude": exclude,
        },
        "calibration": {
            "source": "COCO val2017 (val2017.zip), images read in-memory, not extracted",
            "zip_sha256": zip_sha,
            "excluded_subset_manifest": subset.name,
            "excluded_subset_sha256": MANIFEST_SHA,
            "pool_images": len(pool),
            "candidates_after_exclusion": len(candidates),
            "num_images": len(calib),
            "overlap_with_subset": overlap,
            "selection": "sorted(random.Random(%d).sample(sorted candidates, %d))" % (SEED, N_CALIB),
            "preprocessing": "benchmark.preprocessing.preprocess_yolo(new_shape=(640,640))",
            "images": [Path(n).name for n in calib],
        },
        "validation": {
            "checker_passed": True,
            "node_op_counts": dict(ops),
            "inputs": [(i.name, DT[i.type.tensor_type.elem_type]) for i in m8.graph.input],
            "outputs": [(o.name, DT[o.type.tensor_type.elem_type]) for o in m8.graph.output],
            "ort_load_cpu_ep": sess.get_providers(),
            "zero_input_output_shape": list(y.shape),
            "zero_input_output_dtype": str(y.dtype),
            "zero_input_output_finite": bool(np.isfinite(y).all()),
        },
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                        "numpy": np.__version__, "opencv": cv2.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    man.parent.mkdir(parents=True, exist_ok=True)
    with open(man, "w", newline="\n") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(json.dumps(record["artifact"], indent=1))
    print("QuantizeLinear", ops.get("QuantizeLinear", 0), "DequantizeLinear", ops.get("DequantizeLinear", 0))
    print("outputs", record["validation"]["outputs"], "finite", record["validation"]["zero_input_output_finite"])
    print("INT8 QUANTIZATION: PASS")


if __name__ == "__main__":
    main()
