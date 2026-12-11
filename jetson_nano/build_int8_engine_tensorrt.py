#!/usr/bin/env python3
"""Build a TensorRT INT8 engine (Jetson Nano) from the frozen FP32 ONNX.

User decision 2026-12-07: calibrate and measure INT8 on the Jetson even though the
Maxwell GPU (sm_53) has no native INT8. Calibration mirrors the Pi 4 INT8 method:
MinMax (trt.IInt8MinMaxCalibrator), 200 COCO val2017 images read from val2017.zip,
excluding the 100 subset images, sorted(random.Random(26).sample(candidates, 200)),
preprocessing = benchmark.preprocessing.preprocess_yolo. Builder settings mirror the
FP16 builds: workspace 512 MiB, TF32 off, explicit batch, precision FP32+INT8.
Writes the engine, the calibration cache, the per-layer info JSON and a provenance
JSON. Never overwrites. Runs on the Jetson host (Python 3.6, TensorRT 8.2.1.8).
"""
import argparse
import ctypes
import hashlib
import json
import platform
import random
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))
from benchmark.preprocessing import preprocess_yolo  # noqa: E402

FP32_SHA = {
    "yolo26n": "3e610963aaa009ee447b1de98545b9e325c1144b67d35b3350ef9616077d95c5",
    "yolo26s": "57358515d16ffd20d6534d217ca62616441ba8ccaa93cf677a1023a2d44c80ec",
}
MANIFEST_SHA = "cf3446558c0561d165e9ef13b59b4f93baaad9883c051da84793e6ac6f0c875a"
ZIP_SHA = "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"
SEED = 26
N_CALIB = 200


def sha(p):
    h = hashlib.sha256()
    with open(str(p), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Cuda:
    def __init__(self):
        self.lib = ctypes.CDLL("libcudart.so.10.2")
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]

    def malloc(self, n):
        p = ctypes.c_void_p()
        if self.lib.cudaMalloc(ctypes.byref(p), n) != 0:
            raise RuntimeError("cudaMalloc failed")
        return p

    def h2d(self, dst, arr):
        if self.lib.cudaMemcpy(dst, ctypes.c_void_p(arr.ctypes.data), arr.nbytes, 1) != 0:
            raise RuntimeError("cudaMemcpy H2D failed")

    def free(self, p):
        self.lib.cudaFree(p)


class ZipMinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, zpath, names, cache_path, cuda):
        trt.IInt8MinMaxCalibrator.__init__(self)
        self.zpath, self.names, self.cache_path, self.cuda = str(zpath), names, str(cache_path), cuda
        self.i = 0
        self.dmem = cuda.malloc(1 * 3 * 640 * 640 * 4)

    def get_batch_size(self):
        return 1

    def get_batch(self, input_names):
        if self.i >= len(self.names):
            return None
        with zipfile.ZipFile(self.zpath) as z:
            buf = np.frombuffer(z.read(self.names[self.i]), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("cannot decode %s" % self.names[self.i])
        tensor, _ = preprocess_yolo(img, new_shape=(640, 640))
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if tensor.shape != (1, 3, 640, 640):
            raise RuntimeError("bad tensor %s" % (tensor.shape,))
        self.cuda.h2d(self.dmem, tensor)
        self.i += 1
        if self.i % 20 == 0:
            print("calibration images: %d/%d" % (self.i, len(self.names)), flush=True)
        return [int(self.dmem.value)]

    def read_calibration_cache(self):
        return None  # always calibrate from images; cache is only written

    def write_calibration_cache(self, cache):
        with open(self.cache_path, "wb") as f:
            f.write(cache)
        print("calibration cache written: %s" % self.cache_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(FP32_SHA), required=True)
    a = ap.parse_args()
    m = a.model
    onnx_path = ROOT / "models" / m / "artifacts" / ("%s_fp32.onnx" % m)
    engine_path = ROOT / "models" / m / "tensorrt" / ("%s_int8.engine" % m)
    cache_path = ROOT / "models" / m / "tensorrt" / ("%s_int8_calibration.cache" % m)
    layers_path = ROOT / "results" / "logs" / ("jetson_%s_int8_layers.json" % m)
    prov_path = ROOT / "models" / m / "manifests" / "int8_tensorrt_engine.json"
    subset = ROOT / "data" / "subsets" / "coco_val2017_100_seed26.json"
    zpath = ROOT / "data" / "dataset" / "downloads" / "val2017.zip"
    for p in (engine_path, cache_path, layers_path, prov_path):
        if p.exists():
            raise SystemExit("refusing to overwrite %s" % p)

    started = utc()
    if sha(onnx_path) != FP32_SHA[m]:
        raise SystemExit("FP32 ONNX SHA mismatch")
    if sha(subset) != MANIFEST_SHA:
        raise SystemExit("subset manifest SHA mismatch")
    if sha(zpath) != ZIP_SHA:
        raise SystemExit("val2017.zip SHA mismatch")
    excluded = {im["file_name"] for im in json.load(open(str(subset)))["images"]}
    if len(excluded) != 100:
        raise SystemExit("expected 100 subset images")
    with zipfile.ZipFile(str(zpath)) as z:
        pool = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    candidates = [n for n in pool if Path(n).name not in excluded]
    calib = sorted(random.Random(SEED).sample(candidates, N_CALIB))
    overlap = len({Path(n).name for n in calib} & excluded)
    if overlap:
        raise SystemExit("calibration overlaps subset: %d" % overlap)
    print("pool %d, excluded %d, candidates %d, calibration %d, overlap %d"
          % (len(pool), len(pool) - len(candidates), len(candidates), len(calib), overlap), flush=True)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    print("platform_has_fast_int8=%s platform_has_fast_fp16=%s"
          % (builder.platform_has_fast_int8, builder.platform_has_fast_fp16), flush=True)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(str(onnx_path), "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise SystemExit("ONNX parse failed")
    config = builder.create_builder_config()
    config.max_workspace_size = 512 << 20
    config.set_flag(trt.BuilderFlag.INT8)
    if hasattr(trt.BuilderFlag, "TF32"):
        config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    cuda = Cuda()
    calibrator = ZipMinMaxCalibrator(zpath, calib, cache_path, cuda)
    config.int8_calibrator = calibrator

    print("building (calibration + tactic selection; can take 20-40 min) ...", flush=True)
    serialized = builder.build_serialized_network(network, config)
    cuda.free(calibrator.dmem)
    if serialized is None:
        raise SystemExit("BUILD FAILED")
    with open(str(engine_path), "wb") as f:
        f.write(serialized)

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    with open(str(layers_path), "w") as f:
        json.dump(info, f, indent=1)
    L = info["Layers"]
    io = Counter(t["Format/Datatype"] for l in L for t in l.get("Inputs", []) + l.get("Outputs", []))
    wts = Counter(l["Weights"]["Type"] for l in L if isinstance(l, dict) and "Weights" in l)
    int8_layers = [l["Name"] for l in L if "Weights" in l and l["Weights"]["Type"] == "Int8"]

    prov = {
        "artifact": engine_path.name,
        "sha256": sha(engine_path),
        "precision_flags": "FP32+INT8 (no FP16)",
        "source_onnx": onnx_path.name,
        "source_onnx_sha256": FP32_SHA[m],
        "builder": "TensorRT Python API %s on Jetson host; workspace 512 MiB, TF32 off, explicit batch" % trt.__version__,
        "platform_has_fast_int8": builder.platform_has_fast_int8,
        "calibrator": "IInt8MinMaxCalibrator",
        "calibration_cache": cache_path.name,
        "calibration_cache_sha256": sha(cache_path),
        "calibration": {
            "source": "COCO val2017 (val2017.zip), images read in-memory, not extracted",
            "zip_sha256": ZIP_SHA,
            "excluded_subset_manifest": subset.name,
            "excluded_subset_sha256": MANIFEST_SHA,
            "seed": SEED,
            "num_images": len(calib),
            "overlap_with_subset": overlap,
            "selection": "sorted(random.Random(%d).sample(sorted candidates, %d))" % (SEED, N_CALIB),
            "preprocessing": "benchmark.preprocessing.preprocess_yolo",
            "images": [Path(n).name for n in calib],
        },
        "layer_info": layers_path.name,
        "layers_total": len(L),
        "io_formats": dict(io),
        "weights_types": dict(wts),
        "int8_weight_layers": int8_layers,
        "host": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__},
        "started_utc": started,
        "finished_utc": utc(),
    }
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(prov_path), "w") as f:
        json.dump(prov, f, indent=2)
        f.write("\n")
    print("weights types:", dict(wts))
    print("io formats:", dict(io))
    print("INT8 weight layers (%d):" % len(int8_layers), int8_layers)
    print("engine sha256:", prov["sha256"])
    print("INT8 ENGINE BUILD: PASS")


if __name__ == "__main__":
    main()
