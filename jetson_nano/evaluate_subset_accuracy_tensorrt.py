#!/usr/bin/env python3
"""Detection accuracy of a TensorRT engine on the frozen 100-image subset.

Same pipeline as scripts/evaluate_subset_accuracy.py (benchmark/preprocessing,
postprocessing, evaluation; conf 0.25, NMS IoU 0.50, match IoU 0.50, person),
only the ONNX Runtime session is replaced by a TensorRT engine.
No timing, no FPS, no energy.
"""
import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt

sys.path.insert(0, "/workspace")

from benchmark.evaluation import match_detections_to_ground_truth
from benchmark.postprocessing import inverse_letterbox_xyxy, postprocess_person
from benchmark.preprocessing import preprocess_yolo

MANIFEST = Path("/workspace/data/subsets/coco_val2017_100_seed26.json")
ANNOTATIONS = Path("/workspace/data/dataset/annotations/instances_val2017.json")
IMAGE_DIR = Path("/workspace/data/dataset/benchmark_val2017_100")

EXPECTED_MANIFEST_SHA256 = "cf3446558c0561d165e9ef13b59b4f93baaad9883c051da84793e6ac6f0c875a"
EXPECTED_ANNOTATIONS_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
SOURCE_ONNX_SHA256 = {
    "YOLO26n": "3e610963aaa009ee447b1de98545b9e325c1144b67d35b3350ef9616077d95c5",
    "YOLO26s": "57358515d16ffd20d6534d217ca62616441ba8ccaa93cf677a1023a2d44c80ec",
}

PERSON_CATEGORY_ID = 1
CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.50
MATCH_IOU_THRESHOLD = 0.50


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def coco_bbox_to_xyxy(a):
    x, y, w, h = a["bbox"]
    return [x, y, x + w, y + h]


class CudaRuntime:
    H2D = 1
    D2H = 2

    def __init__(self):
        self.lib = ctypes.CDLL("libcudart.so.10.2")
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.cudaMemcpy.restype = ctypes.c_int
        self.lib.cudaDeviceSynchronize.argtypes = []
        self.lib.cudaDeviceSynchronize.restype = ctypes.c_int

    def check(self, code, op):
        if code != 0:
            raise RuntimeError("{} failed: CUDA error {}".format(op, code))

    def malloc(self, nbytes):
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return ptr

    def free(self, ptr):
        if ptr:
            self.check(self.lib.cudaFree(ptr), "cudaFree")

    def h2d(self, dst, src):
        self.check(self.lib.cudaMemcpy(dst, ctypes.c_void_p(src.ctypes.data), src.nbytes, self.H2D), "H2D")

    def d2h(self, dst, src):
        self.check(self.lib.cudaMemcpy(ctypes.c_void_p(dst.ctypes.data), src, dst.nbytes, self.D2H), "D2H")

    def synchronize(self):
        self.check(self.lib.cudaDeviceSynchronize(), "cudaDeviceSynchronize")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    p.add_argument("--expected-engine-sha256", required=True)
    p.add_argument("--model", required=True, choices=sorted(SOURCE_ONNX_SHA256))
    p.add_argument("--precision", required=True, choices=["FP32", "FP16", "INT8"])
    p.add_argument("--output", required=True)
    args = p.parse_args()

    out = Path(args.output)
    if out.exists():
        raise RuntimeError("Output already exists, refusing to overwrite: {}".format(out))

    print("{} {} TENSORRT COCO SUBSET ACCURACY EVALUATION".format(args.model, args.precision))

    engine_sha = sha256_file(args.engine)
    if engine_sha != args.expected_engine_sha256:
        raise RuntimeError("Engine SHA256 mismatch: {}".format(engine_sha))
    if sha256_file(MANIFEST) != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError("Manifest SHA256 mismatch.")
    if sha256_file(ANNOTATIONS) != EXPECTED_ANNOTATIONS_SHA256:
        raise RuntimeError("Annotations SHA256 mismatch.")
    print("Engine/Manifest/Annotations SHA256: PASS")

    with MANIFEST.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with ANNOTATIONS.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    entries = manifest["images"]
    if len(entries) != 100:
        raise RuntimeError("Expected 100 manifest entries, got {}".format(len(entries)))
    ann_by_image = {}
    for a in coco["annotations"]:
        ann_by_image.setdefault(a["image_id"], []).append(a)
    del coco

    logger = trt.Logger(trt.Logger.ERROR)
    with open(args.engine, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError("Failed to deserialize TensorRT engine")
    context = engine.create_execution_context()

    ins = [i for i in range(engine.num_bindings) if engine.binding_is_input(i)]
    outs = [i for i in range(engine.num_bindings) if not engine.binding_is_input(i)]
    if len(ins) != 1 or len(outs) != 1:
        raise RuntimeError("Expected 1 input + 1 output")
    ii, oi = ins[0], outs[0]
    if engine.get_binding_name(ii) != "images" or engine.get_binding_name(oi) != "output0":
        raise RuntimeError("Unexpected binding names")
    in_shape = tuple(engine.get_binding_shape(ii))
    out_shape = tuple(engine.get_binding_shape(oi))
    if in_shape != (1, 3, 640, 640) or out_shape != (1, 84, 8400):
        raise RuntimeError("Unexpected shapes {} {}".format(in_shape, out_shape))
    in_dtype = np.dtype(trt.nptype(engine.get_binding_dtype(ii)))
    out_dtype = np.dtype(trt.nptype(engine.get_binding_dtype(oi)))
    if in_dtype != np.float32 or out_dtype != np.float32:
        raise RuntimeError("Unexpected binding dtypes {} {}".format(in_dtype, out_dtype))
    print("TensorRT engine: PASS", in_shape, out_shape)

    cuda = CudaRuntime()
    host_out = np.empty(out_shape, dtype=np.float32)
    d_in = cuda.malloc(int(np.prod(in_shape)) * 4)
    d_out = cuda.malloc(host_out.nbytes)
    bindings = [0] * engine.num_bindings
    bindings[ii] = int(d_in.value)
    bindings[oi] = int(d_out.value)

    g = dict(tp=0, fp=0, fn=0, ignored=0, predictions=0, regular_gt=0, crowd_gt=0,
             with_pred=0, without_pred=0)
    per_image = []

    try:
        for idx, entry in enumerate(entries):
            if entry["index"] != idx:
                raise RuntimeError("Manifest order mismatch at {}".format(idx))
            fn_ = entry["file_name"]
            image = cv2.imread(str(IMAGE_DIR / fn_), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError("OpenCV failed to decode {}".format(fn_))
            h, w = image.shape[:2]
            if w != entry["width"] or h != entry["height"]:
                raise RuntimeError("Image dimensions mismatch: {}".format(fn_))

            person = [a for a in ann_by_image.get(entry["image_id"], [])
                      if a["category_id"] == PERSON_CATEGORY_ID]
            regular = np.asarray([coco_bbox_to_xyxy(a) for a in person if a["iscrowd"] == 0],
                                 dtype=np.float32).reshape(-1, 4)
            crowd = np.asarray([coco_bbox_to_xyxy(a) for a in person if a["iscrowd"] == 1],
                               dtype=np.float32).reshape(-1, 4)

            tensor, info = preprocess_yolo(image, new_shape=(640, 640))
            tensor = np.ascontiguousarray(tensor, dtype=np.float32)
            if tensor.shape != in_shape:
                raise RuntimeError("Unexpected tensor shape {}".format(tensor.shape))

            cuda.h2d(d_in, tensor)
            if not context.execute_v2(bindings):
                raise RuntimeError("execute_v2 failed at {}".format(fn_))
            cuda.synchronize()
            cuda.d2h(host_out, d_out)
            raw = host_out.copy()
            if not np.all(np.isfinite(raw)):
                raise RuntimeError("Non-finite output detected: {}".format(fn_))

            det = postprocess_person(raw, confidence_threshold=CONFIDENCE_THRESHOLD,
                                     iou_threshold=NMS_IOU_THRESHOLD)
            boxes = inverse_letterbox_xyxy(det["boxes_xyxy"], original_shape=info.original_shape,
                                           ratio=info.ratio, padding=info.padding)
            scores = det["scores"]
            if len(boxes) != len(scores):
                raise RuntimeError("Prediction length mismatch: {}".format(fn_))

            ev = match_detections_to_ground_truth(
                prediction_boxes=boxes, prediction_scores=scores,
                ground_truth_boxes=regular, crowd_ground_truth_boxes=crowd,
                iou_threshold=MATCH_IOU_THRESHOLD)
            tp, fp, fn, ign = ev["tp"], ev["fp"], ev["fn"], ev["ignored"]
            n = len(boxes)
            if tp + fp + ign != n or tp + fn != len(regular):
                raise RuntimeError("Accounting mismatch: {}".format(fn_))

            g["tp"] += tp; g["fp"] += fp; g["fn"] += fn; g["ignored"] += ign
            g["predictions"] += n; g["regular_gt"] += len(regular); g["crowd_gt"] += len(crowd)
            g["with_pred" if n > 0 else "without_pred"] += 1
            per_image.append(dict(index=idx, image_id=entry["image_id"], file_name=fn_,
                                  predictions=n, regular_person_gt=len(regular),
                                  crowd_person_gt=len(crowd), tp=tp, fp=fp, fn=fn, ignored=ign))
            print("{:03d}/100 | {} | pred={:2d} TP={:2d} FP={:2d} FN={:2d} IGN={:2d}".format(
                idx + 1, fn_, n, tp, fp, fn, ign))
    finally:
        cuda.free(d_in)
        cuda.free(d_out)

    if g["regular_gt"] != 183 or g["crowd_gt"] != 3:
        raise RuntimeError("Frozen GT invariants failed: {} {}".format(g["regular_gt"], g["crowd_gt"]))
    if g["tp"] + g["fn"] != 183 or g["tp"] + g["fp"] + g["ignored"] != g["predictions"]:
        raise RuntimeError("Global accounting failed.")

    precision = g["tp"] / float(g["tp"] + g["fp"]) if g["tp"] + g["fp"] else None
    recall = g["tp"] / float(g["tp"] + g["fn"])

    result = {
        "schema_version": 1,
        "purpose": "accuracy_validation_not_timing_benchmark",
        "script": "scripts/evaluate_subset_accuracy_tensorrt.py",
        "model": {
            "name": args.model,
            "precision": args.precision,
            "artifact": Path(args.engine).name,
            "sha256": engine_sha,
            "source_onnx_sha256": SOURCE_ONNX_SHA256[args.model],
            "backend": "TensorRT",
            "tensorrt_version": trt.__version__,
            "execution_provider": "TensorRT",
        },
        "dataset": {
            "name": "COCO 2017 val",
            "subset_manifest": MANIFEST.name,
            "subset_manifest_sha256": EXPECTED_MANIFEST_SHA256,
            "images": 100,
            "regular_person_gt": g["regular_gt"],
            "crowd_person_gt": g["crowd_gt"],
        },
        "thresholds": {"confidence": CONFIDENCE_THRESHOLD, "nms_iou": NMS_IOU_THRESHOLD,
                       "match_iou": MATCH_IOU_THRESHOLD},
        "aggregate": {
            "predictions": g["predictions"], "tp": g["tp"], "fp": g["fp"], "fn": g["fn"],
            "ignored": g["ignored"], "precision": precision, "recall": recall,
            "images_with_predictions": g["with_pred"],
            "images_without_predictions": g["without_pred"],
        },
        "per_image": per_image,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print()
    print("TP={} FP={} FN={} IGNORED={} predictions={}".format(
        g["tp"], g["fp"], g["fn"], g["ignored"], g["predictions"]))
    print("Precision: {}".format("undefined" if precision is None else "{:.9f}".format(precision)))
    print("Recall:    {:.9f}".format(recall))
    print("Result: {}".format(out))
    print("100-IMAGE TENSORRT ACCURACY EVALUATION: PASS (no timing, no energy)")


if __name__ == "__main__":
    main()
