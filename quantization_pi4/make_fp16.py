#!/usr/bin/env python3
"""Create an independent FP16 ONNX variant from the frozen FP32 artifact.

Method: onnxruntime.transformers.float16.convert_float_to_float16 with
keep_io_types=True (input 'images' and output 'output0' stay float32, so the
existing preprocessing/postprocessing pipeline is unchanged) and the default
op_block_list of ONNX Runtime. Never overwrites existing files.
"""
import argparse
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16

FP32_SHA = {
    "yolo26n": "3e610963aaa009ee447b1de98545b9e325c1144b67d35b3350ef9616077d95c5",
    "yolo26s": "57358515d16ffd20d6534d217ca62616441ba8ccaa93cf677a1023a2d44c80ec",
}
DT = {v: k for k, v in onnx.TensorProto.DataType.items()}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def io_desc(vals):
    out = []
    for v in vals:
        t = v.type.tensor_type
        out.append({"name": v.name, "dtype": DT[t.elem_type],
                    "shape": [d.dim_value if d.dim_value else d.dim_param for d in t.shape.dim]})
    return out


def topo_sort(graph):
    """Reorder nodes topologically (the converter appends I/O Cast nodes at the end)."""
    avail = {i.name for i in graph.input} | {i.name for i in graph.initializer} | {""}
    pending = list(graph.node)
    ordered = []
    while pending:
        ready = [n for n in pending if all(x in avail for x in n.input)]
        if not ready:
            raise SystemExit("topological sort failed")
        for n in ready:
            ordered.append(n)
            avail.update(n.output)
        pending = [n for n in pending if n not in ready]
    del graph.node[:]
    graph.node.extend(ordered)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(FP32_SHA), required=True)
    ap.add_argument("--root", default="/workspace")
    ap.add_argument("--skip-sha", action="store_true", help="only for synthetic tests")
    a = ap.parse_args()
    root = Path(a.root)
    src = root / "models" / a.model / "artifacts" / (a.model + "_fp32.onnx")
    dst = root / "models" / a.model / "artifacts" / (a.model + "_fp16.onnx")
    man = root / "models" / a.model / "manifests" / "fp16_onnx.json"
    for p in (dst, man):
        if p.exists():
            raise SystemExit("REFUSING to overwrite existing file: %s" % p)
    src_sha = sha(src)
    if not a.skip_sha and src_sha != FP32_SHA[a.model]:
        raise SystemExit("FP32 SHA mismatch: %s" % src_sha)

    m32 = onnx.load(str(src))
    m16 = convert_float_to_float16(m32, keep_io_types=True)
    topo_sort(m16.graph)
    onnx.checker.check_model(m16)
    onnx.save(m16, str(dst))
    if sha(src) != src_sha:
        raise SystemExit("FP32 source changed during conversion")

    init_dtypes = Counter(DT[i.data_type] for i in m16.graph.initializer)
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    x = np.zeros((1, 3, 640, 640), dtype=np.float32)
    y = sess.run(["output0"], {"images": x})[0]
    record = {
        "schema_version": 1,
        "artifact_type": "onnx_fp16_conversion",
        "model": a.model.replace("yolo", "YOLO"),
        "precision": "FP16",
        "source": {"filename": src.name, "sha256": src_sha},
        "artifact": {"filename": dst.name, "size_bytes": dst.stat().st_size, "sha256": sha(dst)},
        "conversion": {
            "tool": "onnxruntime.transformers.float16.convert_float_to_float16",
            "keep_io_types": True,
            "op_block_list": list(DEFAULT_OP_BLOCK_LIST),
            "min_positive_val": 5.96e-08,
            "max_finite_val": 65504.0,
            "post_processing": "nodes topologically re-sorted (no node added/removed)",
            "note": "Weights/activations FP16 inside the graph; Cast nodes at graph input/output keep float32 I/O; blocked ops stay FP32.",
        },
        "validation": {
            "checker_passed": True,
            "inputs": io_desc(m16.graph.input),
            "outputs": io_desc(m16.graph.output),
            "initializer_dtypes": dict(init_dtypes),
            "node_op_counts": dict(Counter(n.op_type for n in m16.graph.node)),
            "ort_load_cpu_ep": sess.get_providers(),
            "zero_input_output_shape": list(y.shape),
            "zero_input_output_dtype": str(y.dtype),
            "zero_input_output_finite": bool(np.isfinite(y).all()),
        },
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "onnx": onnx.__version__, "onnxruntime": ort.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    man.parent.mkdir(parents=True, exist_ok=True)
    with open(man, "w", newline="\n") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(json.dumps({k: record[k] for k in ("artifact",)}, indent=1))
    print("inputs", record["validation"]["inputs"], "outputs", record["validation"]["outputs"])
    print("initializers", dict(init_dtypes), "finite", record["validation"]["zero_input_output_finite"])
    print("FP16 CONVERSION: PASS")


if __name__ == "__main__":
    main()
