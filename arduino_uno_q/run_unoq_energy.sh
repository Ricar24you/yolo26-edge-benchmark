#!/bin/bash
# UNO Q energy runs for FP16/INT8 (INA226 logged on the Jetson).
# Each run: sleep 10 -> benchmark_start_utc -> lowp runner (50 warmups + 1000) -> benchmark_end_utc -> sleep 10.
# Window includes docker start, preprocessing and warmups (same as the FP32 UNO Q energy rows).
set -u
ROOT="${ROOT:-$HOME/yolo26-uno-q}"
OUT=$ROOT/results/energy_lowp
mkdir -p "$OUT"
IMG=ghcr.io/arduino/app-bricks/python-apps-base:0.12.0
run() {
  M=$1; P=$2; PREC=$3; SHA=$4
  W=$OUT/arduino_uno_q_${M}_${P}_window.txt
  L=$OUT/arduino_uno_q_${M}_${P}_energy_run.log
  if [ -e "$W" ]; then echo "SKIP existing $W"; return; fi
  echo "$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)" > "$OUT/.tbefore"
  sleep 10
  { echo "device_id=arduino_uno_q"; echo "model=$M"; echo "precision=$PREC"; echo "model_sha256=$SHA"
    echo "temp_before_millic=$(cat $OUT/.tbefore)"
    echo "benchmark_start_utc=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"; } > "$W"
  docker run --rm --network none --platform linux/arm64 -v $ROOT:/work:ro -e PYTHONPATH=/work/runtime:/work \
    --entrypoint /bin/sh $IMG -c "python3 -u /work/scripts/uno_q_benchmark_lowp.py --model $M --precision $PREC --model-file /work/models/${M}_${P}.onnx --sha256 $SHA" > "$L" 2>&1
  RC=$?
  { echo "benchmark_end_utc=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
    echo "temp_after_millic=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)"
    echo "docker_exit_code=$RC"; } >> "$W"
  echo "$(date -u +%H:%M:%SZ) DONE $M $P rc=$RC"; grep -E "UNO_Q_RESULT_JSON|UNSUPPORTED" "$L" | cut -c1-200
  sleep 10
}
echo "START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
run yolo26n fp16 FP16 b2203074e36ca7fc2b100136f3e646cd54acdc1eb313981b22a37040edb7b593
run yolo26n int8 INT8 cc19b95ecf2f6cf68ec496c5cc169206a4d5a70dce9900ba5dd5a1181c363e6a
run yolo26s int8 INT8 608e1859abd2ab35fe941e7a671880625839f73e7c8e760e6c5860ecd3cf21a7
run yolo26s fp16 FP16 0be1ccb514debf31fcd6c7c658239c4052f3577d71194e7c76112081a111ffc2
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/all.done"
echo "ALL DONE"
