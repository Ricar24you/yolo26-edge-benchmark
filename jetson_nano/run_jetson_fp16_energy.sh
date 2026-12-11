#!/usr/bin/env bash
# Jetson Nano FP16 energy runs (YOLO26n, YOLO26s). Writes UTC window markers on the
# measured device; the INA226 logger runs on the Raspberry Pi 4. Never overwrites.
ROOT="${ROOT:-$HOME/yolo26-edge-benchmark}"
OUTDIR=$HOME/energy_jetson
mkdir -p "$OUTDIR"
cd "$ROOT" || exit 1
gpu_temp() { for z in /sys/devices/virtual/thermal/thermal_zone*; do
  [ "$(cat $z/type)" = "GPU-therm" ] && awk '{printf "%.3f", $1/1000}' $z/temp; done; }
for M in yolo26n yolo26s; do
  WIN=$OUTDIR/jetson_nano_${M}_fp16_window.txt
  JSON=results/performance/jetson_nano_${M}_fp16_benchmark_energy.json
  if [ -e "$WIN" ] || [ -e "$JSON" ]; then echo "ALREADY EXISTS $WIN or $JSON, skipping $M"; continue; fi
  echo "gpu_temp_before_c=$(gpu_temp)" > "$WIN"
  echo "benchmark_start_utc=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" >> "$WIN"
  docker run --rm --runtime nvidia -v "$ROOT:/workspace" yolo26-jetson:runtime-v0.2 \
    python3 /workspace/scripts/run_tensorrt_performance_fp16.py \
      --engine /workspace/models/$M/tensorrt/${M}_fp16.engine \
      --manifest /workspace/data/subsets/coco_val2017_100_seed26.json \
      --images /workspace/data/dataset/benchmark_val2017_100 \
      --warmups 50 --measured 1000 \
      --output /workspace/$JSON > "$OUTDIR/jetson_nano_${M}_fp16_energy_run.log" 2>&1
  RC=$?
  echo "benchmark_end_utc=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" >> "$WIN"
  echo "gpu_temp_after_c=$(gpu_temp)" >> "$WIN"
  echo "exit_code=$RC" >> "$WIN"
  echo "$M rc=$RC"; cat "$WIN"
  sleep 20
done
date -u +%Y-%m-%dT%H:%M:%S.%NZ > "$OUTDIR/jetson_fp16_energy.done"
echo "DONE"
