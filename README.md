# YOLO26 edge benchmark

Performance, accuracy and energy benchmark of **YOLO26n** and **YOLO26s** (640x640, person detection) on three resource-limited edge boards, in **FP32, FP16 and INT8** (18 configurations):

| Board | Runtime |
|---|---|
| Raspberry Pi 4 | ONNX Runtime (CPU) |
| NVIDIA Jetson Nano | TensorRT 8.2 |
| Arduino UNO Q | ONNX Runtime (CPU) |

This repository contains the code, measurement circuit, raw results and LaTeX source of the paper:

> M. A. Lopez Ramirez, C. Lepe Garcia, R. D. Valdez Amparo, A. C. Valdez Amparo. **Performance Analysis of YOLO26 Models for Deployment on Resource-Limited Edge Devices in Security Applications.** Presented at **AIQC'26, Seminar on AI and Quantum Computing 2026**, CITEDI-IPN, Tijuana, Mexico, 15-16 October 2026.

The paper PDF is in [`paper/yolo26_edge_aiqc26.pdf`](paper/yolo26_edge_aiqc26.pdf).

## Protocol
- Frozen 100-image COCO val2017 person subset, fixed thresholds.
- 50 warm-up and 1000 timed inferences, inference-only timing.
- Energy measured with an INA226 sensor read by a Raspberry Pi Pico 2 W on the +5 V input of each board (see `circuit/`).

## Headline results

| Board | Model | FP32 ms | FP16 ms | INT8 ms |
|---|---|---:|---:|---:|
| Raspberry Pi 4 | YOLO26n | 388.8 | 822.1 | 455.6 |
| Raspberry Pi 4 | YOLO26s | 1083.5 | 2391.0 | 1246.0 |
| Jetson Nano | YOLO26n | 186.8 | **67.9** | 204.0 |
| Jetson Nano | YOLO26s | 662.8 | 152.3 | 540.7 |
| Arduino UNO Q | YOLO26n | 501.9 | 495.1 | 243.4 |
| Arduino UNO Q | YOLO26s | 1485.6 | 1429.6 | 667.6 |

YOLO26n FP16 on the Jetson Nano is the fastest and most energy-efficient configuration. INT8 did not run natively on the Jetson Nano's Maxwell GPU. Full metrics (FPS, precision, recall, power, energy per inference) are in `results/`.

## Repository layout
- `energy_ina226/`: serial logger for the Pico + INA226 and energy integration script.
- `quantization_pi4/`: FP32 to FP16 conversion and static INT8 QDQ quantization (ONNX).
- `jetson_nano/`: TensorRT INT8 engine builder, accuracy evaluation and FP16 energy runs.
- `arduino_uno_q/`: FP16/INT8 ONNX Runtime runner and energy runs.
- `circuit/`: power measurement circuit figure (PDF, PNG, editable SVG, LaTeX snippet).
- `results/`
  - `master_fp32_fp16_int8.csv`: all 18 configurations, energy columns for an effective 10 mOhm shunt (values used in the paper).
  - `master_fp32_fp16_int8_raw_100mohm.csv`: same rows with the raw energy values before the shunt correction.
  - `per_device/`: FP16/INT8 rows as exported from each board (raw energy values).
- `paper/`: LaTeX source (Springer LNCS), figure script and compiled PDF.

## Energy workflow
1. Place the INA226 shunt in series with the +5 V input of the device under test.
2. The Pico reads the INA226 over I2C (GP4/GP5, address 0x40) and streams samples over USB to a logging host (the Jetson Nano when measuring the Pi 4 or UNO Q, the Pi 4 when measuring the Jetson).
3. On the logging host: `python3 energy_ina226/ina226_serial_logger.py --port /dev/ttyACM0 --out raw.csv`
4. On the device under test, the run script writes `benchmark_start_utc` and `benchmark_end_utc` to a `*_window.txt` file.
5. Summarize: `python3 energy_ina226/energy_summary.py --raw raw.csv --window X_window.txt --measured 1000 --out summary.json`
6. Current, power and energy are divided by 10 for the effective 10 mOhm shunt.

The run scripts expect the base pipeline in `$HOME/yolo26-edge-benchmark` (Pi 4, Jetson) or `$HOME/yolo26-uno-q` (UNO Q); override with `ROOT=...`.

## Regenerating the paper figures
```bash
python3 paper/make_figures.py results/master_fp32_fp16_int8.csv paper/figures
```

## Not included
- Pico CircuitPython firmware (`code.py` on the CIRCUITPY drive).
- The FP32 base pipeline of each board (pre/post-processing and FP32 runners).
- Model weights and the COCO images.

## Citation
If you use this code or data, please cite the paper (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@inproceedings{lopezramirez2026yolo26edge,
  title     = {Performance Analysis of {YOLO26} Models for Deployment on Resource-Limited Edge Devices in Security Applications},
  author    = {Lopez Ramirez, Miguel Angel and Lepe Garcia, C{\'e}sar and Valdez Amparo, Ricardo David and Valdez Amparo, Andres Carlos},
  booktitle = {AIQC'26: Seminar on AI and Quantum Computing},
  address   = {Tijuana, Mexico},
  year      = {2026}
}
```

## Authors
Miguel Angel Lopez Ramirez, Cesar Lepe Garcia, Ricardo David Valdez Amparo, Andres Carlos Valdez Amparo.
Tecnologico Nacional de Mexico / Instituto Tecnologico de Tijuana.

Corresponding author: Miguel Angel Lopez Ramirez (ORCID 0000-0001-8681-4854).

## License
- Code (`*.py`, `*.sh`): [MIT](LICENSE).
- Data, figures and paper (`results/`, `circuit/`, `paper/`): [CC BY 4.0](LICENSE-DATA.md).
