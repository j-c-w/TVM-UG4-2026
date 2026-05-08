"""
YOLO object detection models — n / s / m / l variants
Task: real-time object detection (80 COCO classes)

Parameter counts (approximate)
-------------------------------
  n (nano)  :  ~2.4 M   — fastest, smallest memory footprint
  s (small) :  ~9.5 M   — good accuracy/speed trade-off
  m (medium): ~20.4 M   — higher accuracy
  l (large) : ~24.8 M   — highest accuracy in this family

NOTE on model version
---------------------
The parameter counts above match YOLO11 n/s/m/l (Ultralytics, 2024).
If your course uses a different YOLO version, pass --yolo-version to
select it.  The ultralytics package uses the same export API for all
supported versions; only the weight file changes.

Architecture overview
---------------------
YOLO models use a CSP (Cross Stage Partial) backbone with C2f/C3 blocks,
followed by a PANet neck and a decoupled detection head.
Key activation: SiLU throughout (from YOLOv7 onward).

The SubstituteSiLU pass in optimize.py will automatically replace all
SiLU activations with the fast hard-sigmoid approximation.

Key operators TVM will encounter
----------------------------------
  - Conv2d + BatchNorm + SiLU (fused in the trained model, separated in ONNX)
  - DepthwiseConv2d in the C2f blocks
  - Concat for feature pyramid connections
  - Detection head: Conv → reshape → sigmoid for box/class outputs

NOTE on output format
---------------------
The exported ONNX includes the full detection head.  The output tensor has
shape [1, 84, 8400] for 640×640 input: 84 = 4 box coords + 80 class scores,
8400 = number of anchor points.  NMS post-processing is NOT included and
must be handled by your application code.

Input: images  [1, 3, 640, 640]  float32, pixel values in [0, 1]

Dependencies
------------
    pip install ultralytics

Usage
-----
    python models/yolo26.py --variant n --output models/yolo_n.onnx
    python models/yolo26.py --variant s --output models/yolo_s.onnx
    python models/yolo26.py --variant m --output models/yolo_m.onnx
    python models/yolo26.py --variant l --output models/yolo_l.onnx

    python optimize.py --model models/yolo_n.onnx \\
        --input-shape images:1,3,640,640 \\
        --fuse-ops --opt-level 3 --output out/yolo_n/

    # SiLU benchmark (YOLO natively uses SiLU — this is directly relevant)
    python benchmark.py --model models/yolo_n.onnx \\
        --input-shape images:1,3,640,640 --n-samples 200
"""

import argparse
import os
import shutil


# Ultralytics model name templates per version.
# Extend this dict if you use a different YOLO release.
_MODEL_NAMES = {
    "11": "yolo11{variant}.pt",
    "10": "yolov10{variant}.pt",
    "8":  "yolov8{variant}.pt",
}

PARAM_COUNTS = {"n": "~2.4 M", "s": "~9.5 M", "m": "~20.4 M", "l": "~24.8 M"}
INPUT_SHAPE  = (1, 3, 640, 640)


def export(args):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed.  Run: pip install ultralytics")

    if args.yolo_version not in _MODEL_NAMES:
        raise SystemExit(
            f"Unknown --yolo-version '{args.yolo_version}'. "
            f"Supported: {list(_MODEL_NAMES)}"
        )

    model_name = _MODEL_NAMES[args.yolo_version].format(variant=args.variant)
    print(f"Model      : {model_name}  ({PARAM_COUNTS[args.variant]} parameters)")
    print(f"Input      : {INPUT_SHAPE}")

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)

    # ultralytics downloads the weights automatically on first use
    model = YOLO(model_name)

    # Export to ONNX — ultralytics writes the file next to the .pt weights
    exported_path = model.export(
        format="onnx",
        imgsz=640,
        opset=14,
        simplify=True,   # run onnx-simplifier; helps TVM parse the graph
        dynamic=False,   # fix batch=1 for static TVM compilation
    )

    # Move to the requested output path
    if os.path.abspath(exported_path) != os.path.abspath(args.output):
        shutil.move(exported_path, args.output)

    print(f"Exported   : {args.output}")
    print()
    print("Optimize with:")
    print(f"  python optimize.py --model {args.output} "
          f"--input-shape images:{','.join(str(d) for d in INPUT_SHAPE)} "
          f"--fuse-ops --opt-level 3 --output out/yolo_{args.variant}/")
    print()
    print("Benchmark fast SiLU accuracy (YOLO uses SiLU natively):")
    print(f"  python benchmark.py --model {args.output} "
          f"--input-shape images:{','.join(str(d) for d in INPUT_SHAPE)} "
          f"--n-samples 200")


def main():
    p = argparse.ArgumentParser(
        description="Export a YOLO model to ONNX for TVM optimization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--variant",      choices=["n", "s", "m", "l"], default="n",
                   help="Model size: n=nano, s=small, m=medium, l=large")
    p.add_argument("--yolo-version", default="11", choices=list(_MODEL_NAMES),
                   help="YOLO version number (selects the weight file template)")
    p.add_argument("--output",       default=None,
                   help="Output ONNX path (default: models/yolo_<variant>.onnx)")
    args = p.parse_args()

    if args.output is None:
        args.output = f"models/yolo_{args.variant}.onnx"

    export(args)


if __name__ == "__main__":
    main()
