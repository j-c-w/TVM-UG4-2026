"""
ConvNeXt Femto — Modern convolutional network (Liu et al., 2022)
~5.2 M parameters  |  input: 1 × 3 × 224 × 224  |  task: image classification

Architecture overview
---------------------
ConvNeXt updates the classic ResNet design using ideas from Vision Transformers:
depthwise 7×7 convolutions, inverted bottleneck blocks (wide MLP after narrow conv),
LayerNorm instead of BatchNorm, and GELU activations.  "Femto" is the smallest
variant with 5.2M parameters — a practical size for studying optimization overhead.

Key operators TVM will encounter
----------------------------------
  - DepthwiseConv2d (groups=channels) — the 7×7 spatial mixing layer
  - Pointwise Conv2d (1×1) — the channel-mixing layers in the inverted bottleneck
  - LayerNorm applied over channels (C, H, W) — note: not the standard batch axis
  - GELU activations

NOTE on LayerNorm axis
----------------------
ConvNeXt applies LayerNorm over the channel dimension of NCHW tensors.  TVM's
ONNX importer handles this correctly but it may generate per-element normalization
code; watch the output kernel for this.

NOTE on activations
-------------------
Standard ConvNeXt uses GELU.  The SubstituteSiLU pass will fire if students
trained a SiLU variant (GELU and SiLU are numerically close; some labs use them
interchangeably).

Dependencies
------------
    pip install timm torch

Usage
-----
    python models/convnext_femto.py --output models/convnext_femto.onnx
    python models/convnext_femto.py --pretrained --output models/convnext_femto.onnx

    python optimize.py --model models/convnext_femto.onnx \\
        --input-shape input:1,3,224,224 \\
        --config configs/optimized.json --output out/convnext_femto/

    python benchmark.py --model models/convnext_femto.onnx \\
        --input-shape input:1,3,224,224
"""

import argparse
import os

import torch
import timm


TIMM_NAME   = "convnext_femto"
INPUT_SHAPE = (1, 3, 224, 224)
PARAM_COUNT = "~5.2 M"


def export(args):
    print(f"Model      : {TIMM_NAME}  ({PARAM_COUNT} parameters)")
    print(f"Pretrained : {args.pretrained}")

    model = timm.create_model(TIMM_NAME, pretrained=args.pretrained)

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        state = state.get("model", state.get("state_dict", state))
        model.load_state_dict(state, strict=False)
        print(f"Checkpoint : {args.checkpoint}")

    model.eval()

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)

    dummy = torch.randn(*INPUT_SHAPE)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            args.output,
            opset_version=14,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Exported   : {args.output}  ({n_params / 1e6:.1f} M params, "
          f"{n_params * 4 / 1024**2:.1f} MB float32)")
    print()
    print("Optimize with:")
    print(f"  python optimize.py --model {args.output} "
          f"--input-shape input:{','.join(str(d) for d in INPUT_SHAPE)} "
          f"--config configs/optimized.json --output out/convnext_femto/")
    print()
    print("Benchmark fast SiLU accuracy:")
    print(f"  python benchmark.py --model {args.output} "
          f"--input-shape input:{','.join(str(d) for d in INPUT_SHAPE)}")


def main():
    p = argparse.ArgumentParser(
        description="Export ConvNeXt Femto to ONNX for TVM optimization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output",     default="models/convnext_femto.onnx")
    p.add_argument("--pretrained", action="store_true",
                   help="Download pretrained weights from timm")
    p.add_argument("--checkpoint", default=None, metavar="PATH")
    main_args = p.parse_args()
    export(main_args)


if __name__ == "__main__":
    main()
