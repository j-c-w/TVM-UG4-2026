"""
ConvNeXt Tiny — Modern convolutional network (Liu et al., 2022)
~28.6 M parameters  |  input: 1 × 3 × 224 × 224  |  task: image classification

Architecture overview
---------------------
The same block design as ConvNeXt Femto but ~5× wider and deeper:
  Stage 1: 3 blocks,  96 channels,  56×56
  Stage 2: 3 blocks, 192 channels,  28×28
  Stage 3: 9 blocks, 384 channels,  14×14
  Stage 4: 3 blocks, 768 channels,   7×7

Comparing ConvNeXt Femto and ConvNeXt Tiny is an excellent model-family
experiment: both have identical block structure, so changes in optimization
behavior (fusion rate, unroll overhead, quantization error) are purely a
function of channel count and layer depth.

Key operators TVM will encounter
----------------------------------
  - DepthwiseConv2d 7×7
  - Pointwise Conv2d 1×1 (wide: up to 768 → 3072 channels in the bottleneck)
  - LayerNorm over channels
  - GELU activations

Dependencies
------------
    pip install timm torch

Usage
-----
    python models/convnext_tiny.py --output models/convnext_tiny.onnx
    python models/convnext_tiny.py --pretrained --output models/convnext_tiny.onnx

    python optimize.py --model models/convnext_tiny.onnx \\
        --input-shape input:1,3,224,224 \\
        --config configs/optimized.json --output out/convnext_tiny/

    python benchmark.py --model models/convnext_tiny.onnx \\
        --input-shape input:1,3,224,224
"""

import argparse
import os

import torch
import timm


TIMM_NAME   = "convnext_tiny"
INPUT_SHAPE = (1, 3, 224, 224)
PARAM_COUNT = "~28.6 M"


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
          f"--config configs/optimized.json --output out/convnext_tiny/")
    print()
    print("Benchmark fast SiLU accuracy:")
    print(f"  python benchmark.py --model {args.output} "
          f"--input-shape input:{','.join(str(d) for d in INPUT_SHAPE)}")


def main():
    p = argparse.ArgumentParser(
        description="Export ConvNeXt Tiny to ONNX for TVM optimization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output",     default="models/convnext_tiny.onnx")
    p.add_argument("--pretrained", action="store_true",
                   help="Download pretrained weights from timm")
    p.add_argument("--checkpoint", default=None, metavar="PATH")
    main_args = p.parse_args()
    export(main_args)


if __name__ == "__main__":
    main()
