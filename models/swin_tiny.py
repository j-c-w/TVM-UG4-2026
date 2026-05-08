"""
Swin Transformer Tiny — Shifted Window Transformer (Liu et al., 2021)
~28 M parameters  |  input: 1 × 3 × 224 × 224  |  task: image classification / backbone

Architecture overview
---------------------
A hierarchical transformer that computes attention within local windows (7×7)
rather than globally, and shifts those windows between layers to allow
cross-window communication.  Four stages progressively downsample the feature
map (56²→28²→14²→7²), producing a pyramid of representations suitable as a
backbone for detection and segmentation.

Key operators TVM will encounter
----------------------------------
  - Window partition / reverse — reshape + gather operations
  - Relative position bias — small learned bias tables indexed per head
  - GELU activations in MLP blocks
  - LayerNorm throughout (no BatchNorm)
  - Batched matmul in attention (qkv projection + attn weights)

NOTE on activations
-------------------
Standard Swin uses GELU.  If students trained a SiLU variant, pass their
checkpoint via --checkpoint and the SubstituteSiLU pass in optimize.py will
handle the substitution.

NOTE on dynamic shapes
----------------------
Swin's window partition is sensitive to the input resolution.  The ONNX
export fixes the spatial size at 224×224.  Use the same size in optimize.py.

Dependencies
------------
    pip install timm torch

Usage
-----
    python models/swin_tiny.py --output models/swin_tiny.onnx
    python models/swin_tiny.py --pretrained --output models/swin_tiny.onnx

    python optimize.py --model models/swin_tiny.onnx \\
        --input-shape input:1,3,224,224 \\
        --config configs/optimized.json --output out/swin_tiny/

    python benchmark.py --model models/swin_tiny.onnx \\
        --input-shape input:1,3,224,224
"""

import argparse
import os

import torch
import timm


TIMM_NAME   = "swin_tiny_patch4_window7_224"
INPUT_SHAPE = (1, 3, 224, 224)
PARAM_COUNT = "~28 M"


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

    # Swin uses torch.roll and advanced indexing; set training=False in
    # forward to disable any stochastic depth paths before tracing.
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
          f"--config configs/optimized.json --output out/swin_tiny/")
    print()
    print("Benchmark fast SiLU accuracy:")
    print(f"  python benchmark.py --model {args.output} "
          f"--input-shape input:{','.join(str(d) for d in INPUT_SHAPE)}")


def main():
    p = argparse.ArgumentParser(
        description="Export Swin Transformer Tiny to ONNX for TVM optimization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output",     default="models/swin_tiny.onnx")
    p.add_argument("--pretrained", action="store_true",
                   help="Download ImageNet-pretrained weights from timm")
    p.add_argument("--checkpoint", default=None, metavar="PATH")
    main_args = p.parse_args()
    export(main_args)


if __name__ == "__main__":
    main()
