"""
ViT Tiny — Vision Transformer (Dosovitskiy et al., 2020)
~9.7 M parameters  |  input: 1 × 3 × 224 × 224  |  task: image classification

Architecture overview
---------------------
Images are split into 16×16 patches (14×14 = 196 patches for a 224px image).
Each patch is projected to a 192-dim embedding, a [CLS] token is prepended,
and the sequence is processed by 12 Transformer encoder blocks.

Key operators TVM will encounter
---------------------------------
  - GELU activations in the MLP blocks
  - Multi-head self-attention (batched matmul + softmax)
  - LayerNorm (instead of BatchNorm — no running stats, computed per sample)
  - Dense (Gemm) projections

NOTE on activations
-------------------
The standard ViT uses GELU.  If your students trained a SiLU variant,
load their checkpoint with `--checkpoint path/to/weights.pth` and the
SubstituteSiLU pass in optimize.py will handle the substitution automatically.

Dependencies
------------
    pip install timm torch

Usage
-----
    # Random weights (sufficient for the TVM optimization exercise)
    python models/vit_tiny.py --output models/vit_tiny.onnx

    # Pretrained ImageNet weights (~44 MB download)
    python models/vit_tiny.py --pretrained --output models/vit_tiny.onnx

    # Then optimize:
    python optimize.py --model models/vit_tiny.onnx \\
        --input-shape input:1,3,224,224 \\
        --config configs/optimized.json --output out/vit_tiny/

    # Benchmark fast SiLU (only meaningful if model was trained with SiLU):
    python benchmark.py --model models/vit_tiny.onnx \\
        --input-shape input:1,3,224,224
"""

import argparse
import os

import torch
import timm


TIMM_NAME  = "vit_tiny_patch16_224"
INPUT_SHAPE = (1, 3, 224, 224)
PARAM_COUNT = "~9.7 M"


def export(args):
    print(f"Model      : {TIMM_NAME}  ({PARAM_COUNT} parameters)")
    print(f"Pretrained : {args.pretrained}")

    model = timm.create_model(TIMM_NAME, pretrained=args.pretrained)

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        # Handle common checkpoint formats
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
          f"--config configs/optimized.json --output out/vit_tiny/")
    print()
    print("Benchmark fast SiLU accuracy:")
    print(f"  python benchmark.py --model {args.output} "
          f"--input-shape input:{','.join(str(d) for d in INPUT_SHAPE)}")


def main():
    p = argparse.ArgumentParser(
        description="Export ViT Tiny to ONNX for TVM optimization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output",     default="models/vit_tiny.onnx",
                   help="Output ONNX path")
    p.add_argument("--pretrained", action="store_true",
                   help="Download ImageNet-pretrained weights from timm")
    p.add_argument("--checkpoint", default=None, metavar="PATH",
                   help="Load weights from a local .pth checkpoint")
    main_args = p.parse_args()
    export(main_args)


if __name__ == "__main__":
    main()
