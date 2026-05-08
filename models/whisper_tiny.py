"""
Whisper Tiny — OpenAI speech recognition model (Radford et al., 2022)
~39 M parameters total  |  task: speech-to-text transcription

Architecture overview
---------------------
Whisper is an encoder-decoder transformer:

  Encoder (18.9 M params)
  ├── 2× Conv1d stem (80 mel bins → 384 channels)
  ├── Sinusoidal positional embedding
  └── 4× Transformer encoder blocks (384 dim, 6 heads)
      Input:  [batch, 80, 3000]  (30-second mel spectrogram, 100 frames/sec)
      Output: [batch, 1500, 384]

  Decoder (20.1 M params)
  └── Autoregressive token-by-token generation (not suitable for static graphs)

Which part to export?
---------------------
By default this script exports the ENCODER ONLY (--mode encoder).

  encoder : The deployable part for embedded inference.  Takes a mel
            spectrogram and produces a fixed-size embedding.  A static
            ONNX graph, suitable for TVM AOT compilation.

  full    : Exports both encoder and decoder as one ONNX graph using
            the HuggingFace Optimum library (requires `pip install optimum`).
            The decoder uses dynamic sequence lengths so TVM's AOT executor
            cannot compile it directly; use this only for graph inspection.

NOTE on activations
-------------------
Whisper uses GELU.  The SubstituteSiLU pass will fire if students trained
a SiLU-variant Whisper (uncommon but possible).

Input shape (encoder): input_features  [1, 80, 3000]  float32
  80   = number of mel filterbank bins
  3000 = time frames for a 30-second clip at 100 frames/sec

For shorter clips, pad the mel spectrogram to 3000 frames before inference.

Dependencies
------------
    pip install transformers torch
    pip install optimum  # only needed for --mode full

Usage
-----
    # Export encoder only (default, recommended for TVM exercise)
    python models/whisper_tiny.py --output models/whisper_tiny_encoder.onnx

    # With downloaded weights (~150 MB)
    python models/whisper_tiny.py --pretrained --output models/whisper_tiny_encoder.onnx

    python optimize.py --model models/whisper_tiny_encoder.onnx \\
        --input-shape input_features:1,80,3000 \\
        --config configs/optimized.json --output out/whisper_tiny/

    python benchmark.py --model models/whisper_tiny_encoder.onnx \\
        --input-shape input_features:1,80,3000
"""

import argparse
import os


HF_NAME      = "openai/whisper-tiny"
INPUT_SHAPE  = (1, 80, 3000)
PARAM_COUNTS = {"encoder": "~18.9 M", "full": "~39 M"}


def export_encoder(args):
    import torch
    from transformers import WhisperModel

    print(f"Model      : {HF_NAME} encoder  ({PARAM_COUNTS['encoder']} parameters)")
    print(f"Pretrained : {args.pretrained}")

    if args.pretrained:
        model = WhisperModel.from_pretrained(HF_NAME)
    else:
        from transformers import WhisperConfig
        config  = WhisperConfig.from_pretrained(HF_NAME)
        model   = WhisperModel(config)

    encoder = model.encoder
    encoder.eval()

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)

    dummy = torch.randn(*INPUT_SHAPE)
    with torch.no_grad():
        torch.onnx.export(
            encoder,
            dummy,
            args.output,
            opset_version=14,
            input_names=["input_features"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_features":   {0: "batch"},
                "last_hidden_state": {0: "batch"},
            },
        )

    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"Exported   : {args.output}  ({n_params / 1e6:.1f} M params, "
          f"{n_params * 4 / 1024**2:.1f} MB float32)")
    print()
    print("Optimize with:")
    print(f"  python optimize.py --model {args.output} "
          f"--input-shape input_features:{','.join(str(d) for d in INPUT_SHAPE)} "
          f"--config configs/optimized.json --output out/whisper_tiny/")
    print()
    print("Benchmark fast SiLU accuracy:")
    print(f"  python benchmark.py --model {args.output} "
          f"--input-shape input_features:{','.join(str(d) for d in INPUT_SHAPE)}")


def export_full(args):
    """
    Export encoder + decoder using HuggingFace Optimum.
    The resulting model is useful for graph inspection but cannot be compiled
    with TVM's AOT executor due to dynamic decoder sequence lengths.
    """
    try:
        from optimum.exporters.onnx import main_export
    except ImportError:
        raise SystemExit(
            "optimum is required for --mode full.\n"
            "Install with: pip install optimum[exporters]"
        )

    out_dir = os.path.splitext(args.output)[0] + "_full/"
    os.makedirs(out_dir, exist_ok=True)

    main_export(
        model_name_or_path=HF_NAME,
        output=out_dir,
        task="automatic-speech-recognition",
        opset=14,
    )
    print(f"Exported full encoder+decoder to: {out_dir}")
    print("Note: decoder uses dynamic shapes — AOT compilation not supported.")


def main():
    p = argparse.ArgumentParser(
        description="Export Whisper Tiny to ONNX for TVM optimization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output",     default="models/whisper_tiny_encoder.onnx")
    p.add_argument("--mode",       choices=["encoder", "full"], default="encoder",
                   help="encoder: static ONNX for TVM AOT (recommended). "
                        "full: encoder+decoder via optimum (graph inspection only).")
    p.add_argument("--pretrained", action="store_true",
                   help="Download weights from HuggingFace (~150 MB)")
    args = p.parse_args()

    if args.mode == "encoder":
        export_encoder(args)
    else:
        export_full(args)


if __name__ == "__main__":
    main()
