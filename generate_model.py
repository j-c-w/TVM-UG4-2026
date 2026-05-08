"""
Generate simple ONNX models of varying sizes for the TVM optimization exercises.

Two model families are available:

  mlp   – Multi-layer perceptron: Linear → activation stacked N times.
          Controlled by --depth (number of layers) and --width (hidden dim).
          Representative of small classifiers and embedding lookups on MCUs.

  conv  – Small convolutional network: Conv2D → activation stacked N times,
          then a global average pool and a linear classifier.
          Representative of keyword spotting / image classification pipelines.

The default activation is SiLU (--activation silu), matching the training
setup used in the exercises.  SiLU is emitted as Sigmoid + Mul in the ONNX
graph (opset 13 compatible); optimize.py automatically substitutes it with
the fast hard-sigmoid approximation at compile time.

Exercise 1 (exact parameters)
------------------------------
    python generate_model.py --type mlp --width 64 --depth 3 \\
        --input-size 32 --num-classes 10 --output models/mlp_64x3.onnx

Exercise 2 (model family — vary size and observe optimization trade-offs)
--------------------------------------------------------------------------
    for width in 32 64 128 256; do
        python generate_model.py --type mlp --width $width --depth 3 \\
            --input-size 32 --num-classes 10 \\
            --output models/mlp_${width}x3.onnx
    done

Questions to consider as the model grows:
  - How does operator fusion change the number of kernel calls?
  - At what model size does loop unrolling start to hurt code size?
  - How does int8 quantization affect the parameter footprint vs. float32?
  - Which march (armv7e-m vs armv6-m) changes the generated code and why?
"""

import argparse
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


# ---------------------------------------------------------------------------
# Activation helpers
# ---------------------------------------------------------------------------

def _activation_nodes(
    pre_name: str,
    post_name: str,
    activation: str,
    idx: int,
) -> list:
    """
    Return a list of ONNX nodes that apply `activation` to `pre_name`,
    writing the result to `post_name`.

    silu  – emitted as Sigmoid(x) followed by Mul(x, sigmoid_out).
            This is the standard opset-13 encoding of SiLU.  optimize.py
            recognises this pattern and replaces it with the fast approximation.
    relu  – single Relu node, kept for comparison experiments.
    """
    if activation == "relu":
        return [helper.make_node("Relu", [pre_name], [post_name])]
    elif activation == "silu":
        sig_name = f"_sig{idx}"
        return [
            helper.make_node("Sigmoid", [pre_name], [sig_name]),
            helper.make_node("Mul",     [pre_name, sig_name], [post_name]),
        ]
    else:
        raise ValueError(f"Unknown activation '{activation}'. Choose relu or silu.")


# ---------------------------------------------------------------------------
# ONNX graph builders
# ---------------------------------------------------------------------------

def make_mlp(
    input_size: int,
    width: int,
    depth: int,
    num_classes: int,
    activation: str = "silu",
) -> onnx.ModelProto:
    """
    Build:  x → [Linear(width) → activation] × depth → Linear(num_classes)

    Weight names are deterministic so that the same architecture always
    produces bit-identical parameters for reproducible experiments.
    """
    rng    = np.random.default_rng(seed=42)
    nodes  = []
    inits  = []
    in_dim = input_size

    x_name = "input"

    for i in range(depth):
        W = rng.standard_normal((width, in_dim)).astype(np.float32) * 0.1
        b = np.zeros(width, dtype=np.float32)

        W_name   = f"fc{i}_weight"
        b_name   = f"fc{i}_bias"
        gemm_out = f"fc{i}_out"
        act_out  = f"act{i}_out"

        inits += [numpy_helper.from_array(W, name=W_name),
                  numpy_helper.from_array(b, name=b_name)]

        nodes.append(helper.make_node("Gemm", [x_name, W_name, b_name], [gemm_out], transB=1))
        nodes += _activation_nodes(gemm_out, act_out, activation, i)

        x_name = act_out
        in_dim = width

    # Final classifier head (no activation)
    W_out = rng.standard_normal((num_classes, in_dim)).astype(np.float32) * 0.1
    b_out = np.zeros(num_classes, dtype=np.float32)
    inits += [numpy_helper.from_array(W_out, name="fc_out_weight"),
              numpy_helper.from_array(b_out,  name="fc_out_bias")]
    nodes.append(helper.make_node(
        "Gemm", [x_name, "fc_out_weight", "fc_out_bias"], ["output"], transB=1
    ))

    graph = helper.make_graph(
        nodes,
        "mlp",
        inputs=[helper.make_tensor_value_info("input",  TensorProto.FLOAT, [1, input_size])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, num_classes])],
        initializer=inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def make_conv(
    input_channels: int,
    width: int,
    depth: int,
    num_classes: int,
    image_size: int = 16,
    activation: str = "silu",
) -> onnx.ModelProto:
    """
    Build:  x → [Conv2D(width, 3×3) → activation] × depth → GlobalAvgPool → Linear(num_classes)

    width      : number of output channels per conv layer
    depth      : number of conv blocks
    image_size : spatial H=W of input (kept small for MCU memory budgets)
    """
    rng   = np.random.default_rng(seed=42)
    nodes = []
    inits = []
    in_ch = input_channels
    x_name = "input"

    for i in range(depth):
        W = rng.standard_normal((width, in_ch, 3, 3)).astype(np.float32) * 0.1
        b = np.zeros(width, dtype=np.float32)

        W_name   = f"conv{i}_weight"
        b_name   = f"conv{i}_bias"
        conv_out = f"conv{i}_out"
        act_out  = f"act{i}_out"

        inits += [numpy_helper.from_array(W, name=W_name),
                  numpy_helper.from_array(b, name=b_name)]

        nodes.append(helper.make_node("Conv", [x_name, W_name, b_name], [conv_out],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes += _activation_nodes(conv_out, act_out, activation, i)

        x_name = act_out
        in_ch  = width

    # Global average pool → flatten → classifier
    nodes.append(helper.make_node("GlobalAveragePool", [x_name], ["gap_out"]))
    nodes.append(helper.make_node("Flatten", ["gap_out"], ["flat_out"], axis=1))

    W_cls = rng.standard_normal((num_classes, width)).astype(np.float32) * 0.1
    b_cls = np.zeros(num_classes, dtype=np.float32)
    inits += [numpy_helper.from_array(W_cls, name="cls_weight"),
              numpy_helper.from_array(b_cls,  name="cls_bias")]
    nodes.append(helper.make_node(
        "Gemm", ["flat_out", "cls_weight", "cls_bias"], ["output"], transB=1
    ))

    graph = helper.make_graph(
        nodes,
        "conv",
        inputs=[helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [1, input_channels, image_size, image_size]
        )],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, num_classes])],
        initializer=inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Generate ONNX models of varying sizes for TVM optimization exercises.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--type",         choices=["mlp", "conv"], default="mlp",
                   help="Model family")
    p.add_argument("--activation",   choices=["silu", "relu"], default="silu",
                   help="Hidden layer activation.  silu matches training; relu is a baseline.")
    p.add_argument("--width",        type=int, default=64,
                   help="Hidden dim (MLP) or channel count (Conv)")
    p.add_argument("--depth",        type=int, default=3,
                   help="Number of hidden layers / conv blocks")
    p.add_argument("--input-size",   type=int, default=32,
                   help="Input feature dimension (MLP) or spatial size (Conv)")
    p.add_argument("--input-channels", type=int, default=1,
                   help="Input channel count (Conv only)")
    p.add_argument("--num-classes",  type=int, default=10,
                   help="Number of output classes")
    p.add_argument("--output",       default="model.onnx",
                   help="Output .onnx path")
    args = p.parse_args()

    import os
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)

    act_label = args.activation.upper()

    if args.type == "mlp":
        model = make_mlp(
            input_size=args.input_size,
            width=args.width,
            depth=args.depth,
            num_classes=args.num_classes,
            activation=args.activation,
        )
        param_count = (
            args.input_size * args.width + args.width          # first layer
            + (args.depth - 1) * (args.width * args.width + args.width)  # hidden
            + args.width * args.num_classes + args.num_classes            # head
        )
        arch = (f"input({args.input_size}) → "
                f"[Linear({args.width})→{act_label}] × {args.depth} → "
                f"Linear({args.num_classes})")
        input_shape_hint = f"--input-shape input:1,{args.input_size}"
    else:
        model = make_conv(
            input_channels=args.input_channels,
            width=args.width,
            depth=args.depth,
            num_classes=args.num_classes,
            image_size=args.input_size,
            activation=args.activation,
        )
        param_count = (
            args.input_channels * args.width * 9 + args.width        # first conv
            + (args.depth - 1) * (args.width * args.width * 9 + args.width)  # rest
            + args.width * args.num_classes + args.num_classes        # head
        )
        arch = (f"input(1×{args.input_channels}×{args.input_size}×{args.input_size}) "
                f"→ [Conv({args.width},3×3)→{act_label}] × {args.depth} "
                f"→ GAP → Linear({args.num_classes})")
        input_shape_hint = f"--input-shape input:1,{args.input_channels},{args.input_size},{args.input_size}"

    onnx.checker.check_model(model)
    onnx.save(model, args.output)

    print(f"Saved : {args.output}")
    print(f"Arch  : {arch}")
    print(f"Params: ~{param_count:,} floats  ({param_count * 4 / 1024:.1f} KB float32,"
          f"  {param_count / 1024:.1f} KB int8)")
    print()
    print("Run the optimizer with:")
    print(f"  python optimize.py --model {args.output} {input_shape_hint} [optimization flags]")


if __name__ == "__main__":
    main()
