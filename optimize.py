"""
TVM optimization pipeline for ARM Cortex-M (baremetal C output).

Loads an ONNX model, applies the requested Relay- and TIR-level optimizations,
compiles via the AOT executor, and writes a directory of C source files that
can be cross-compiled with arm-none-eabi-gcc.

Usage
-----
    python optimize.py --model model.onnx \\
        --input-shape input:1,8 \\
        --opt-level 3 \\
        --fuse-ops \\
        --alter-layout \\
        --unroll-loops --max-unroll 16 \\
        --march armv7e-m \\
        --output out/

    # Or load all flags from a JSON config:
    python optimize.py --model model.onnx --config configs/quantized.json

Generated files
---------------
    out/
      codegen/host/src/default_lib0.c   # AOT entrypoint: tvmgen_default_run()
      codegen/host/src/default_lib1.c   # Operator kernel implementations
      runtime/include/                  # TVM CRT headers (needed at compile time)
      runtime/src/                      # TVM CRT sources  (needed at compile time)

To cross-compile (example for Cortex-M4 with FPU):
    arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 \\
        -Iout/runtime/include \\
        out/codegen/host/src/*.c        \\
        $(find out/runtime/src -name '*.c') \\
        your_main.c -o firmware.elf
"""

import argparse
import json
import os
import sys
import tarfile
import shutil

import numpy as np
import onnx
import tvm
import tvm.relay as relay
from tvm.relay.backend import Executor, Runtime
from tvm.relay import transform

from custom_ops import SubstituteSiLU, SubstituteGELU


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_shape(spec: str) -> tuple[str, list[int]]:
    """Parse 'name:d0,d1,...' into (name, [d0, d1, ...])."""
    try:
        name, dims = spec.split(":")
        return name, [int(d) for d in dims.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Bad --input-shape '{spec}'. Expected format: name:d0,d1,..."
        )


def load_onnx(model_path: str, input_shapes: dict[str, list[int]]):
    """Load an ONNX model and convert to Relay IR."""
    print(f"[1/4] Loading ONNX model: {model_path}")
    onnx_model = onnx.load(model_path)

    # If no shapes were provided, infer from the ONNX model's static dims.
    shape_dict = {}
    for inp in onnx_model.graph.input:
        name = inp.name
        if name in input_shapes:
            shape_dict[name] = input_shapes[name]
        else:
            dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            if all(d > 0 for d in dims):
                shape_dict[name] = dims
            else:
                print(
                    f"  WARNING: input '{name}' has dynamic dims {dims}. "
                    "Pass --input-shape to set them explicitly."
                )

    mod, params = relay.frontend.from_onnx(onnx_model, shape_dict)
    print(f"  Inputs  : {shape_dict}")
    print(f"  Params  : {sum(np.prod(v.shape) for v in params.values()):,} weights")
    return mod, params


# ---------------------------------------------------------------------------
# Relay-level optimizations
# ---------------------------------------------------------------------------

def relay_optimize(mod, params, cfg: dict):
    """
    Apply Relay IR passes according to cfg.

    Relay passes work on the high-level graph (operators + data flow) before
    lowering to TIR.  The key knobs are:

      opt_level     – controls how many built-in passes TVM runs automatically
                      (0 = none, 3 = all standard passes).
      fuse_ops      – merge sequences of operators into a single fused kernel,
                      reducing memory bandwidth by keeping intermediate tensors
                      in registers/cache.
      fuse_opt_level – aggressiveness of fusion (0–4).  Higher levels fuse more
                      but can make the kernel harder to read.
      alter_layout  – rewrite data layouts (e.g. NCHW→NHWC) to match what the
                      target backend can compute most efficiently.
      quantize      – convert float32 weights and activations to int8/int32,
                      shrinking model size and replacing fp ops with integer ops.
    """
    print("[2/4] Applying Relay optimizations")

    opt_level  = cfg.get("opt_level", 0)
    fuse_ops   = cfg.get("fuse_ops", False)
    fuse_level = cfg.get("fuse_opt_level", 2)
    alter_lay  = cfg.get("alter_layout", False)
    do_quant   = cfg.get("quantize", False)

    passes = [
        transform.InferType(),
        # Replace SiLU and GELU with their fast hard-sigmoid / hard-GELU
        # approximations before FuseOps, so the new elementwise ops are
        # visible to the fusion pass and can be merged with adjacent layers.
        SubstituteSiLU(),
        SubstituteGELU(),
        transform.FoldConstant(),          # fold constants introduced by approximations
        transform.EliminateCommonSubexpr(), # deduplicate identical computations
        transform.SimplifyInference(),     # fold BN/dropout into adjacent ops
    ]
    print("  Activation subst: ON   (SiLU → hard-sigmoid, GELU → hard-GELU)")

    if fuse_ops:
        passes.append(transform.FuseOps(fuse_opt_level=fuse_level))
        print(f"  Fusion          : ON  (fuse_opt_level={fuse_level})")
    else:
        print("  Fusion          : OFF")

    if alter_lay:
        passes.append(transform.AlterOpLayout())
        print("  Layout opt      : ON")
    else:
        print("  Layout opt      : OFF")

    seq = transform.Sequential(passes)
    with tvm.transform.PassContext(opt_level=opt_level):
        mod = seq(mod)

    if do_quant:
        mod = _quantize(mod, params, cfg)
    else:
        print("  Quantization    : OFF  (float32)")

    return mod, params


def _quantize(mod, params, cfg: dict):
    """Post-training quantization: float32 → int8 weights, int32 accumulator."""
    from tvm.relay import quantize as qtz

    global_scale = cfg.get("global_scale", 8.0)
    qconfig = qtz.qconfig(
        calibrate_mode="global_scale",
        global_scale=global_scale,
        weight_scale="power2",
        round_for_shift=True,
        dtype_input="int8",
        dtype_weight="int8",
        dtype_activation="int32",
        do_simulation=False,
    )
    with qconfig:
        mod = qtz.quantize(mod, params)

    print(f"  Quantization    : ON   (int8, global_scale={global_scale})")
    return mod


# ---------------------------------------------------------------------------
# TIR-level optimizations + codegen
# ---------------------------------------------------------------------------

def build_aot(mod, params, cfg: dict):
    """
    Lower Relay IR → TIR → C source via the AOT executor.

    TIR passes work on the low-level loop nests that implement each operator.
    The key knob exposed here is:

      unroll_loops   – fully unroll small loops.  On Cortex-M this trades code
                       size for speed by eliminating branch overhead and letting
                       the compiler pipeline instructions across iterations.
      max_unroll     – maximum trip count a loop must have before TVM refuses to
                       unroll it (prevents code-size blowup on large loops).

    The AOT executor generates a single C function  tvmgen_default_run()  that
    calls each operator kernel in order.  There is no dynamic dispatch or heap
    allocation, making it suitable for baremetal targets.

    -link-params=1 embeds the model weights directly into the C source so the
    firmware does not need a separate parameter load from flash.
    """
    print("[3/4] Building for ARM Cortex-M (AOT executor)")

    march       = cfg.get("march", "armv7e-m")
    opt_level   = cfg.get("opt_level", 0)
    unroll      = cfg.get("unroll_loops", False)
    max_unroll  = cfg.get("max_unroll", 8)

    # -link-params=1  : embed weights in generated C
    # -keys=arm_cpu   : selects ARM-specific schedule hints where available
    target = tvm.target.Target(
        f"c -keys=arm_cpu -march={march} -link-params=1"
    )

    # AOT + C runtime = fully static dispatch, no heap, no dynamic loading
    runtime  = Runtime("crt")
    executor = Executor("aot", {"interface-api": "c", "unpacked-api": True})

    pass_config = {
        "tir.disable_vectorize": True,   # M-class has no SIMD (except DSP/MVE)
        "tir.UnrollLoop": {
            "auto_max_step": max_unroll if unroll else 0,
            "explicit_unroll": unroll,
        },
    }

    if unroll:
        print(f"  Loop unrolling  : ON   (max_unroll={max_unroll})")
    else:
        print("  Loop unrolling  : OFF")
    print(f"  Target          : {target}")

    with tvm.transform.PassContext(opt_level=opt_level, config=pass_config):
        lib = relay.build(
            mod,
            target=target,
            runtime=runtime,
            executor=executor,
            params=params,
        )

    return lib


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_c(lib, output_dir: str):
    """
    Write the compiled library to output_dir as C source files.

    The directory layout mirrors what arm-none-eabi-gcc expects:
      codegen/host/src/  – generated C (operator kernels + AOT runner)
      runtime/           – TVM CRT headers and sources needed at compile time
    """
    print(f"[4/4] Exporting C source to: {output_dir}")

    os.makedirs(output_dir, exist_ok=True)
    tar_path = os.path.join(output_dir, "_model.tar")

    lib.export_library(tar_path)

    with tarfile.open(tar_path) as tar:
        tar.extractall(output_dir)
    os.remove(tar_path)

    # Report what was generated
    c_files = []
    for root, _, files in os.walk(output_dir):
        for f in files:
            if f.endswith(".c") or f.endswith(".h"):
                c_files.append(os.path.relpath(os.path.join(root, f), output_dir))

    print("  Generated files:")
    for f in sorted(c_files):
        print(f"    {f}")

    print()
    print("To cross-compile (Cortex-M4 with FPU example):")
    print(f"  arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 \\")
    print(f"      -I{output_dir}/runtime/include \\")
    print(f"      {output_dir}/codegen/host/src/*.c \\")
    print(f"      $(find {output_dir}/runtime/src -name '*.c') \\")
    print(f"      your_main.c -o firmware.elf")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_config(args) -> dict:
    """Merge JSON config file (if any) with CLI flags. CLI takes precedence."""
    cfg = {}
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)

    # CLI flags override config file values
    overrides = {
        "opt_level":      args.opt_level,
        "fuse_ops":       args.fuse_ops      or cfg.get("fuse_ops", False),
        "fuse_opt_level": args.fuse_level,
        "alter_layout":   args.alter_layout  or cfg.get("alter_layout", False),
        "quantize":       args.quantize      or cfg.get("quantize", False),
        "global_scale":   args.global_scale,
        "unroll_loops":   args.unroll_loops  or cfg.get("unroll_loops", False),
        "max_unroll":     args.max_unroll,
        "march":          args.march,
    }
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def main():
    p = argparse.ArgumentParser(
        description="Compile an ONNX model to C for ARM Cortex-M via TVM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",        required=True, help="Path to input .onnx file")
    p.add_argument("--output",       default="output", help="Directory for generated C")
    p.add_argument("--config",       default=None,  help="JSON config file (see configs/)")
    p.add_argument("--input-shape",  action="append", default=[], metavar="NAME:D0,D1,...",
                   type=parse_shape,
                   help="Override input shape, e.g. --input-shape input:1,8")

    relay_group = p.add_argument_group("Relay-level optimizations")
    relay_group.add_argument("--opt-level",    type=int,   default=0, choices=[0,1,2,3],
                             help="TVM pass manager optimization level")
    relay_group.add_argument("--fuse-ops",     action="store_true", help="Enable operator fusion")
    relay_group.add_argument("--fuse-level",   type=int,   default=2, choices=[0,1,2,3,4],
                             help="Fusion aggressiveness (requires --fuse-ops)")
    relay_group.add_argument("--alter-layout", action="store_true", help="Enable layout rewriting")
    relay_group.add_argument("--quantize",     action="store_true", help="Enable int8 quantization")
    relay_group.add_argument("--global-scale", type=float, default=8.0,
                             help="Global activation scale for quantization")

    tir_group = p.add_argument_group("TIR-level optimizations")
    tir_group.add_argument("--unroll-loops", action="store_true", help="Enable loop unrolling")
    tir_group.add_argument("--max-unroll",   type=int, default=8,
                           help="Max loop trip count to unroll (requires --unroll-loops)")

    target_group = p.add_argument_group("Target")
    target_group.add_argument("--march", default="armv7e-m",
                              choices=["armv6-m", "armv7-m", "armv7e-m", "armv8-m.main"],
                              help="ARM architecture (M0=armv6-m, M3=armv7-m, M4/M7=armv7e-m, M33=armv8-m.main)")

    args = p.parse_args()
    cfg  = build_config(args)

    print("=" * 60)
    print("TVM Cortex-M Optimization Pipeline")
    print("=" * 60)

    input_shapes = dict(args.input_shape)
    mod, params  = load_onnx(args.model, input_shapes)
    mod, params  = relay_optimize(mod, params, cfg)
    lib          = build_aot(mod, params, cfg)
    export_c(lib, args.output)

    print()
    print("Done.")


if __name__ == "__main__":
    main()
