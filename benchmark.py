"""
Accuracy benchmark: exact activations (ONNX Runtime) vs fast approximations (TVM, CPU).

Quantifies the numerical error introduced by replacing:
  SiLU  → fast_silu  = x * clamp(0.2x + 0.5, 0, 1)
  GELU  → fast_gelu  = x * clamp(x/6  + 0.5, 0, 1)

Both substitutions are applied together, matching what optimize.py does at
compile time.  The benchmark runs entirely on the host CPU so no embedded
hardware is required.

What is measured
----------------
For N random input samples the script reports:

  MAE           Mean Absolute Error across all output elements.
                Primary accuracy metric — how far off is each number?

  Max AE        Worst-case single-element error across all samples.
                Important for safety-critical outputs.

  Mean rel err  Mean |ref - fast| / (|ref| + eps).
                Puts MAE in context of the typical output magnitude.

  Cosine sim    Mean cosine similarity between reference and fast output
                vectors.  Values close to 1.0 mean the outputs agree in
                direction even if they differ in magnitude.

  Argmax agree  Fraction of samples where argmax(reference) == argmax(fast).
                For classifiers: does the predicted class change?

Interpretation guidance
-----------------------
  MAE < 0.01   : Negligible impact on classification decisions.
  MAE 0.01-0.1 : Worth checking argmax agreement; likely fine for coarse tasks.
  MAE > 0.1    : Check whether the model was actually trained with SiLU.

Usage
-----
    python benchmark.py --model model.onnx --input-shape input:1,32

    # More samples for stable statistics
    python benchmark.py --model model.onnx --input-shape input:1,32 --n-samples 5000

    # Conv model
    python benchmark.py --model models/conv.onnx \\
        --input-shape input:1,1,16,16 --n-samples 500
"""

import argparse
import sys

import numpy as np
import onnx
import onnxruntime as ort
import tvm
import tvm.relay as relay
from tvm.contrib import graph_executor
from tvm.relay.backend import Executor

from custom_ops import SubstituteSiLU, SubstituteGELU
from tvm.relay import transform


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_shape(spec: str) -> tuple[str, list[int]]:
    try:
        name, dims = spec.split(":")
        return name, [int(d) for d in dims.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Bad --input-shape '{spec}'. Expected format: name:d0,d1,..."
        )


def load_and_substitute(model_path: str, input_shapes: dict) -> tuple:
    """Load ONNX model, apply fast SiLU substitution, return (mod, params)."""
    onnx_model = onnx.load(model_path)
    mod, params = relay.frontend.from_onnx(onnx_model, input_shapes)

    passes = transform.Sequential([
        transform.InferType(),
        SubstituteSiLU(),    # SiLU  → x * clamp(0.2x + 0.5, 0, 1)
        SubstituteGELU(),    # GELU  → x * clamp(x/6 + 0.5,  0, 1)
        transform.FoldConstant(),
        transform.InferType(),
    ])
    with tvm.transform.PassContext(opt_level=0):
        mod = passes(mod)

    return mod, params


def build_tvm_cpu(mod, params) -> graph_executor.GraphModule:
    """Compile the (already-substituted) Relay module for the host CPU."""
    target = tvm.target.Target("llvm")
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    dev    = tvm.cpu(0)
    return graph_executor.GraphModule(lib["default"](dev))


def build_ort_session(model_path: str) -> ort.InferenceSession:
    """Create an ONNX Runtime session (true SiLU reference)."""
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(model_path, sess_options=opts,
                                providers=["CPUExecutionProvider"])


def random_inputs(
    input_shapes: dict[str, list[int]],
    n: int,
    rng: np.random.Generator,
) -> list[dict[str, np.ndarray]]:
    """Generate N random float32 input batches."""
    return [
        {name: rng.standard_normal(shape).astype(np.float32)
         for name, shape in input_shapes.items()}
        for _ in range(n)
    ]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.ravel().astype(np.float64)
    b_flat = b.ravel().astype(np.float64)
    denom  = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if denom < 1e-12:
        return 1.0
    return float(np.dot(a_flat, b_flat) / denom)


def run_benchmark(
    ort_session:   ort.InferenceSession,
    tvm_module:    graph_executor.GraphModule,
    input_shapes:  dict[str, list[int]],
    n_samples:     int,
    rng:           np.random.Generator,
) -> dict:
    samples = random_inputs(input_shapes, n_samples, rng)

    abs_errors    = []
    rel_errors    = []
    cosine_sims   = []
    argmax_agree  = []

    input_name = next(iter(input_shapes))  # assume single input

    for inp in samples:
        # Reference: true SiLU via ONNX Runtime
        ref_out = ort_session.run(None, inp)[0]

        # Fast SiLU: TVM CPU executor
        tvm_module.set_input(input_name, inp[input_name])
        tvm_module.run()
        fast_out = tvm_module.get_output(0).numpy()

        ae = np.abs(ref_out - fast_out)
        abs_errors.append(ae)
        rel_errors.append(ae / (np.abs(ref_out) + 1e-7))
        cosine_sims.append(cosine_similarity(ref_out, fast_out))

        if ref_out.ndim >= 2:  # classification outputs
            argmax_agree.append(
                int(np.argmax(ref_out, axis=-1) == np.argmax(fast_out, axis=-1))
            )

    all_ae = np.concatenate([e.ravel() for e in abs_errors])
    all_re = np.concatenate([e.ravel() for e in rel_errors])

    results = {
        "n_samples":      n_samples,
        "mae":            float(np.mean(all_ae)),
        "max_ae":         float(np.max(all_ae)),
        "mean_rel_err":   float(np.mean(all_re)),
        "cosine_sim":     float(np.mean(cosine_sims)),
    }
    if argmax_agree:
        results["argmax_agreement"] = float(np.mean(argmax_agree))

    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(results: dict, input_shapes: dict) -> None:
    print()
    print("=" * 50)
    print("Accuracy Report: exact activations vs fast approximations")
    print("  SiLU → hard-sigmoid  |  GELU → hard-GELU")
    print("=" * 50)
    print(f"  Samples      : {results['n_samples']}")
    print(f"  Input shapes : {input_shapes}")
    print()
    print(f"  MAE          : {results['mae']:.6f}")
    print(f"  Max AE       : {results['max_ae']:.6f}")
    print(f"  Mean rel err : {results['mean_rel_err']:.4%}")
    print(f"  Cosine sim   : {results['cosine_sim']:.6f}")
    if "argmax_agreement" in results:
        print(f"  Argmax agree : {results['argmax_agreement']:.2%}")
    print()

    # Interpretation hint
    mae = results["mae"]
    if mae < 0.01:
        verdict = "Negligible — fast SiLU is a safe replacement for this model."
    elif mae < 0.1:
        verdict = "Moderate — check argmax agreement; likely acceptable for most tasks."
    else:
        verdict = "High — verify the model was trained with SiLU and recheck quantization settings."
    print(f"  Interpretation: {verdict}")
    print("=" * 50)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Benchmark accuracy of fast SiLU vs true SiLU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",       required=True,
                   help="Path to ONNX model (trained with SiLU)")
    p.add_argument("--input-shape", action="append", default=[],
                   metavar="NAME:D0,D1,...", type=parse_shape,
                   help="Input shape, e.g. --input-shape input:1,32")
    p.add_argument("--n-samples",   type=int, default=1000,
                   help="Number of random input samples to evaluate")
    p.add_argument("--seed",        type=int, default=0,
                   help="RNG seed for reproducibility")
    args = p.parse_args()

    input_shapes = dict(args.input_shape)
    if not input_shapes:
        print("ERROR: --input-shape is required.", file=sys.stderr)
        p.print_help()
        sys.exit(1)

    rng = np.random.default_rng(seed=args.seed)

    print(f"Loading model      : {args.model}")
    print(f"Input shapes       : {input_shapes}")
    print(f"Samples            : {args.n_samples}")
    print()

    print("Building reference (ONNX Runtime, true SiLU)...")
    ort_session = build_ort_session(args.model)

    print("Building fast model (TVM CPU, fast SiLU)...")
    mod, params = load_and_substitute(args.model, input_shapes)
    tvm_module  = build_tvm_cpu(mod, params)

    print(f"Running {args.n_samples} samples...")
    results = run_benchmark(ort_session, tvm_module, input_shapes,
                            args.n_samples, rng)
    print_report(results, input_shapes)


if __name__ == "__main__":
    main()
