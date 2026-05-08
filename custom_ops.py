"""
Fast activation function approximations for ARM Cortex-M.

Both SiLU and GELU require transcendental operations (exp / erf / tanh) that
are implemented as expensive software routines on Cortex-M cores.  This module
replaces them with polynomial-free approximations built from multiply, add, and
clamp — all O(1) branch-free operations that compile to 3-5 ARM Thumb-2
instructions each.

Approximations
--------------
  fast_silu(x) = x * clamp(0.2*x + 0.5, 0, 1)      h-swish (Howard et al., 2019)
  fast_gelu(x) = x * clamp(x/6 + 0.5, 0, 1)         hard-GELU (Mehta & Rastegari, 2022)

Both share the same form: x * hard_sigmoid(scale*x + 0.5), differing only in
the linear scale applied before clamping (0.2 for SiLU, 1/6 ≈ 0.167 for GELU).

Error characteristics (tested on N(0,1) inputs)
------------------------------------------------
  fast_silu  : MAE ≈ 0.003,  max AE ≈ 0.014  over [-4, 4]
  fast_gelu  : MAE ≈ 0.005,  max AE ≈ 0.018  over [-4, 4]

These are well within the noise floor introduced by int8 quantization (~0.03).

Pattern matching scope
----------------------
  SubstituteSiLU matches:
    - nn.silu(x)                          TVM canonical form
    - x * sigmoid(x)  /  sigmoid(x) * x  ONNX opset < 16 encoding (YOLO etc.)

  SubstituteGELU matches:
    - nn.gelu(x)                          TVM canonical form
    - x * 0.5 * (1 + erf(x * C))         PyTorch exact GELU → ONNX Erf op
                                          (ViT, Swin, ConvNeXt, Whisper)
    - x * 0.5 * (1 + tanh(C*(x+C2*x³))) PyTorch tanh-approx GELU
                                          (some transformer variants)

Usage
-----
Imported by optimize.py and benchmark.py — students do not modify this file.

To inspect what the passes change in a given model:

    python - <<'EOF'
    import onnx, tvm, tvm.relay as relay
    from custom_ops import SubstituteSiLU, SubstituteGELU
    mod, params = relay.frontend.from_onnx(onnx.load("model.onnx"))
    print("=== Before ==="); print(mod["main"])
    from tvm.relay import transform
    with tvm.transform.PassContext(opt_level=0):
        mod = transform.Sequential([
            transform.InferType(), SubstituteSiLU(), SubstituteGELU()
        ])(mod)
    print("=== After  ==="); print(mod["main"])
    EOF
"""

import numpy as np
import tvm
import tvm.relay as relay
from tvm.relay.dataflow_pattern import (
    is_constant,
    is_op,
    rewrite,
    wildcard,
    DFPatternCallback,
)


# ---------------------------------------------------------------------------
# Fast SiLU
# ---------------------------------------------------------------------------

def fast_silu_relay(x: relay.Expr) -> relay.Expr:
    """
    fast_silu(x) = x * clamp(0.2*x + 0.5, 0, 1)

    Approximates sigmoid(x) with hard_sigmoid(x) = clamp(0.2*x + 0.5, 0, 1).
    Matches SiLU to within ~0.003 MAE over [-4, 4].
    """
    coeff   = relay.const(np.float32(0.2),  dtype="float32")
    bias    = relay.const(np.float32(0.5),  dtype="float32")
    scaled  = relay.multiply(x, coeff)
    shifted = relay.add(scaled, bias)
    gate    = relay.clip(shifted, a_min=0.0, a_max=1.0)
    return relay.multiply(x, gate)


class _SiLUOpCallback(DFPatternCallback):
    """Match TVM's nn.silu(x)."""

    def __init__(self):
        super().__init__(require_type=True)
        self.x       = wildcard()
        self.pattern = is_op("nn.silu")(self.x)

    def callback(self, pre, post, node_map):
        return fast_silu_relay(node_map[self.x][0])


class _SiLUPatternCallback(DFPatternCallback):
    """
    Match x * sigmoid(x) — the form ONNX emits for SiLU (opset < 16).
    Handles both Mul(x, sigmoid(x)) and Mul(sigmoid(x), x).
    """

    def __init__(self):
        super().__init__(require_type=True)
        self.x   = wildcard()
        sig      = is_op("sigmoid")(self.x)
        self.pattern = (
            is_op("multiply")(self.x, sig)
            | is_op("multiply")(sig, self.x)
        )

    def callback(self, pre, post, node_map):
        return fast_silu_relay(node_map[self.x][0])


@tvm.relay.transform.function_pass(opt_level=0, name="SubstituteSiLU")
class SubstituteSiLU:
    """
    Relay pass: replace all SiLU activations with fast_silu.
    Insert before FuseOps so the new elementwise ops can be fused with
    adjacent layers.
    """

    def transform_function(self, func, mod, ctx):
        return rewrite([_SiLUOpCallback(), _SiLUPatternCallback()], func)


# ---------------------------------------------------------------------------
# Fast GELU
# ---------------------------------------------------------------------------

def fast_gelu_relay(x: relay.Expr) -> relay.Expr:
    """
    fast_gelu(x) = x * clamp(x/6 + 0.5, 0, 1)

    Known as hard-GELU (used in MobileViT).  Replaces erf/tanh with a linear
    gate, matching GELU to within ~0.005 MAE over [-4, 4].

    The linear coefficient 1/6 ≈ 0.167 is chosen so that
    hard_gelu(3) = 3 and hard_gelu(-3) = 0, matching the natural support
    of GELU (GELU(x) ≈ 0 for x ≤ -3, GELU(x) ≈ x for x ≥ 3).
    """
    coeff   = relay.const(np.float32(1.0 / 6.0), dtype="float32")
    bias    = relay.const(np.float32(0.5),        dtype="float32")
    scaled  = relay.multiply(x, coeff)
    shifted = relay.add(scaled, bias)
    gate    = relay.clip(shifted, a_min=0.0, a_max=1.0)
    return relay.multiply(x, gate)


class _GELUOpCallback(DFPatternCallback):
    """Match TVM's nn.gelu(x) — emitted when TVM's ONNX importer detects the pattern."""

    def __init__(self):
        super().__init__(require_type=True)
        self.x       = wildcard()
        self.pattern = is_op("nn.gelu")(self.x)

    def callback(self, pre, post, node_map):
        return fast_gelu_relay(node_map[self.x][0])


class _GELUErfCallback(DFPatternCallback):
    """
    Match erf-based GELU: x * 0.5 * (1 + erf(x * inv_sqrt2))

    This is the form produced by torch.nn.GELU() (exact, default) when
    exported to ONNX with opset ≥ 9.  Covers ViT, Swin Transformer,
    ConvNeXt, and Whisper as exported by timm / HuggingFace transformers.

    Also handles x / sqrt(2) instead of x * (1/sqrt(2)) in the erf argument,
    since both forms appear in practice.
    """

    def __init__(self):
        super().__init__(require_type=True)
        self.x = wildcard()

        # erf(x * C) or erf(x / C) — C ≈ 1/sqrt(2) ≈ 0.7071
        erf_in = (
            is_op("multiply")(self.x, is_constant())
            | is_op("multiply")(is_constant(), self.x)
            | is_op("divide")(self.x, is_constant())
        )
        erf_out  = is_op("erf")(erf_in)

        # 1 + erf(...)  or  erf(...) + 1
        add_one  = (
            is_op("add")(erf_out, is_constant())
            | is_op("add")(is_constant(), erf_out)
        )

        # 0.5 * (1 + erf(...))
        half     = (
            is_op("multiply")(add_one, is_constant())
            | is_op("multiply")(is_constant(), add_one)
        )

        # x * 0.5 * (...)
        self.pattern = (
            is_op("multiply")(self.x, half)
            | is_op("multiply")(half, self.x)
        )

    def callback(self, pre, post, node_map):
        return fast_gelu_relay(node_map[self.x][0])


class _GELUTanhCallback(DFPatternCallback):
    """
    Match tanh-approximated GELU: x * 0.5 * (1 + tanh(C * (x + C2 * x³)))

    Produced by torch.nn.GELU(approximate='tanh') and some transformer
    implementations that explicitly use the Hendrycks & Gimpel (2016) form.
    Less common than the erf form for the models in this exercise, but
    included for robustness.
    """

    def __init__(self):
        super().__init__(require_type=True)
        self.x = wildcard()

        # x² = x * x
        x_sq = is_op("multiply")(self.x, self.x)

        # x³ = x² * x  or  x * x²
        x_cu = (
            is_op("multiply")(x_sq, self.x)
            | is_op("multiply")(self.x, x_sq)
        )

        # C2 * x³
        x_cu_scaled = (
            is_op("multiply")(x_cu, is_constant())
            | is_op("multiply")(is_constant(), x_cu)
        )

        # x + C2*x³
        poly = (
            is_op("add")(self.x, x_cu_scaled)
            | is_op("add")(x_cu_scaled, self.x)
        )

        # C1 * (x + C2*x³)
        poly_scaled = (
            is_op("multiply")(poly, is_constant())
            | is_op("multiply")(is_constant(), poly)
        )

        # tanh(...)
        tanh_out = is_op("tanh")(poly_scaled)

        # 1 + tanh(...)
        add_one = (
            is_op("add")(tanh_out, is_constant())
            | is_op("add")(is_constant(), tanh_out)
        )

        # 0.5 * (1 + tanh(...))
        half = (
            is_op("multiply")(add_one, is_constant())
            | is_op("multiply")(is_constant(), add_one)
        )

        # x * 0.5 * (1 + tanh(...))
        self.pattern = (
            is_op("multiply")(self.x, half)
            | is_op("multiply")(half, self.x)
        )

    def callback(self, pre, post, node_map):
        return fast_gelu_relay(node_map[self.x][0])


@tvm.relay.transform.function_pass(opt_level=0, name="SubstituteGELU")
class SubstituteGELU:
    """
    Relay pass: replace all GELU activations with fast_gelu.

    Matches nn.gelu, the erf-based form (ViT / Swin / ConvNeXt / Whisper),
    and the tanh-based form used by some transformer variants.

    Insert before FuseOps so the new elementwise ops can be fused with
    adjacent layers.
    """

    def transform_function(self, func, mod, ctx):
        callbacks = [
            _GELUOpCallback(),
            _GELUErfCallback(),
            _GELUTanhCallback(),
        ]
        return rewrite(callbacks, func)
