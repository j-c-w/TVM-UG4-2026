# TVM Model Optimization Pipeline for ARM Cortex-M

This pipeline compiles neural network models to bare-metal C code for ARM
Cortex-M microcontrollers using [Apache TVM](https://tvm.apache.org/).  You
will work through two exercises: first optimizing a model with fixed
parameters, then exploring how the right optimization strategy changes as
the model grows.

---

## Contents

- [Setup](#setup)
- [Project layout](#project-layout)
- [Concepts](#concepts)
  - [TVM compilation pipeline](#tvm-compilation-pipeline)
  - [Activation substitution](#activation-substitution)
- [Generating models](#generating-models)
  - [Toy models](#toy-models)
  - [Provided model templates](#provided-model-templates)
- [Running the optimizer](#running-the-optimizer)
  - [Optimization flags](#optimization-flags)
  - [Config files](#config-files)
- [Benchmarking accuracy](#benchmarking-accuracy)
- [Cross-compiling the output](#cross-compiling-the-output)
- [Exercise guide](#exercise-guide)
  - [Exercise 1 — exact model](#exercise-1--exact-model)
  - [Exercise 2 — model family](#exercise-2--model-family)

---

## Setup

```bash
bash setup.sh
```

This installs `apache-tvm`, `onnx`, `onnxruntime`, and `numpy`.  Each model
template has additional dependencies listed in its own file; install them
before generating that model:

| Model | Extra dependency |
|-------|-----------------|
| ViT Tiny, Swin Tiny, ConvNeXt | `pip install timm torch` |
| YOLO11 | `pip install ultralytics` |
| Whisper Tiny | `pip install transformers torch` |

Python 3.8 or newer is required.

---

## Project layout

```
TVMTest/
│
├── setup.sh               Install TVM and core dependencies
├── optimize.py            Main pipeline: ONNX → optimized C
├── benchmark.py           Accuracy benchmark: exact vs fast activations
├── generate_model.py      Generate toy MLP / Conv ONNX models
├── custom_ops.py          Fast activation approximations (do not modify)
│
├── configs/
│   ├── baseline.json      No optimizations — use as a control
│   ├── optimized.json     Fusion + layout rewrite + loop unrolling
│   └── quantized.json     All of the above + int8 quantization
│
└── models/
    ├── vit_tiny.py        ViT Tiny        (~9.7 M params, ImageNet)
    ├── swin_tiny.py       Swin Tiny       (~28 M params, ImageNet)
    ├── convnext_femto.py  ConvNeXt Femto  (~5.2 M params, ImageNet)
    ├── convnext_tiny.py   ConvNeXt Tiny   (~28.6 M params, ImageNet)
    ├── yolo26.py          YOLO11 n/s/m/l  (2.4–24.8 M params, COCO)
    └── whisper_tiny.py    Whisper Tiny    (~18.9 M params, encoder only)
```

---

## Concepts

### TVM compilation pipeline

`optimize.py` takes an ONNX model through four stages:

```
ONNX model
    │
    ▼
[1] Relay IR          High-level graph of typed operators (like an IR for
                      the whole neural network).

    │  Relay passes:
    │    SubstituteSiLU / SubstituteGELU   replace activations (see below)
    │    FoldConstant                       evaluate constant subexpressions
    │    FuseOps                            merge operator chains into kernels
    │    AlterOpLayout                      rewrite data layouts
    │    Quantize                           float32 → int8
    │
    ▼
[2] TIR               Tensor IR — explicit loop nests for each kernel.

    │  TIR passes:
    │    UnrollLoop                         fully unroll small loops
    │    StorageRewrite                     optimize memory access patterns
    │
    ▼
[3] AOT codegen       Ahead-of-Time compilation to C via the CRT executor.
                      Produces a static tvmgen_default_run() function with
                      no dynamic dispatch and no heap allocation.

    │
    ▼
[4] C source files    Ready to cross-compile with arm-none-eabi-gcc.
```

**Why AOT?**  The alternative (graph executor) requires a C++ runtime to
dispatch operators at inference time.  AOT bakes the execution schedule
directly into the generated C, which is the only viable approach for bare-metal
Cortex-M targets.

**Why `-link-params=1`?**  This flag embeds the model weights as C arrays in
the generated source.  On a microcontroller, weights live in flash; embedding
them this way means the linker places them there automatically without any
extra load step.

---

### Activation substitution

The activation functions used in these models — **SiLU** and **GELU** — both
require transcendental operations (`exp`, `erf`, or `tanh`) that are
implemented as expensive software routines on Cortex-M cores.

`custom_ops.py` provides fast approximations that use only multiply, add, and
clamp:

| Activation | Exact form | Fast approximation | MAE over [-4,4] |
|------------|-----------|-------------------|-----------------|
| SiLU | `x * sigmoid(x)` | `x * clamp(0.2x + 0.5, 0, 1)` | ~0.003 |
| GELU | `x * 0.5*(1 + erf(x/√2))` | `x * clamp(x/6 + 0.5, 0, 1)` | ~0.005 |

Both approximations are the same shape (`x * clamp(scale·x + 0.5, 0, 1)`),
known as **hard-swish** (SiLU) and **hard-GELU** respectively.  The only
difference is the linear slope before the clamp.

These substitutions are applied **automatically** by both `optimize.py` and
`benchmark.py`.  You do not need to modify `custom_ops.py`.

The pass runs before `FuseOps` so that the new elementwise ops (multiply, add,
clamp) are visible to the fusion pass and can be merged with the preceding
linear layer into a single kernel rather than generating a separate activation
kernel.

The substitution recognises all three forms that ONNX and TVM use for these
activations:

- `nn.silu(x)` / `nn.gelu(x)` — TVM canonical form
- `x * sigmoid(x)` — ONNX encoding of SiLU (opset < 16, used by YOLO)
- `x * 0.5 * (1 + erf(x * C))` — ONNX encoding of exact GELU (ViT, Swin, ConvNeXt, Whisper)
- `x * 0.5 * (1 + tanh(C*(x + C2*x³)))` — ONNX encoding of tanh-approx GELU

---

## Generating models

### Toy models

`generate_model.py` creates small ONNX models with SiLU activations, useful
for quick experiments before working with the full-size templates.

```bash
# MLP: 3 hidden layers, width 64, 10 output classes
python generate_model.py --type mlp --width 64 --depth 3 \
    --input-size 32 --num-classes 10 --output models/mlp_64x3.onnx

# Small conv net
python generate_model.py --type conv --width 32 --depth 3 \
    --input-size 16 --input-channels 1 --num-classes 10 \
    --output models/conv_32x3.onnx

# Use ReLU instead of SiLU (control experiment)
python generate_model.py --type mlp --width 64 --depth 3 \
    --activation relu --output models/mlp_64x3_relu.onnx
```

**Key flags**

| Flag | Description |
|------|-------------|
| `--type {mlp,conv}` | Model family |
| `--width N` | Hidden dimension (MLP) or channel count (Conv) |
| `--depth N` | Number of hidden layers / conv blocks |
| `--activation {silu,relu}` | Activation function (default: `silu`) |
| `--input-size N` | Input feature dim (MLP) or spatial size H=W (Conv) |
| `--num-classes N` | Number of output classes |

### Provided model templates

Each script in `models/` exports a standard architecture to ONNX with random
weights by default.  Pass `--pretrained` to download real weights.

```bash
# ViT Tiny — image classification, GELU activations
python models/vit_tiny.py --output models/vit_tiny.onnx

# Swin Transformer Tiny — hierarchical vision transformer, GELU
python models/swin_tiny.py --output models/swin_tiny.onnx

# ConvNeXt Femto — compact ConvNeXt, GELU
python models/convnext_femto.py --output models/convnext_femto.onnx

# ConvNeXt Tiny — full-size ConvNeXt, GELU
python models/convnext_tiny.py --output models/convnext_tiny.onnx

# YOLO11 — object detection, SiLU activations
python models/yolo26.py --variant n --output models/yolo_n.onnx   # nano  ~2.4 M
python models/yolo26.py --variant s --output models/yolo_s.onnx   # small ~9.5 M
python models/yolo26.py --variant m --output models/yolo_m.onnx   # medium ~20.4 M
python models/yolo26.py --variant l --output models/yolo_l.onnx   # large ~24.8 M

# Whisper Tiny encoder — speech feature extraction, GELU
# (encoder only; the autoregressive decoder cannot be compiled to a static graph)
python models/whisper_tiny.py --output models/whisper_tiny_encoder.onnx
```

To load your own trained weights, pass `--checkpoint path/to/weights.pth` to
any of the `timm`-based scripts (ViT, Swin, ConvNeXt).

---

## Running the optimizer

```bash
python optimize.py --model <model.onnx> --input-shape <name:d0,d1,...> [flags]
```

The `--input-shape` flag is required whenever the ONNX model has dynamic
dimensions.  Use the shapes from the table below:

| Model | `--input-shape` |
|-------|----------------|
| Toy MLP (input size 32) | `input:1,32` |
| Toy Conv (16×16, 1 channel) | `input:1,1,16,16` |
| ViT / Swin / ConvNeXt | `input:1,3,224,224` |
| YOLO11 | `images:1,3,640,640` |
| Whisper encoder | `input_features:1,80,3000` |

The optimizer prints a step-by-step log and finishes with the cross-compile
command for your output directory.

### Optimization flags

Flags are grouped by the pipeline stage they affect.

#### Relay-level (graph)

| Flag | Effect |
|------|--------|
| `--opt-level {0,1,2,3}` | How many built-in TVM passes to run automatically. 0 = none, 3 = all. |
| `--fuse-ops` | Merge sequences of operators into single fused kernels.  Reduces memory traffic by keeping intermediate results in registers. |
| `--fuse-level {0,1,2,3,4}` | Aggressiveness of fusion.  Higher fuses more operators but makes kernels harder to inspect. |
| `--alter-layout` | Rewrite data layouts (e.g. NCHW → NHWC) to match what the target backend prefers. |
| `--quantize` | Convert float32 weights and activations to int8/int32.  Reduces model size by ~4× and replaces floating-point ops with integer ops. |
| `--global-scale F` | Activation clipping range for quantization (default 8.0).  Increase if you see saturation. |

#### TIR-level (loop nests)

| Flag | Effect |
|------|--------|
| `--unroll-loops` | Fully unroll loops with trip count ≤ `--max-unroll`.  Eliminates branch overhead; trades code size for speed. |
| `--max-unroll N` | Maximum loop size to unroll (default 8).  Larger values increase code size. |

#### Target

| Flag | Effect |
|------|--------|
| `--march` | ARM architecture variant.  Affects instruction selection in the generated C. |

| `--march` value | CPU cores |
|----------------|-----------|
| `armv6-m` | Cortex-M0, M0+ |
| `armv7-m` | Cortex-M3 |
| `armv7e-m` | Cortex-M4, M7 (default) |
| `armv8-m.main` | Cortex-M33, M35P |

### Config files

Instead of writing out every flag, pass `--config` with one of the provided
JSON presets.  Individual flags on the command line override the config.

```bash
# No optimizations — use this as your control measurement
python optimize.py --model model.onnx --input-shape input:1,32 \
    --config configs/baseline.json --output out/baseline/

# Fusion + layout opt + loop unrolling, float32
python optimize.py --model model.onnx --input-shape input:1,32 \
    --config configs/optimized.json --output out/optimized/

# Everything + int8 quantization
python optimize.py --model model.onnx --input-shape input:1,32 \
    --config configs/quantized.json --output out/quantized/

# Mix: use a config but override one flag
python optimize.py --model model.onnx --input-shape input:1,32 \
    --config configs/optimized.json --max-unroll 32 --output out/unroll32/
```

---

## Benchmarking accuracy

`benchmark.py` measures the numerical error introduced by the activation
approximations.  It runs both models on the host CPU — no hardware needed.

```bash
python benchmark.py --model models/vit_tiny.onnx \
    --input-shape input:1,3,224,224 --n-samples 500
```

**What it compares**

- **Reference**: the original ONNX model run through ONNX Runtime (exact SiLU / GELU)
- **Fast**: the same model with `SubstituteSiLU` + `SubstituteGELU` applied, run through TVM on the host CPU

**Reported metrics**

| Metric | What it tells you |
|--------|------------------|
| MAE | Mean absolute error per output element.  Primary accuracy measure. |
| Max AE | Worst single-element error across all samples. |
| Mean rel err | MAE normalised by output magnitude.  Useful when outputs span many scales. |
| Cosine similarity | Direction agreement between output vectors.  Close to 1.0 = approximation does not change the decision boundary. |
| Argmax agreement | Fraction of samples where the predicted class is unchanged.  The most practically important metric for classifiers. |

**Interpreting results**

| MAE | Interpretation |
|-----|----------------|
| < 0.01 | Negligible — the approximation is safe for this model. |
| 0.01 – 0.1 | Moderate — check argmax agreement; usually acceptable. |
| > 0.1 | High — verify the model was trained with SiLU/GELU and check quantization settings. |

**Whisper encoder accuracy**

For Whisper, benchmark the encoder output quality by comparing the cosine
similarity of the encoder embeddings.  Because the encoder output feeds a
decoder (not a direct classifier), MAE is less meaningful than embedding
direction agreement:

```bash
python benchmark.py --model models/whisper_tiny_encoder.onnx \
    --input-shape input_features:1,80,3000 --n-samples 100
```

A cosine similarity above 0.99 indicates that the approximation will not
meaningfully affect downstream transcription quality.

---

## Cross-compiling the output

After `optimize.py` finishes it prints the exact compiler command for your
output directory.  The general form for a Cortex-M4 with FPU is:

```bash
arm-none-eabi-gcc \
    -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 \
    -O2 -ffunction-sections -fdata-sections \
    -I out/runtime/include \
    out/codegen/host/src/*.c \
    $(find out/runtime/src -name '*.c') \
    your_main.c \
    -o firmware.elf \
    -Wl,--gc-sections
```

Adjust `-mcpu` and `-mfpu` to match your target board.  Common variants:

| Board / core | Flags |
|-------------|-------|
| Cortex-M0 / M0+ | `-mcpu=cortex-m0 -mthumb -mfloat-abi=soft` |
| Cortex-M3 | `-mcpu=cortex-m3 -mthumb -mfloat-abi=soft` |
| Cortex-M4 (no FPU) | `-mcpu=cortex-m4 -mthumb -mfloat-abi=soft` |
| Cortex-M4F | `-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16` |
| Cortex-M7 | `-mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-d16` |
| Cortex-M33 | `-mcpu=cortex-m33 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16` |

**Generated file structure**

```
out/
├── codegen/
│   └── host/
│       └── src/
│           ├── default_lib0.c    AOT entry point: tvmgen_default_run()
│           └── default_lib1.c    Operator kernel implementations
└── runtime/
    ├── include/                  TVM CRT headers (needed at compile time)
    └── src/                      TVM CRT sources  (needed at compile time)
```

`tvmgen_default_run()` is the function you call from your application.  It
accepts pointers to the input and output buffers:

```c
// Signature generated by TVM AOT
int tvmgen_default_run(
    TVMValue* inputs,
    TVMValue* outputs
);
```

All model weights are embedded as C arrays in `default_lib1.c` (from the
`-link-params=1` flag), so the binary is fully self-contained — no weight
loading from flash at startup.

---

## Exercise guide

### Exercise 1 — exact model

You are given a specific model.  Your goal is to produce the smallest, fastest
compiled output while keeping the activation approximation error acceptable.

**Suggested workflow**

1. **Generate and export your model.**

   ```bash
   # Example using the toy MLP
   python generate_model.py --type mlp --width 64 --depth 3 \
       --input-size 32 --num-classes 10 --output models/my_model.onnx

   # Or export one of the provided templates
   python models/vit_tiny.py --output models/vit_tiny.onnx
   ```

2. **Establish a baseline.**

   ```bash
   python optimize.py --model models/my_model.onnx \
       --input-shape input:1,32 \
       --config configs/baseline.json --output out/baseline/
   ```
   Note the size of the generated C files.

3. **Benchmark the activation approximation error** before comparing with
   optimized variants, so you know what accuracy budget you are working within.

   ```bash
   python benchmark.py --model models/my_model.onnx --input-shape input:1,32
   ```

4. **Add optimizations one at a time**, comparing the generated C after each
   step.

   ```bash
   # Step 1: add operator fusion
   python optimize.py --model models/my_model.onnx --input-shape input:1,32 \
       --opt-level 3 --fuse-ops --output out/fused/

   # Step 2: add layout optimisation
   python optimize.py --model models/my_model.onnx --input-shape input:1,32 \
       --opt-level 3 --fuse-ops --alter-layout --output out/layout/

   # Step 3: add loop unrolling
   python optimize.py --model models/my_model.onnx --input-shape input:1,32 \
       --opt-level 3 --fuse-ops --alter-layout --unroll-loops --output out/unrolled/

   # Step 4: add quantization
   python optimize.py --model models/my_model.onnx --input-shape input:1,32 \
       --config configs/quantized.json --output out/quantized/
   ```

5. **Questions to answer:**
   - How much does fusion reduce the number of C functions in `default_lib1.c`?
   - What is the trade-off between `--max-unroll` and the size of `default_lib1.c`?
   - Does quantization change the activation approximation error (re-run `benchmark.py`)?
   - Which combination gives the best code size / accuracy trade-off for your target?

---

### Exercise 2 — model family

You now have a family of models that share the same architecture but vary in
size.  Your goal is to understand how the optimal optimization strategy shifts
as the model grows.

**Generating the family**

```bash
for width in 32 64 128 256; do
    python generate_model.py --type mlp --width $width --depth 3 \
        --input-size 32 --num-classes 10 \
        --output models/mlp_${width}.onnx
done
```

Or use the provided YOLO family (already a family of four scales):

```bash
for variant in n s m l; do
    python models/yolo26.py --variant $variant \
        --output models/yolo_${variant}.onnx
done
```

**Suggested experiments**

Repeat the following for each model in the family, recording results in a table:

```bash
# Baseline
python optimize.py --model models/mlp_${width}.onnx \
    --input-shape input:1,32 --config configs/baseline.json \
    --output out/mlp_${width}_baseline/

# Fully optimized
python optimize.py --model models/mlp_${width}.onnx \
    --input-shape input:1,32 --config configs/quantized.json \
    --output out/mlp_${width}_quantized/

# Accuracy
python benchmark.py --model models/mlp_${width}.onnx \
    --input-shape input:1,32 --n-samples 1000
```

**Questions to answer:**
- How does baseline code size scale with width?  Is it linear?
- At what width does loop unrolling stop being beneficial (code size grows
  faster than performance)?  Try varying `--max-unroll` between 4, 8, 16, 32.
- Is the activation approximation error (MAE) sensitive to model width, or
  roughly constant?
- How does the quantization benefit (size reduction) scale with model size?
- Does changing `--march` from `armv7e-m` to `armv6-m` change the generated
  code?  What does this tell you about the role of the compiler vs TVM in
  instruction selection?
