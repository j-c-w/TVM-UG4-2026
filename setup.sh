#!/usr/bin/env bash
# Install TVM and dependencies for the ARM Cortex-M optimization pipeline.
# Tested with Python 3.8+.

set -e

echo "=== Installing Python dependencies ==="
pip install --upgrade pip

# apache-tvm includes the compiler, Relay frontend, and C codegen backend.
# Pin to a known-good version; bump as needed.
pip install apache-tvm>=0.14.0

# ONNX frontend support
pip install onnx>=1.14.0 onnxruntime>=1.16.0

# Used by generate_model.py to build ONNX graphs programmatically
pip install numpy>=1.24.0

echo ""
echo "=== Verifying installation ==="
python - <<'EOF'
import tvm
import tvm.relay as relay
import onnx
print(f"TVM     : {tvm.__version__}")
print(f"ONNX    : {onnx.__version__}")

# Confirm C codegen target is available
target = tvm.target.Target("c -keys=arm_cpu -march=armv7e-m")
print(f"Target  : {target}")
print("All OK.")
EOF
