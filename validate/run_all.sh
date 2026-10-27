#!/bin/sh
# runs the whole validation suite; needs iverilog + numpy
set -e
cd "$(dirname "$0")"
for f in check_math.py check_dataflow.py check_rtl.py check_budget.py; do
    echo "=== $f ==============================================="
    python3 "$f"
done
