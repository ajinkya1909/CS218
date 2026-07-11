#!/bin/bash
# Our test script 
# For using:
#   ./test.sh                        # runs on our sample input 
#   ./test.sh custom_input.txt       # runs on a custom input file
INPUT=${1:-sample_input.txt}
if [ ! -f "$INPUT" ]; then
    echo "Error: input file '$INPUT' not found."
    exit 1
fi
echo "Running on: $INPUT"
echo "──────────────────────────────────────────────────────────"
python3 main.py < "$INPUT"
echo "──────────────────────────────────────────────────────────"
echo "Done. Check output_tc*.png for visualisations."