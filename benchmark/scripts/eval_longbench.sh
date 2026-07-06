MODEL=${MODEL:-Meta-Llama-3.1-8B-Instruct}
BENCHMARK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT_DIR="$(cd "${BENCHMARK_DIR}/.." && pwd)"


# Whether enable LongBench-E benchmark
enable_e=${enable_e:-0}

time=${time:-0}

METHOD=${METHOD:-rabitq_0.65}
OUTPUT_DIR=${OUTPUT_DIR:-"${PROJECT_DIR}/benchmark_out/LongBench/$MODEL/$METHOD/"}
OUTPUT_PATH=${OUTPUT_PATH:-}

if [ -n "$OUTPUT_PATH" ]; then
    python -u LongBench/eval.py --model $MODEL --e $enable_e --t $time --output-dir $OUTPUT_DIR --output-path $OUTPUT_PATH
else
    python -u LongBench/eval.py --model $MODEL --e $enable_e --t $time --output-dir $OUTPUT_DIR
fi
