# longchat-v1.5-7b-32k
MODEL=${MODEL:-Meta-Llama-3.1-8B-Instruct}
MODELPATH=${MODELPATH:-/mnt/data/tzj/models/Llama-3.1-8B-Instruct}
BENCHMARK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT_DIR="$(cd "${BENCHMARK_DIR}/.." && pwd)"

algo_cfg_path=$1
if [ -z "$algo_cfg_path" ]; then
    echo "Usage: bash scripts/run_longbench.sh <algo_config_path>"
    exit 1
fi

algo_name=$(basename "$algo_cfg_path" .json)
METHOD=${METHOD:-$algo_name}
OUTPUT_DIR=${OUTPUT_DIR:-"${PROJECT_DIR}/benchmark_out/LongBench/$MODEL/$METHOD"}

# Use local data if present; HuggingFace load_dataset fallback is handled in LongBench/pred.py.
DATASET_PATH=${DATASET_PATH:-./LongBench/data/data}

CONFIG_PATH=${CONFIG_PATH:-LongBench/config/}
MAX_SAMPLES=${MAX_SAMPLES:-0}
RESUME=${RESUME:-0}


mkdir -p "$OUTPUT_DIR"

# Whether enable LongBench-E benchmark
enable_e=0

#ignore: vcsum multifieldqa_zh lsht passage_retrieval_zh dureader samsum passage_count trec

if [ -n "$TASKS" ]; then
  IFS=',' read -r -a datasets <<< "$TASKS"
else
  datasets=('passage_retrieval_en')
fi

dataset_e=('qasper' 'multifieldqa_en' 'hotpotqa' '2wikimqa' 'gov_report'
           'multi_news' 'trec' 'triviaqa' 'passage_count'
           'passage_retrieval_en' 'lcc' 'repobench-p')

if [ "$enable_e" -eq 0 ]; then
  benchmark_dataset=("${datasets[@]}")
else
  benchmark_dataset=("${dataset_e[@]}")
fi

month=$(date +"%m")
day=$(date +"%d")
hour=$(date +"%H")
minute=$(date +"%M")
time="${month}${day}${hour}${minute}"

expected_rows_for_task() {
    local task_name=$1
    local suffix=""
    if [ "$enable_e" -ne 0 ]; then
        suffix="_e"
    fi
    local data_file="${DATASET_PATH}/${task_name}${suffix}.jsonl"
    if [ "$MAX_SAMPLES" -gt 0 ]; then
        if [ -f "$data_file" ]; then
            local data_rows
            data_rows=$(wc -l < "$data_file")
            if [ "$data_rows" -lt "$MAX_SAMPLES" ]; then
                echo "$data_rows"
            else
                echo "$MAX_SAMPLES"
            fi
        else
            echo "$MAX_SAMPLES"
        fi
    elif [ -f "$data_file" ]; then
        wc -l < "$data_file"
    else
        echo 0
    fi
}

pred_dir="$OUTPUT_DIR/pred"
if [ "$enable_e" -ne 0 ]; then
    pred_dir="$OUTPUT_DIR/pred_e"
fi
mkdir -p "$pred_dir"

max_samples_args=()
if [ "$MAX_SAMPLES" -gt 0 ]; then
    max_samples_args=(--max-samples "$MAX_SAMPLES")
fi

for task in "${benchmark_dataset[@]}"
do
    dataset_prefix="${task%%-*}"
    out_path="${pred_dir}/${dataset_prefix}.jsonl"
    expected_rows=$(expected_rows_for_task "$task")
    actual_rows=0
    if [ -f "$out_path" ]; then
        actual_rows=$(wc -l < "$out_path")
    fi

    if [ "$RESUME" = "1" ] && [ "$expected_rows" -gt 0 ] && [ "$actual_rows" -eq "$expected_rows" ]; then
        echo "[Skip] $task complete by row count (${actual_rows}/${expected_rows})"
        continue
    fi

    echo "Running $task (expected_rows=${expected_rows}, existing_rows=${actual_rows}, resume=${RESUME}):"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u LongBench/pred.py \
        --model $MODEL --model_path $MODELPATH --task $task \
        --algo-config-path $algo_cfg_path \
        --e $enable_e --t $time \
        --dataset-path $DATASET_PATH \
        --output-dir $OUTPUT_DIR \
        --config-path $CONFIG_PATH \
        "${max_samples_args[@]}" || exit 1

    if [ -f "$out_path" ]; then
        actual_rows=$(wc -l < "$out_path")
    else
        actual_rows=0
    fi
    if [ "$expected_rows" -gt 0 ] && [ "$actual_rows" -ne "$expected_rows" ]; then
        echo "[Error] $task incomplete after run: ${actual_rows}/${expected_rows} rows at ${out_path}"
        exit 1
    fi
done

# python -u LongBench/eval.py --model $MODEL --e $enable_e --t $time --output-dir $OUTPUT_DIR
