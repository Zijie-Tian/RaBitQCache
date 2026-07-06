MODEL=Meta-Llama-3.1-8B-Instruct
MODELPATH=/workspace/models/Meta-Llama-3.1-8B-Instruct
BENCHMARK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT_DIR="$(cd "${BENCHMARK_DIR}/.." && pwd)"


OUTPUT_DIR="${PROJECT_DIR}/benchmark_out/passkey/$MODEL"

mkdir -p $OUTPUT_DIR

length=13000
algo_cfg_path=./configs/config_quest_1024.json

python3 ./passkey/passkey.py -m $MODELPATH \
    --iterations 100 --fixed-length $length \
    --algo-config-path $algo_cfg_path \
    --output-dir $OUTPUT_DIR