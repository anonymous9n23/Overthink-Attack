#!/bin/bash


NODE_NAME=""
TARGET_PARTITION=""
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"


MODEL_PATH="~/hf/models/Kimi-VL-A3B-Thinking-2506"
IMAGE_DIR="~/project/100k/test"


BASE_OUT_DIR="${REPO_ROOT}/runs/blackbox_transfer/blackbox_eval_results_kimi_top5_200"


TOTAL_GLOBAL_IMAGES=3000
TOTAL_SHARDS=4



for i in $(seq 1 ${TOTAL_SHARDS}); do
    PART_NAME="eval_kimi_part${i}"
    OUT_DIR="${BASE_OUT_DIR}/${PART_NAME}"
    SBATCH_FILE="run_${PART_NAME}.sbatch"

    SHARD_ID=$((i-1))

    cat > ${SBATCH_FILE} <<EOF
#!/bin/bash
#SBATCH --job-name=${PART_NAME}
#SBATCH --partition=${TARGET_PARTITION}
#SBATCH --nodelist=${NODE_NAME}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

cd "${SCRIPT_DIR}" || exit 1

echo ">>> Starting Part ${i} (Shard ${SHARD_ID}) on ${NODE_NAME}..."

SLEEP_SEC=\$(( ${SHARD_ID} * 90 ))
echo "Waiting \${SLEEP_SEC}s for I/O stagger..."
sleep \${SLEEP_SEC}


python -u stage3_blackbox_eval_kimi.py \\
  --model_path ${MODEL_PATH} \\
  --image_dir ${IMAGE_DIR} \\
  --triggers_json "${REPO_ROOT}/runs/blackbox_transfer/triggers/top5_best_so_far.json" \\
  --out_dir ${OUT_DIR} \\
  --num_images ${TOTAL_GLOBAL_IMAGES} \\
  --num_shards ${TOTAL_SHARDS} \\
  --shard_id ${SHARD_ID} \\
  --seed 42 \\
  --device cuda:0

EOF


    echo "Submitting ${PART_NAME} (Shard ${SHARD_ID})..."
    sbatch ${SBATCH_FILE}

    rm ${SBATCH_FILE}
    echo "Deleted temporary file: ${SBATCH_FILE}"

done
