# Anchor at repo root so all relative paths (python, configs/, logs) are stable
# regardless of where the launcher is invoked from.
cd "$(dirname "$0")"

CKPT_PATH="/import/ml-sc-nlpcheckpoints-scratch2/raghup/checkpoints/Kimi-K3"
CKPT_PATH_DQNT="/import/ml-sc-scratch6/badreddinen/Kimi-K3/DQNT"
CKPT_PATH_FP8_RDU="/import/ml-sc-scratch6/badreddinen/Kimi-K3/FP8-TSE"
CKPT_PATH_FP8_RDU_DQNT="/import/ml-sc-scratch6/badreddinen/Kimi-K3/FP8-TSE-DQNT"

mkdir -p "${CKPT_PATH_DQNT}"
rsync -a \
    --exclude='*.safetensors' \
    --exclude='original' \
    --exclude='metal' \
    --exclude='.git' \
    "${CKPT_PATH}/" "${CKPT_PATH_DQNT}/"

mkdir -p "${CKPT_PATH_FP8_RDU}"
rsync -a \
    --exclude='*.safetensors' \
    --exclude='original' \
    --exclude='metal' \
    --exclude='.git' \
    "${CKPT_PATH}/" "${CKPT_PATH_FP8_RDU}/"

mkdir -p "${CKPT_PATH_FP8_RDU_DQNT}"
rsync -a \
    --exclude='*.safetensors' \
    --exclude='original' \
    --exclude='metal' \
    --exclude='.git' \
    "${CKPT_PATH}/" "${CKPT_PATH_FP8_RDU_DQNT}/"

for shard in "${CKPT_PATH}"/*.safetensors; do
  echo "shard: $shard";
  name=$(basename "${shard}")
  stem="${name%.safetensors}"
  CMD="./run_kimi_qnt.sh ${stem}"
  sngpu --output "run_kimi_${stem}.log" --gpu 1 --cpu 8 --mem 261072 --time 256:00:00 -- bash $CMD
done

