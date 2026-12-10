cd "$(dirname "$0")"

# Total number of safetensor shards in the Kimi-MTP checkpoint (set to match the
# "-of-XXXXX" suffix of the downloaded files, e.g. model-00001-of-0000NN.safetensors).
NUM_SHARDS=64

export CKPT_PATH="/import/ml-sc-nlpcheckpoints-scratch2/raghup/checkpoints/Kimi-K3"
export CKPT_PATH_DQNT="/import/ml-sc-scratch6/badreddinen/Kimi-K3/DQNT"
export CKPT_PATH_FP8_RDU="/import/ml-sc-scratch6/badreddinen/Kimi-K3/FP8-TSE"
export CKPT_PATH_FP8_RDU_DQNT="/import/ml-sc-scratch6/badreddinen/Kimi-K3/FP8-TSE-DQNT"

echo $CKPT_PATH
echo "arg1 is $1"

if [[ "$1" =~ ^[0-9]+$ ]]; then
    FILENAME_BASE=$(printf "model-%05d-of-%06d" "$1" "$NUM_SHARDS")
else
    FILENAME_BASE="$1"
fi
FILENAME="${FILENAME_BASE}.safetensors"
echo "${CKPT_PATH}/$FILENAME" &&
file "${CKPT_PATH}/$FILENAME"

PYTHON=/import/ml-sc-scratch5/badreddinen/miniconda3/envs/sn_open_asr_gpu/bin/python

# 1) Dequantize the native MXFP4 (packed) weights to BF16.
$PYTHON ./process_safetensor_files_fp4_kimi_k3.py \
    --ckpt-load-path=${CKPT_PATH} --ckpt-store-path=${CKPT_PATH_DQNT} \
    --checkpoints=${FILENAME_BASE} --dequant-fp4

SUB_SHARD_PATTERN="${FILENAME_BASE/-of-/*-of-}"
echo "sub shards = ${SUB_SHARD_PATTERN}"
for shard in "${CKPT_PATH_DQNT}/"${SUB_SHARD_PATTERN}.safetensors; do
    echo "shard: $shard";
    name=$(basename "${shard}")
    NEW_FILENAME_BASE="${name%.safetensors}"

    FILENAME="${NEW_FILENAME_BASE}.safetensors"
    echo "${CKPT_PATH_DQNT}/$FILENAME" &&
    file "${CKPT_PATH_DQNT}/$FILENAME"

    # 2) Quantize the MLP weights to FP8 but store as fp8.
    $PYTHON ./process_safetensor_files_fp4_kimi_k3.py \
        --ckpt-load-path=${CKPT_PATH_DQNT} --ckpt-store-path=${CKPT_PATH_FP8_RDU} \
        --checkpoints=${NEW_FILENAME_BASE} --quantize --enable-fp8 \
        --quantization-config=configs/max_align_bias_E4M3.json

    # 3) Quantize the MLP weights to FP8 and store as BF16.
    $PYTHON ./process_safetensor_files_fp4_kimi_k3.py \
        --ckpt-load-path=${CKPT_PATH_DQNT} --ckpt-store-path=${CKPT_PATH_FP8_RDU_DQNT} \
        --checkpoints=${NEW_FILENAME_BASE} --quantize \
        --quantization-config=configs/max_align_bias_E4M3.json
done
