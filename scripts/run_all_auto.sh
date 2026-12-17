#!/bin/bash
# 04번 실행(outputs_paper.pid)이 끝나길 기다렸다가 15장 전체를 돌린다.
# - 04번 로그에 OOM이 있었으면 처음부터 --offload_vae를 붙인다.
# - 15장 실행 중 OOM으로 죽으면 --offload_vae를 붙여 1번 다시 실행한다.
#   (이미 완성된 이미지는 코드가 자동으로 건너뛰므로 이어서 돌아감)
source /root/anaconda3/etc/profile.d/conda.sh && conda activate lyra2
cd /workspace/lyra/Lyra-2

PID=$(cat outputs_paper.pid)
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "[auto] $(date '+%F %T') 04번 실행 종료 감지"

export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=16

EXTRA=""
if grep -q "OutOfMemory\|out of memory" outputs_paper.log; then
    EXTRA="--offload_vae"
    echo "[auto] 04번 로그에 OOM 있음 → --offload_vae 사용"
fi

run_all() {
    torchrun --nproc_per_node=4 lyra_2/_src/inference/lyra2_zoomgs_inference.py \
      --input_image_path assets/samples \
      --num_samples 15 --sample_start_idx 0 \
      --experiment lyra2 \
      --checkpoint_dir checkpoints/model \
      --prompt_dir assets/samples \
      --output_path outputs/zoomgs_paper \
      --num_frames_zoom_in 81 \
      --num_frames_zoom_out 241 \
      --zoom_in_strength 0.5 \
      --zoom_out_strength 1.5 \
      --num_sampling_step 35 --guidance 5.0 --lora_paths \
      --context_parallel_size 4 --fsdp_size 4 \
      --offload_when_prompt --offload_da3_model $EXTRA \
      > "$1" 2>&1
}

echo "[auto] $(date '+%F %T') 15장 실행 시작 (옵션: ${EXTRA:-없음}) -> outputs_all_run1.log"
run_all outputs_all_run1.log
RC=$?
echo "[auto] $(date '+%F %T') 1차 실행 종료 (exit $RC)"

if [ $RC -ne 0 ] && [ -z "$EXTRA" ] && grep -q "OutOfMemory\|out of memory" outputs_all_run1.log; then
    EXTRA="--offload_vae"
    echo "[auto] $(date '+%F %T') OOM 감지 -> --offload_vae 붙여 재실행 -> outputs_all_run2.log"
    run_all outputs_all_run2.log
    echo "[auto] $(date '+%F %T') 2차 실행 종료 (exit $?)"
fi
echo "[auto] $(date '+%F %T') 끝"
