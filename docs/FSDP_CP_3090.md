# Lyra-2 on RTX 3090 × 4 (fsdp-cp)

**상태: WIP.** 영상 생성은 되지만 줌아웃 중 DA3 단계에서 OOM이 나요.

## 환경

- RTX 3090 24GB × 4, NVLink 없음 (PCIe Gen3), RAM 125GB
- 원래 요구: H100 80GB × 1 (14B 모델: fp32로 불러올 때 56GB, bf16 28GB + T5 11GB + DA3 약 9GB)
- 목표: 논문 설정 (35 스텝, CFG 5.0, 832×480, LoRA 없음)

## 방법

- **FSDP 4**: 14B 모델을 GPU 4장에 나눠 보관 (GPU당 약 11GB)
- **Ulysses CP 4**: 토큰 38,246개를 4등분. 어텐션 직전에만 all-to-all로 헤드 분할로 바꿔 계산
  - TE CP는 토큰 수가 `2 × cp`로 나누어떨어져야 해서 사용 불가
  - CP 값은 40(헤드 수)의 약수만 가능
- **오프로드**: T5는 CPU에서 계산 (rank0만), DA3와 VAE는 쓸 때만 GPU로

## 바꾼 파일

| 파일 | 내용 |
| --- | --- |
| `lyra2_zoomgs_inference.py` | 분산 초기화, FSDP, 시드 통일, LoRA 끄기, T5 rank0+CPU, rank0만 저장, 오프로드 인자 |
| `wan2pt1.py`, `wan2pt1_lyra2.py`, `context_parallel.py` | Ulysses CP, 균등하지 않은 토큰 분할, `_sincos_embed` 메모리 절약 |
| `tokenizers/wan2pt1.py` 외 2곳 | VAE conv3d에 cuDNN 켜기 (im2col 7.7GB OOM 해결) |
| `lyra2_ar_inference.py` | `--offload_vae` 시 줌아웃 전 VAE encoder를 GPU로 (원래 코드 버그) |
| `scripts/run_all_auto.sh` | 15장 자동 실행, OOM 시 `--offload_vae`로 재시도 |

모든 수정은 결과에 영향을 주지 않아요. 메모리와 실행 위치만 바뀌어요.

## 실행

```bash
cd /workspace/lyra/Lyra-2
PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node=4 lyra_2/_src/inference/lyra2_zoomgs_inference.py \
  --input_image_path assets/samples --num_samples 15 \
  --experiment lyra2 --checkpoint_dir checkpoints/model --prompt_dir assets/samples \
  --output_path outputs/zoomgs_paper \
  --num_frames_zoom_in 81 --num_frames_zoom_out 241 \
  --zoom_in_strength 0.5 --zoom_out_strength 1.5 \
  --num_sampling_step 35 --guidance 5.0 --lora_paths \
  --context_parallel_size 4 --fsdp_size 4 \
  --offload_when_prompt --offload_da3_model --offload_vae
```

- `--offload`, `--offload_da3_diffusion`은 FSDP와 충돌하니 쓰지 마세요.
- 속도: 청크(80프레임)당 약 20분 36초, 이미지당 약 1.5시간 (예상)

## 남은 문제

- 줌아웃 첫 청크 뒤 DA3 단계에서 OOM (22.79GB 사용 중 158MB 부족). `--offload_vae`로는 해결 안 됨.
- 해결안 (미구현): DA3를 돌리는 동안 FSDP 조각(GPU당 11GB)을 CPU로 내렸다가 복구

## 다른 GPU

| GPU | 브랜치 | 설정 |
| --- | --- | --- |
| A6000 48GB × 2 | `fsdp-cp` | `--nproc_per_node=2 --fsdp_size 2 --context_parallel_size 2 --offload_when_prompt` |
| PRO 6000 96GB × 1 | `main` | `python -m ...` + `--lora_weights 0 0` (main은 LoRA를 끌 수 없어서 가중치를 0으로) |

```bash
git clone --recursive -b fsdp-cp https://github.com/inuuuuuu/lyra2.git
```
