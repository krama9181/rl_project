#!/bin/bash
# 변환 RL 학습 (verl 0.9.1)
# 사용법: bash rl/run.sh <ALGO> <REWARD> [추가 hydra 설정...]
#   ALGO  : ppo   PPO. critic이 가치를 예측하고 GAE(γ 1.0, λ 0.95)로 advantage를 계산.
#                 한 step = 문장 480개 x 답변 1개, mini batch 240 (step당 업데이트 2번), KL loss 0.001(low_var_kl)
#           dapo  DAPO. 같은 문장의 답변 16개끼리 비교(GRPO advantage), KL 없음, clip-higher(0.2 / 0.28),
#                 dynamic sampling(그룹 안 보상이 모두 같으면 버리고 다시 생성). 한 step = 문장 30개 x 답변 16개
#   REWARD: rule  사전 기반 규칙 보상 (reward.py compute_score_rule)
#           llm   규칙 검사 + Claude Sonnet 채점 보상 (reward.py compute_score_llm, ANTHROPIC_API_KEY 필요)
# 환경 변수
#   MODEL       시작 모델 (기본: 원천 모델 BASE_MODEL). SFT 모델에서 시작하려면 SFT 체크포인트 경로
#   TRAIN_FILE  학습 parquet (기본 data/processed/parquet/train_mix4.parquet)
#   RUN_SUFFIX  실행 이름 뒤에 붙일 말 (결과 폴더 runs/rl/<REWARD>_<ALGO><RUN_SUFFIX>)
#   CUDA_VISIBLE_DEVICES  (기본 0,1)
# 예:
#   MODEL=runs/sft/mix4/ckpt_3of3 RUN_SUFFIX=_sftmix4 setsid nohup bash rl/run.sh ppo rule > /dev/null 2>&1 &
#   bash rl/run.sh dapo llm actor_rollout_ref.actor.optim.lr=3e-7 trainer.total_training_steps=300
# 종료: bash rl/stop.sh <실행 이름>   (run.pid에 기록된 process group만 종료)
set -euo pipefail
ALGO=$1; REWARD=$2; shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA_DIR=${DATA_DIR:-$ROOT/data/processed}
RUNS_DIR=${RUNS_DIR:-$ROOT/runs}
export VLLM_USE_FLASHINFER_SAMPLER=0
# GPU 사이 직접 전송(NCCL P2P)이 멈추는 서버가 있어 기본으로 끈다. 0.5B 모델에서는 속도 차이가 거의 없다.
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export PYTHONPATH=$ROOT/rl:$ROOT:${PYTHONPATH:-}
# verl을 import하는 모든 프로세스(ray 작업자 포함)에서 verl_patches를 불러온다 (critic을 sdpa로 로딩).
export VERL_USE_EXTERNAL_MODULES=verl_patches
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
MODEL=${MODEL:-${BASE_MODEL:-$HOME/models/HyperCLOVAX-SEED-Text-Instruct-0.5B}}
TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/parquet/train_mix4.parquet}
VAL_FILE=$DATA_DIR/parquet/val.parquet

case $REWARD in
  rule) REWARD_FN=compute_score_rule ;;
  llm)  REWARD_FN=compute_score_llm ;;
  *) echo "REWARD는 rule 또는 llm"; exit 1 ;;
esac
case $ALGO in
  ppo)  ALGO_ARGS=(algorithm.adv_estimator=gae algorithm.lam=0.95 algorithm.gamma=1.0
                   data.train_batch_size=480 actor_rollout_ref.rollout.n=1
                   actor_rollout_ref.actor.ppo_mini_batch_size=240
                   actor_rollout_ref.actor.use_kl_loss=true) ;;
  dapo) ALGO_ARGS=(algorithm.adv_estimator=grpo
                   data.train_batch_size=30 actor_rollout_ref.rollout.n=16
                   actor_rollout_ref.actor.ppo_mini_batch_size=15
                   actor_rollout_ref.actor.use_kl_loss=false
                   actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28
                   algorithm.filter_groups.enable=true algorithm.filter_groups.metric=reward) ;;
  *) echo "ALGO는 ppo 또는 dapo"; exit 1 ;;
esac

NAME=${REWARD}_${ALGO}${RUN_SUFFIX:-}
OUT=$RUNS_DIR/rl/$NAME
mkdir -p "$OUT"
cd "$OUT"
export JUDGE_LOG=$OUT/judge.jsonl  # llm 보상의 학습 행 채점 기록
unset RAY_ADDRESS
echo "pgid=$(ps -o pgid= $$ | tr -d ' ') pid=$$ user=$(id -un) start=$(date '+%F %T') gpus=$CUDA_VISIBLE_DEVICES model=$MODEL train=$TRAIN_FILE" > "$OUT/run.pid"

python -m verl.trainer.main_ppo \
  data.train_files=$TRAIN_FILE \
  data.val_files=$VAL_FILE \
  data.max_prompt_length=256 \
  data.max_response_length=256 \
  data.shuffle=true \
  algorithm.use_kl_in_reward=false \
  actor_rollout_ref.model.path=$MODEL \
  actor_rollout_ref.model.use_remove_padding=false \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=12 \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
  actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=false \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=12 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=false \
  actor_rollout_ref.rollout.val_kwargs.temperature=0 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=12 \
  critic.model.path=$MODEL \
  critic.model.use_remove_padding=false \
  +critic.model.override_config.attn_implementation=sdpa \
  critic.model.external_lib=verl_patches \
  critic.optim.lr=1e-5 \
  critic.ppo_micro_batch_size_per_gpu=12 \
  reward.custom_reward_function.path=$ROOT/rl/reward.py \
  reward.custom_reward_function.name=$REWARD_FN \
  trainer.project_name=jeolla_dialect_rl \
  trainer.experiment_name=$NAME \
  trainer.logger='[console,tensorboard]' \
  trainer.n_gpus_per_node=$NGPU \
  trainer.nnodes=1 \
  trainer.total_training_steps=200 \
  trainer.total_epochs=1000 \
  trainer.val_before_train=true \
  trainer.test_freq=10 \
  trainer.save_freq=45 \
  trainer.default_local_dir=$OUT/checkpoints \
  trainer.rollout_data_dir=$OUT/rollouts \
  trainer.validation_data_dir=$OUT/val_generations \
  +ray_kwargs.ray_init.address=local \
  ray_kwargs.ray_init.num_cpus=32 \
  "${ALGO_ARGS[@]}" "$@" 2>&1 | tee -a "$OUT/train.log"
