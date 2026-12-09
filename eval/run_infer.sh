#!/bin/bash
# 평가셋 273행 변환 추론을 GPU 여러 개로 나눠 돌리고 하나로 합친다.
# 결과: runs/eval/<이름>/gen.jsonl (로그는 <이름>/logs/)
# 사용 예: bash eval/run_infer.sh runs/sft/mix4/ckpt_3of3 sft_mix4 "0 1" U
#   그다음 채점: python eval/evaluate.py   (runs/eval의 모든 모델을 채점하고 results.md 갱신)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=$1; NAME=$2; GPUS=${3:-"0"}; PROMPT=${4:-U}
PY=${PYTHON:-python}
DIR=${RUNS_DIR:-$ROOT/runs}/eval/$NAME; OUT=$DIR/gen.jsonl
N=$(echo $GPUS | wc -w); k=0; pids=()
mkdir -p "$DIR/logs"
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g $PY "$ROOT/eval/infer.py" --model "$MODEL" --prompt "$PROMPT" --rep 1.0 \
      --shard $k/$N --out "$OUT.part$k" > "$DIR/logs/part$k.log" 2>&1 &
  pids+=($!); k=$((k+1))
done
for p in "${pids[@]}"; do wait $p; done
for i in $(seq 0 $((N-1))); do cat "$OUT.part$i"; done > "$OUT"
rm -f $(for i in $(seq 0 $((N-1))); do echo "$OUT.part$i"; done)
echo "done: $(wc -l < "$OUT") rows -> $OUT"
