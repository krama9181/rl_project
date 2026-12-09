#!/bin/bash
# 사용법: bash rl/stop.sh <실행 이름>   예: bash rl/stop.sh rule_ppo_sftmix4
# runs/rl/<이름>/run.pid에 기록된 process group만 종료한다. 공용 서버에서 다른 사람 작업을 건드리지 않도록
# ray stop --force 같은 넓은 종료는 쓰지 않고, 내 계정 프로세스인지 먼저 확인한다.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
F=${RUNS_DIR:-$ROOT/runs}/rl/$1/run.pid
[ -f "$F" ] || { echo "run.pid 없음: $F"; exit 1; }
PGID=$(sed -E 's/.*pgid=([0-9]+).*/\1/' "$F")
ME=$(id -un)
echo "대상 process group $PGID:"
ps -o pid,user,etime,args -g "$PGID" | cut -c1-150 || { echo "실행 중인 프로세스 없음"; exit 0; }
OTHERS=$(ps -o user= -g "$PGID" | sort -u | grep -v -x "$ME" || true)
[ -z "$OTHERS" ] || { echo "다른 계정 프로세스가 섞여 있어 중단: $OTHERS"; exit 1; }
kill -TERM -- "-$PGID"; sleep 10
if ps -g "$PGID" >/dev/null 2>&1; then kill -KILL -- "-$PGID"; fi
echo "종료 완료"
