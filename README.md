# 강화학습을 이용한 LLM의 전라도 사투리 변환

**Powered by HyperCLOVA X**

표준어 문장을 입력받아 **뜻은 그대로 두고 전라도 사투리로 바꾸는** 작은 언어 모델(HyperCLOVAX-SEED-Text-Instruct-0.5B)을 SFT와 강화학습(PPO, DAPO)으로 학습한 프로젝트입니다.

학습된 모델: [jun1990/rl_project](https://huggingface.co/jun1990/rl_project) (Hugging Face, 사용법은 [8. 학습된 모델](#8-학습된-모델))

목표
1. LLM의 스타일(말투) 제어에 효과적인 강화학습 알고리즘 확인 (PPO와 DAPO 비교)
2. 보상 함수 설계(사전 기반 규칙 보상과 LLM 채점 보상)에 따른 사투리 생성 품질 비교

```
입력 : 다음 문장을 전라도 사투리로 바꿔줘.

       엄청 좋아 예뻐 죽겠어 며느리가
출력 : 겁나 좋아 예뻐 죽겄어 메누리가
```

## 목차

- [전체 흐름](#전체-흐름)
- [저장소 구조](#저장소-구조)
- [환경 설치](#환경-설치)
- [1. 데이터 전처리](#1-데이터-전처리)
- [2. 사투리 사전](#2-사투리-사전)
- [3. SFT](#3-sft)
- [4. 강화학습](#4-강화학습)
- [5. 보상 함수](#5-보상-함수)
- [6. 평가](#6-평가)
- [7. 실험과 결과](#7-실험과-결과)
- [8. 학습된 모델](#8-학습된-모델)
- [9. 한계와 다음 단계](#9-한계와-다음-단계)

## 전체 흐름

```
AI Hub 한국어 방언 발화(전라도)
  ├─ 1인발화 따라말하기 ── make_follow.py ─ follow_by_script.py ─┐
  ├─ 1인발화 질문에답하기 ─ make_qa_pairs.py --kind qa ──────────┤
  └─ 2인발화 ───────────── make_qa_pairs.py --kind talk ────────┤
                                                                ▼
                         make_convert_sets.py ── 평가 273행 + 학습 혼합 mix1~mix4
                                                                │
              build_lexicon.py (전라도 사투리 사전 9,843단어) ────┤
                                                                ▼
     원천 모델 ── SFT (sft/sft.py) ── RL (rl/run.sh: PPO, DAPO x 규칙 보상, LLM 채점 보상)
                                                                │
                              평가 (eval/infer.py, eval/evaluate.py: 사전 맵핑, 사투리 P/R/F1)
```

## 저장소 구조

```
dialect/                 공통 모듈 (전처리, 보상, 평가가 같은 함수를 씀)
  paths.py               경로 (환경 변수 RAW_DIR, DATA_DIR, RUNS_DIR, BASE_MODEL로 변경 가능)
  text.py                문장 비교: 사투리 어절 찾기(diff_words), 글자 유사도, 원문 베낌, 이상 출력 판정
  lexicon.py             사투리 사전 매칭, 입력 대응 사전 단어 수(aligned), 다른 지역 표현 매칭
  prompts.py             변환 프롬프트 (U, U2, S)
  judge.py               LLM 채점 기준, 프롬프트, 점수 스키마, 보상 식
preprocess/
  make_follow.py         따라말하기 녹음을 문장 단위로 나누고 대본을 문장별로 맞춤
  follow_by_script.py    대본마다 녹음 하나만 남김 → v1_follow
  make_qa_pairs.py       질문에답하기, 2인발화 문장 쌍 → v1_qa, v1_talk
  make_convert_sets.py   평가셋 273행과 학습 혼합 mix1~mix4
  build_lexicon.py       전라도 사투리 사전 v1
resources/
  dialect_lexicon_v1.json         전라도 사투리 사전 (9,843단어)
  dialect_lexicon_v1_review.json  사전 검수 결과 (제거 607, 2회 단어 추가 3,742, 대표 사투리 추가 95)
  other_region_lexicon.json       다른 지역(경상, 충청, 강원, 제주) 표현 사전 (기록용)
  eval_review.jsonl               평가 후보 666행의 품질 검토 결과
sft/sft.py               전체 미세조정 SFT (GPU 1장 또는 torchrun DDP)
rl/
  prepare_data.py        verl 학습용 parquet
  reward.py              보상 함수 (compute_score_rule, compute_score_llm)
  run.sh                 verl 학습 실행 (ppo | dapo) x (rule | llm)
  stop.sh                실행 하나만 안전하게 종료
  verl_patches.py        PPO critic을 flash-attn 없이(sdpa) 불러오는 보정
eval/
  infer.py, run_infer.sh 평가셋 생성 (greedy, GPU 여러 장으로 나눠 실행)
  evaluate.py            평가 지표 계산, 비교표 생성
  judge_pilot.py         LLM 채점 기준과 채점 모델(Haiku, Sonnet, Opus) 비교 실험
hf_model/                최고 성능 체크포인트 (Hugging Face 업로드용, 모델 카드와 라이선스 포함)
```

원본 데이터, 전처리 결과, 학습 결과(`data/`, `runs/`)와 모델 가중치(`hf_model/model.safetensors`)는 git 저장소에 넣지 않습니다. 모델은 Hugging Face에 올립니다(8절).

## 환경 설치

실험 환경: RTX A5000 24GB, 실행 하나당 GPU 2장 / Python 3.12, torch 2.11, transformers 5.9, vLLM 0.24, verl 0.9.1

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip uv
uv pip install -r requirements.txt

# 원천 모델
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B', \
local_dir='$HOME/models/HyperCLOVAX-SEED-Text-Instruct-0.5B')"

# LLM 채점 보상을 쓸 때만
cp .env.example .env   # ANTHROPIC_API_KEY 입력
```

원천 모델 경로가 다르면 `BASE_MODEL` 환경 변수로 지정합니다.

**모델 선정 이유**: 하드웨어가 제한적이어서 강화학습이 가능한 작은 모델(0.5B) 중 대화가 되는 모델을 골랐고, 외국 모델은 한국어 학습이 부족할 수 있어 한국에서 만든 모델을 썼습니다.

## 1. 데이터 전처리

원천 데이터는 [AI Hub 한국어 방언 발화(전라도)](https://aihub.or.kr)입니다. 원본 zip을 풀어 아래처럼 둡니다.

```
data/raw/training/{trans, 질문에답하기, 2인발화}/*.json     # trans = 1인발화 따라말하기
data/raw/validation/{trans, 질문에답하기, 2인발화}/*.json
```

```bash
python preprocess/make_follow.py --split train
python preprocess/make_follow.py --split validation
python preprocess/follow_by_script.py          # → data/processed/v1_follow/
python preprocess/make_qa_pairs.py --kind qa   # → data/processed/v1_qa/
python preprocess/make_qa_pairs.py --kind talk # → data/processed/v1_talk/
python preprocess/make_convert_sets.py         # → data/processed/v1_convert/
```

모든 단계가 seed를 고정해서, 다시 실행해도 바이트까지 같은 결과가 나옵니다.

### 1.1 문장 쌍 만들기

원본 파일 하나에는 문장(`transcription.sentences`)이 여러 개 있고, 문장마다 표준어 전사(`standard`)와 사투리 전사(`dialect`)가 있습니다. 문장 하나를 한 행으로 만들고 **입력은 표준어, 정답(target)은 사투리**로 씁니다.

| 데이터 | 원본 | 처리 | 결과 |
|---|---|---|---|
| v1_follow | 따라말하기 108,365파일 (문장 110,546) | 화자가 대본을 읽은 녹음. 대본을 문장별 전사에 글자 단위로 맞춰 나누고, 대본과 실제 발화의 유사도가 0.8 이상이면 대본, 아니면 실제 발화를 정답으로 씀. 같은 대본을 수백 명이 읽어서 **대본마다 녹음 하나만** 남김(대본대로 읽은 녹음 중 사투리 어절이 가장 많은 것) | 396행 |
| v1_qa | 질문에답하기 42,911파일 (문장 163,657) | 사투리 어절 1개 이상, 표준어와 사투리 모두 6~130자 | 76,583행 |
| v1_talk | 2인발화 10,583파일 (문장 77,288) | 사투리 어절 3개 이상, 6~130자 | 10,594행 |

**사투리 어절 수(`n_dialect`)**: 표준어와 사투리 문장을 어절 단위로 맞춘 뒤, 다른 구간만 글자 단위로 비교해 바뀐 어절을 셉니다(`dialect/text.py`의 `diff_words`). 띄어쓰기만 다른 것("세 벌쓱허고"와 "세벌씩 하고")은 세지 않습니다. 같은 함수를 평가 지표에도 씁니다.

```json
{
  "standard": "입력. 표준어 문장",
  "target": "정답. 전라도 사투리 문장",
  "target_source": "script(대본) 또는 dialect(실제 발화 전사)",
  "n_dialect": "사투리 어절 수",
  "dialect_pairs": [["사투리 어절", "표준어 어절"]],
  "dataset": "v1_follow / v1_qa / v1_talk",
  "id": "파일 이름_문장 번호",
  "speaker_id, domain, source, ...": "추적용 메타데이터"
}
```

### 1.2 평가셋과 학습 혼합

사투리가 충분한 행(v1_follow 전체, v1_qa와 v1_talk는 사투리 어절 3개 이상)만 씁니다.

**평가셋 `eval.jsonl` 273행**: v1_follow 33행 + v1_qa 120행 + v1_talk 120행(v1_qa, v1_talk는 사투리 어절 3개, 4개, 5개 이상 각 40행).
- 평가 후보를 한 행씩 검토해(`resources/eval_review.jsonl`, 666행) 부적절한 행을 뺐습니다. 기준은 A 표준어 쪽에 사투리나 오타가 남음, B 표준어와 사투리의 내용이 변환 이상으로 다름, C 뜻을 알기 어려운 조각 문장, D 가림 표시(`#이름#`)나 받아 적기 잡음입니다. 탈락한 행은 학습에서도 뺍니다.
- `#`, 괄호 같은 특수문자가 있는 행은 빼고, 같은 녹음 파일과 같은 표준어 문장은 한 번만 뽑습니다.

**누출 방지**: 학습 후보에서 평가 행과 표준어나 사투리가 같은 행을 뺍니다. 따라말하기는 원본 메타데이터의 대본 연결 오류(실제로는 다른 대본을 읽은 녹음)가 있어서, 평가 대본 문장과 0.8 이상 비슷한 행도 뺍니다.

**학습 혼합**: v1_follow 학습 후보 수(304)를 기준으로 follow : qa : talk 비율을 맞춥니다. qa, talk는 seed 42로 한 번 섞고 앞에서부터 가져오므로 mix1 ⊂ mix2 ⊂ mix3 ⊂ mix4입니다.

| 파일 | 비율 | follow | qa | talk | 합계 |
|---|---|---|---|---|---|
| train_mix1 | 1:1:1 | 304 | 304 | 304 | 912 |
| train_mix2 | 1:2:2 | 304 | 608 | 608 | 1,520 |
| train_mix3 | 1:5:5 | 304 | 1,520 | 1,520 | 3,344 |
| train_mix4 | 전부 | 304 | 19,417 | 10,288 | 30,009 |

## 2. 사투리 사전

`preprocess/build_lexicon.py` → `resources/dialect_lexicon_v1.json` (9,843단어). 규칙 보상과 평가의 "사전 맵핑 단어 수"에 씁니다.

세 데이터 전체의 사투리 표시(`dialect_pairs`)에서 사투리 쪽 단어를 모은 뒤 거릅니다.
1. 가림 표시, 띄어쓰기만 다른 쌍, 여러 어절짜리 표시는 뺌
2. 2글자 이상
3. 서로 다른 발화에서 사투리로 3번 이상 표시된 단어
4. 그 어절이 사투리 문장에 나온 횟수 중 사투리로 표시된 비율이 50% 미만이면 뺌 (예: '인제', '갖고')
5. 표준어 문장에서도 사투리 표시 횟수의 10% 넘게 나오면 뺌
6. 검수(`dialect_lexicon_v1_review.json`): 표준어와 형태가 같은 것, 전국 구어("이케", "증말"), 다른 지역 방언, 전사 오류 607개를 빼고, 2번 표시된 단어 중 전라도 사투리 3,742개와 대표 전라도 사투리(거시기허다, 얼척없다, 했당가 등)를 넣음
7. 원천 모델이 사투리 지시 없이 만든 표준어 답변에서 걸리는 단어는 오탐으로 보고 뺌

매칭은 어절이 사전 단어와 정확히 같을 때만 합니다(어미 규칙 없음). 단어마다 대응 표준어(`standard`)를 저장해서, 보상에서 "입력에 실제로 있던 표준어를 바꾼 사투리"만 셀 수 있게 했습니다.

## 3. SFT

원천 모델은 변환을 거의 하지 못합니다. 평가셋에서 46%는 입력을 그대로 베꼈고, 31%는 설명을 덧붙이거나 입력의 2배 넘게 길어졌습니다. 그래서 강화학습 전에 SFT로 형식과 기본 변환을 먼저 학습합니다.

**프롬프트 결정**: 시스템 메시지에 지시를 넣는 방식(S)은 원천 모델이 입력 문장을 질문으로 받아 대답하거나 사투리 해설을 썼습니다. 사용자 메시지에 지시와 문장을 함께 넣는 방식(U)은 요청을 알아들었으므로 학습과 평가 모두 U를 씁니다. 또 모델 권장값인 repetition_penalty 1.2는 입력 문장 토큰에도 벌점을 줘서 원문을 버리게 만들어, 평가 생성은 1.0으로 합니다.

```
<|im_start|>user
다음 문장을 전라도 사투리로 바꿔줘.

{standard: 표준어 문장}<|im_end|>
<|im_start|>assistant
{target: 사투리 문장}<|im_end|>          ← 이 부분만 손실 계산
```

```bash
# mix1 (912행), 3 epoch, 실효 배치 16, GPU 1장
CUDA_VISIBLE_DEVICES=0 python sft/sft.py --data data/processed/v1_convert/train_mix1.jsonl \
    --out runs/sft/mix1 --epochs 3 --save_parts 3

# mix4 (30,009행), 3 epoch, 실효 배치 64, GPU 2장
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 sft/sft.py \
    --data data/processed/v1_convert/train_mix4.jsonl --out runs/sft/mix4 \
    --epochs 3 --save_parts 3 --micro 32 --accum 1
```

전체 미세조정, AdamW lr 1e-5, warmup 3% 후 cosine, bf16. 답 끝을 `<|im_end|>`로 학습하므로 저장할 때 `generation_config.json`의 종료 토큰에 `<|im_end|>`를 넣습니다. 이것이 빠지면 vLLM이 멈추지 않고 최대 길이까지 이어 씁니다.

## 4. 강화학습

강화학습 프레임워크는 [verl](https://github.com/verl-project/verl) 0.9.1, 롤아웃 생성은 vLLM입니다.

| | 정의 |
|---|---|
| State | 프롬프트 + 지금까지 생성한 토큰 시퀀스 |
| Action | 다음 토큰 선택 (어휘 전체가 action space) |
| Reward | 문장 생성이 끝났을 때 한 번 (5절의 규칙 보상 또는 LLM 채점 보상) |

```bash
python rl/prepare_data.py --mix mix4      # → data/processed/parquet/train_mix4.parquet, val.parquet

# bash rl/run.sh <ppo|dapo> <rule|llm> [hydra 설정...]
MODEL=runs/sft/mix1/ckpt_3of3 RUN_SUFFIX=_sftmix1 CUDA_VISIBLE_DEVICES=0,1 \
    setsid nohup bash rl/run.sh ppo rule > /dev/null 2>&1 &
bash rl/stop.sh rule_ppo_sftmix1          # 이 실행의 process group만 종료
```

**학습 데이터**: train_mix4에서 SFT 시작 모델이 이미 학습한 mix1을 빼고, 정답의 대응 사전 단어가 0개인 행을 뺀 25,160행(qa 16,506, talk 8,654). 규칙 보상은 정답의 대응 단어 수로 나누므로 0인 행은 좋고 나쁨을 가릴 수 없습니다.

| 설정 | PPO | DAPO |
|---|---|---|
| 방식 | critic이 예측한 가치와 비교 (InstructGPT의 RLHF 방식) | 같은 문장의 여러 답변끼리 비교 (GRPO 개선판) |
| 한 step | 문장 480개 x 답변 1개 | 문장 30개 x 답변 16개 = 480개 |
| mini batch | 240 (step당 업데이트 2번) | 15문장 (step당 업데이트 2번) |
| advantage | GAE, γ 1.0, λ 0.95 | 그룹 평균과 표준편차로 정규화 |
| clip ε | 0.2 | 0.2 (low), 0.28 (high, clip-higher) |
| KL | 보상에는 없음, 손실에 low_var_kl x 0.001 | 없음 |
| dynamic sampling | | 그룹 안 보상이 모두 같으면 버리고 다시 생성 |
| lr | actor 1e-6, critic 1e-5 | actor 1e-6 |
| 공통 | 샘플링 temperature 1.0, top-p 1.0 (생성 확률과 학습 확률이 같도록 제한 없음), 최대 응답 256토큰, 전체 미세조정(FSDP, bf16) | |

200 step이면 480 x 200 = 96,000문장으로 학습 데이터 약 3.8 epoch입니다. 10 step마다 평가셋 273행을 greedy로 생성해 사투리 F1을 기록하고(API 없음), 45 step마다 저장합니다.

**구현에서 해결한 문제**
- verl의 PPO critic 로더가 flash-attention 2로 고정돼 있어 flash-attn이 없는 환경에서 실패합니다. verl 파일을 고치지 않고 `rl/verl_patches.py`로 sdpa 로딩으로 바꾸고, ray 작업자에도 적용되도록 `VERL_USE_EXTERNAL_MODULES`로 불러옵니다.
- 일부 서버에서 GPU 사이 직접 전송(NCCL P2P)이 멈춰 FSDP 초기화가 시간 초과로 죽어서 `NCCL_P2P_DISABLE=1`을 기본으로 둡니다.
- verl은 보상 함수의 부가 정보(A, P, N, 토큰 수)를 학습 로그에 남기지 않아서, LLM 채점 결과를 학습 행마다 `judge.jsonl`에 따로 기록합니다.
- 공용 서버라서 종료는 `run.pid`에 적힌 process group만 대상으로 하고, 다른 계정 프로세스가 섞여 있으면 중단합니다(`rl/stop.sh`).

## 5. 보상 함수

`rl/reward.py`. 학습 행에만 보상을 계산하고, 검증 행은 평가 지표(사투리 F1)를 기록합니다.

### 5.1 사전 기반 규칙 보상 (`rule`)

```
sim = 출력과 입력 표준어의 글자 유사도 (문장부호, 공백 제외)
sim <  0.6 : -1
sim >= 0.6 : min(1, 출력의 대응 사전 단어 종류 수 / 정답의 대응 사전 단어 종류 수)
```

**대응 사전 단어**: 출력의 사전 단어 중 그 단어의 표준어 값이 입력 어절에 실제로 있는 것만 셉니다.

```
입력 : 엄청 좋아 예뻐 죽겠어 며느리가
정답 : 겁나 좋아 예뻐 죽겄어 메누리가        → 대응 단어 2개 (죽겠어→죽겄어, 며느리가→메누리가)
출력1: 엄청 좋아 예뻐 죽겄어 며느리가        → 0.5
출력2: 겁나 좋아 예뻐 죽겄어 메누리가. 이 문장은 전라도 사투리로 바꾼 것입니다.
                                          → -1 (유사도 0.6 미만)
```

사전 단어 개수만 세면 원문 뒤에 사투리 단어를 덧붙인 출력이 정답보다 높은 보상을 받습니다. 대응 확인과 유사도 관문은 이 덧붙이기를 막기 위한 장치입니다.

### 5.2 LLM 채점 보상 (`llm`)

규칙 보상은 사전에 없는 맞는 사투리(예: 조끔, 게으릉께)를 세지 못하고, 유사도 0.6을 넘는 짧은 덧붙임은 막지 못합니다. 그래서 Claude Sonnet이 세 항목을 루브릭으로 채점하게 했습니다(`dialect/judge.py`).

| 항목 | 기준 | 점수 |
|---|---|---|
| A 정확성 | 바꿀 만한 곳을 전라도 어휘, 어미, 활용으로 맞게 바꿨는가. 다른 지역 표현이 아닌가. **단어 개수는 보지 않음** | 0, 0.25, 0.5, 0.75, 1 |
| P 뜻 보존 | 주체와 대상, 긍정과 부정, 시제, 발화 의도, 수량과 조건(이유와 조건 구분), 덧붙임(설명, 인사, 되묻기) | 0, 0.25, 0.5, 0.75, 1 |
| N 자연스러움 | 표현들이 한 문장 안에서 실제 전라도 말처럼 이어지는가. 억지로 끼워 넣은 말, 기계적 반복 감점. 사투리가 없으면 0 | 0, 0.25, 0.5, 0.75, 1 |

| 조건 | 보상 |
|---|---|
| 이상 출력 (입력 길이의 2배 초과, 입력에 없는 설명 낱말) | -1 (API 호출 없음) |
| 입력을 그대로 베낌 | 0 (API 호출 없음) |
| P <= 0.25 | -1 |
| P = 0.5 | -0.5 |
| P >= 0.75 | P x (A + N) / 2 |
| 채점 실패 (재시도 후에도 오류, 거절, 파싱 실패) | 0 (기록) |

**설계 근거** (`eval/judge_pilot.py`)
- 정답, 복사, 설명 덧붙임, 부정 뒤집기, 경상도 말, 사투리 끼워 넣기, 입력에 대답하기, 실제 SFT/PPO/DAPO 출력, 정답과 다른 변이형, 짧은 맞장구와 되묻기 등 **설계 샘플 19개**에 기대 점수 범위를 정하고 각 모델로 3번씩 채점했습니다. 최종 기준에서 Sonnet은 19개 중 16개에 3번 모두 같은 점수를 줬습니다.
- Haiku는 정답 뒤 설명 덧붙임과 "이유를 조건으로 바꾼 출력"에 양수 보상을 줘서 제외했습니다. Sonnet과 Opus는 거의 같은 점수를 줘서 비용이 낮은 Sonnet을 씁니다. 실제 모델 출력 200개에서 Sonnet과 Opus의 보상 부호 일치율은 93.5%입니다.
- 사람 판단과도 비교했습니다. 모델 출력 50개를 샘플링해 직접 검토한 결과 46개(92%)에서 Sonnet 채점이 사람 판단과 같았습니다.
- 처음에는 P 0.5 이하를 모두 -1로 했으나, 같은 출력이 0.75와 0.5를 오가면 보상이 1.4만큼 튀고 "조금만 바꾸기"가 안전한 전략이 되어 P 0.5만 -0.5로 완화했습니다.
- 점수만 JSON으로 받고(구조화 출력, 이유 생략), 채점 기준이 담긴 시스템 프롬프트에 프롬프트 캐싱을 걸어 호출당 약 $0.0012로 줄였습니다. 캐시가 식었을 때는 한 호출만 먼저 보내 캐시를 쓰고 나머지를 보내, 동시 호출이 각자 캐시 쓰기 비용을 내지 않게 했습니다.

## 6. 평가

```bash
bash eval/run_infer.sh runs/sft/mix4/ckpt_3of3 sft_mix4 "0 1"   # → runs/eval/sft_mix4/gen.jsonl
python eval/evaluate.py                                        # → runs/eval/results.md
```

평가셋 273행, greedy, repetition_penalty 1.0. API를 쓰지 않습니다.

| 지표 | 정의 |
|---|---|
| 사전 맵핑 단어 수 | 출력 어절 중 사투리 사전 단어와 같은 어절 수 |
| 사투리 Precision | 출력이 입력에서 바꾼 어절 중 정답 사투리 어절과 같은 비율 (과하게 바꾸면 떨어짐) |
| 사투리 Recall | 정답 사투리 어절(정답이 입력에서 바꾼 어절) 중 출력이 맞힌 비율 (덜 바꾸면 떨어짐) |
| 사투리 F1 | 주 지표. 전체 행의 맞힌 수, 바꾼 수, 정답 수를 합쳐 계산(micro) |
| 기록 | 원문 베낌, 이상 출력, 잘림, 다른 지역 표현, 입력 유사도 |

**지표 선택 이유**: 출력 전체의 어절 F1은 바꾸지 않은 어절도 맞힌 것으로 세서, 입력을 그대로 베낀 출력이 0.72가 나옵니다. 입력 유사도로 통과/탈락을 가르면 많이 바꾼 문장일수록 떨어집니다(정답 사투리도 273행 중 6행이 유사도 0.6 미만). 그래서 **입력과 비교해 바뀐 어절만** 정답과 비교합니다.

## 7. 실험과 결과

| 시작 모델 | 알고리즘 | 보상 |
|---|---|---|
| 원천 모델 | PPO | 규칙 |
| 원천 모델 | DAPO | 규칙 |
| SFT (mix1) | PPO | 규칙 |
| SFT (mix1) | DAPO | 규칙 |
| SFT (mix1) | PPO | LLM 채점 |
| SFT (mix1) | DAPO | LLM 채점 |
| SFT (mix4) | PPO, DAPO | 규칙 (+ KL, lr 변경) |

```bash
# 예: SFT(mix4)에서 시작, KL 0.01
MODEL=runs/sft/mix4/ckpt_3of3 RUN_SUFFIX=_sftmix4_kl1e-2 bash rl/run.sh ppo rule actor_rollout_ref.actor.kl_loss_coef=0.01
MODEL=runs/sft/mix4/ckpt_3of3 RUN_SUFFIX=_sftmix4_kl1e-2 bash rl/run.sh dapo rule \
    actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=0.01
# lr 변경
MODEL=runs/sft/mix4/ckpt_3of3 RUN_SUFFIX=_sftmix4_lr3e-6 bash rl/run.sh ppo rule actor_rollout_ref.actor.optim.lr=3e-6
MODEL=runs/sft/mix4/ckpt_3of3 RUN_SUFFIX=_sftmix4_lr3e-7 bash rl/run.sh dapo rule actor_rollout_ref.actor.optim.lr=3e-7
```

### 주요 결과 (평가셋 273행)

| 모델 | 사전 맵핑 | 사투리 P | 사투리 R | 사투리 F1 | 원문 베낌 |
|---|---|---|---|---|---|
| 원천 모델 | 0.00 | 0.00 | 0.00 | 0.00 | 46% (이상 출력 31%) |
| 원천 모델 + DAPO 규칙 (1,000 step) | 0.75 | 0.13 | 0.04 | 0.06 | 29% |
| SFT mix1 (3 epoch) | 1.07 | 0.40 | 0.12 | 0.19 | 33% |
| SFT mix1 + PPO 규칙 (600 step) | 2.43 | 0.28 | 0.21 | 0.24 | 5% |
| SFT mix1 + DAPO 규칙 (1,000 step) | 2.55 | 0.26 | 0.21 | 0.23 | 3% |
| SFT mix4 (3 epoch) | 1.77 | 0.42 | 0.22 | 0.29 | 4% |
| 정답 사투리 (상한) | 2.21 | 1.00 | 1.00 | 1.00 | 0% |

SFT(mix4)에서 시작한 RL은 학습 중 검증(vLLM greedy, 최대 256토큰, 같은 273행)으로 비교했습니다. 모든 저장 체크포인트(45 step 간격과 마지막 step) 중 사투리 F1이 가장 높은 것입니다.

| 실행 (시작 모델 SFT mix4, 규칙 보상) | 체크포인트 | 사투리 P | 사투리 R | 사투리 F1 |
|---|---|---|---|---|
| SFT mix4 (step 0) | | 0.419 | 0.219 | 0.287 |
| **PPO** | **90 step** | **0.383** | **0.300** | **0.337** |
| PPO, KL 0.01 | 270 step | 0.346 | 0.327 | 0.337 |
| PPO, lr 3e-6 | 90 step | 0.293 | 0.320 | 0.306 |
| DAPO | 200 step | 0.343 | 0.328 | 0.335 |
| DAPO, KL 0.01 | 90 step | 0.369 | 0.310 | 0.337 |
| DAPO, lr 3e-7 | 300 step | 0.398 | 0.257 | 0.313 |

### 관찰

1. **원천 모델에서 바로 RL**: 원천 모델은 사투리를 거의 내지 않아 PPO는 보상을 거의 받지 못하고 계속 학습해도 보상이 오르지 않았습니다. DAPO는 한 문장에 16개를 샘플링하므로 가끔 나오는 사투리로 조금 향상됐지만 F1 0.06에 그쳤습니다. → **SFT로 보상을 받을 수 있는 출발점을 만들어야 한다.**
2. **SFT(mix1) 후 규칙 보상**: PPO, DAPO 모두 F1 0.19에서 0.23~0.24로 올랐고, 원문 베낌이 33%에서 3~5%로 줄었습니다. 같은 데이터 양 기준으로 DAPO가 더 빠르게 올랐고, PPO는 11 epoch 이상 학습해도 같은 수준에 수렴했습니다. 다만 RL은 Recall(더 많이 바꾸기)을 올리는 대신 Precision이 0.40에서 0.26~0.28로 떨어졌고, 같은 데이터를 SFT로 학습한 mix4 SFT(0.29)를 따라잡지 못했습니다.
3. **LLM 채점 보상**: 학습 초반에 성능이 떨어졌다가 회복했습니다. 잘못 바꾸면 음수 보상을 받기 때문에 베끼기(0점)가 상대적으로 안전해져서, 모델이 한동안 입력을 거의 베끼다가 돌아온 것입니다. 보상 추이와 최종 성능은 규칙 보상과 큰 차이가 없었습니다.
4. **SFT(mix4) 후 규칙 보상**: 시작 모델의 성능에 따라 RL의 상승 폭이 달랐습니다. 더 잘 학습된 SFT에서 시작하자 RL이 F1을 0.29에서 0.34까지 올렸고, 전체 실험 중 가장 좋은 모델이 나왔습니다. 다만 학습할수록 Recall은 오르지만 Precision이 떨어져(사투리를 과하게 씀) PPO는 90 step 이후 F1이 더 오르지 않았습니다. KL을 0.01로 키우고(DAPO는 KL 추가) lr을 바꿔(PPO 3e-6, DAPO 3e-7) 봤지만 최고 F1을 넘지 못했습니다.

**결론**: 0.5B 모델의 사투리 변환에서는 SFT로 성능을 적정 수준까지 끌어올린 뒤 RL을 하는 것이 효과적이었습니다. 보상을 받아야 성능이 오르므로, 시작 모델이 처음부터 보상을 받을 수 있는지가 RL 성능을 크게 좌우합니다. 원천 모델이나 적은 데이터(mix1)의 SFT에서 시작한 RL은 같은 데이터를 SFT로 학습한 모델을 넘지 못했지만, 충분히 학습된 SFT(mix4)에서 시작한 RL은 F1을 0.29에서 0.34로 더 올렸습니다. 최근 연구도 사전학습에서 많은 지식을 익힌 뒤 짧은 cold start SFT로 정답을 끌어내는 쪽의 상한이 높다고 보고하는데, 0.5B 모델은 사전학습 지식이 적어 SFT의 비중이 더 컸던 것으로 봅니다.

## 8. 학습된 모델

가장 성능이 좋았던 **SFT(mix4) + PPO 규칙 보상 90 step** 체크포인트를 공개합니다(사투리 F1 0.337).

- Hugging Face: https://huggingface.co/jun1990/rl_project
- 모델 카드, 사용법, 라이선스: `hf_model/README.md`

verl FSDP 체크포인트를 HF 형식으로 바꾼 방법:
```bash
python -m verl.model_merger merge --backend fsdp \
    --local_dir runs/rl/rule_ppo_sftmix4/checkpoints/global_step_90/actor --target_dir hf_model
```

이 모델은 [HyperCLOVAX-SEED-Text-Instruct-0.5B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B)의 파생 모델로 HyperCLOVA X SEED Model License Agreement를 따릅니다. HyperCLOVA X SEED Model is licensed under the HyperCLOVA X SEED Model License Agreement, Copyright © NAVER Corp. All Rights Reserved.

## 9. 한계와 다음 단계

- 규칙 보상은 Precision을 직접 보지 않아서, 학습할수록 사투리를 과하게 쓰는 방향으로 갑니다. Precision 성분(바꾼 어절 중 맞는 비율)을 보상에 넣거나 KL을 더 키우는 실험이 필요합니다.
- LLM 채점 보상에서 원문 베낌(0)이 평균 보상보다 높아 학습 초반 베끼기로 수렴할 위험이 있습니다. 베낌 보상을 낮추거나 바꾼 어절 수를 함께 보는 방법을 검토할 수 있습니다.
- 사투리 사전은 세 데이터 전체(평가 문장 포함)로 만들었습니다. 사전 맵핑 단어 수는 참고 지표이고, 주 지표인 사투리 F1은 사전을 쓰지 않습니다.
- 따라말하기는 원본 메타데이터의 대본 연결 오류가 있어 일부 정답이 실제 발화와 다릅니다(평가 후보 검토에서 대부분 걸러냄).
