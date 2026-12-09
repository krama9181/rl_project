---
license: other
license_name: hyperclovax-seed
license_link: LICENSE
base_model: naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B
language:
- ko
pipeline_tag: text-generation
library_name: transformers
tags:
- dialect
- jeolla
- korean
- ppo
- rlhf
---

# HyperCLOVAX-SEED-0.5B-Jeolla-Convert

**Powered by HyperCLOVA X**

표준어 문장을 입력받아 뜻은 그대로 두고 **전라도 사투리로 바꾸는** 모델입니다.
[HyperCLOVAX-SEED-Text-Instruct-0.5B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B)를
SFT 후 강화학습(PPO, 사전 기반 규칙 보상)으로 학습했습니다.

```
입력: 여기는 앞에 공사하고 있으니까 주차하면 안 될 거 같고 저기 있는 건물 지하 주차장으로 가는 것이 좋을 거 같은데요
출력: 여그는 앞에 공사허고 있으니까 주차허믄 안 될 거 같고 저기 있는 건물 지하 주차장으로 가는 것이 좋을 거 같은디요
```

## 사용법

학습과 같은 프롬프트(시스템 메시지 없이 사용자 메시지에 지시와 문장)를 쓰고, greedy 생성, repetition_penalty 1.0을 권장합니다.
repetition_penalty를 높이면 입력 문장의 토큰에도 벌점이 걸려 원문을 버리는 경향이 있습니다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "jun1990/rl_project"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()

text = "엄청 좋아 예뻐 죽겠어 며느리가"
chat = [{"role": "tool_list", "content": ""},
        {"role": "user", "content": f"다음 문장을 전라도 사투리로 바꿔줘.\n\n{text}"}]
prompt = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
inputs = tok(prompt, return_tensors="pt")
out = model.generate(**inputs, do_sample=False, max_new_tokens=256)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## 학습

| 단계 | 내용 |
|---|---|
| 데이터 | AI Hub 한국어 방언 발화(전라도)의 1인발화 따라말하기, 1인발화 질문에답하기, 2인발화에서 만든 (표준어, 사투리) 문장 쌍 |
| SFT | 학습 혼합 mix4 30,009행, 전체 미세조정 3 epoch, lr 1e-5 cosine, 실효 배치 64 |
| RL | verl PPO, 25,160행, step당 문장 480개 x 답변 1개, GAE(γ 1.0, λ 0.95), clip 0.2, KL loss 0.001(low_var_kl), actor lr 1e-6, critic lr 1e-5 |
| 보상 | 출력과 입력의 글자 유사도 0.6 미만이면 -1, 아니면 min(1, 출력의 대응 사전 단어 수 / 정답의 대응 사전 단어 수) |
| 체크포인트 | PPO 90 step (학습 중 검증 사투리 F1이 가장 높았던 체크포인트) |

## 평가

평가셋 273문장(학습과 겹치지 않음). 사투리 F1은 입력에서 바뀐 어절만 정답 사투리 어절과 비교한 값입니다(전체 문장 합산 micro).
아래 값은 학습 중 검증(vLLM greedy, 최대 256토큰) 기준입니다.

| 모델 | 사투리 Precision | 사투리 Recall | 사투리 F1 |
|---|---|---|---|
| SFT (mix4, RL 시작 모델) | 0.419 | 0.219 | 0.287 |
| **이 모델 (SFT + PPO 90 step)** | **0.383** | **0.300** | **0.337** |

## 한계

- 0.5B 모델이라 정답 사투리 어절의 약 30%만 맞힙니다. 바꿀 곳 일부를 표준어로 남기는 경우가 많습니다.
- 전라도 안에서도 지역과 화자에 따라 형태가 다른데, 학습 데이터의 전사 형태를 따릅니다.

## 라이선스

이 모델은 HyperCLOVA X SEED 모델의 파생 모델이며 [HyperCLOVA X SEED Model License Agreement](LICENSE)를 따릅니다(NOTICE 참고).
원 모델 대비 모델 가중치(model.safetensors)를 SFT와 강화학습으로 수정했습니다.

**사용 제한 (License 2.3 Prohibited Use Policy)**: 이 모델을 사용하거나 재배포하는 사람은 HyperCLOVA X SEED Model License Agreement 2.3절의 사용 제한을 따라야 합니다.
관련 법령을 위반하는 목적의 사용, 특히 불법 감시, 동의 없는 생체 정보 수집이나 처리, 개인이나 집단에 대한 괴롭힘, 학대, 위협, 고의적 기만을 위한 사용을 금지합니다.
