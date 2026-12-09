"""verl 0.9.1 보정 모듈. run.sh에서 VERL_USE_EXTERNAL_MODULES=verl_patches로 불러온다.
(critic.model.external_lib 설정만으로는 ray 작업자 프로세스에 적용되지 않아서 환경 변수로 불러온다.)

PPO critic 로더(verl.utils.model.load_valuehead_model)는 attn_implementation='flash_attention_2'가
고정돼 있다. flash-attn이 없는 환경(torch 2.11 + CUDA 13)에서도 돌도록 같은 동작을 sdpa로 바꾼다.
verl 패키지 파일은 고치지 않는다.
"""
import verl.utils.model as _vm


def load_valuehead_model(local_path, torch_dtype, model_config, trust_remote_code):
    from transformers import AutoModelForTokenClassification

    return AutoModelForTokenClassification.from_pretrained(
        pretrained_model_name_or_path=local_path,
        torch_dtype=torch_dtype,
        config=model_config,
        attn_implementation='sdpa',
        trust_remote_code=trust_remote_code,
    )


_vm.load_valuehead_model = load_valuehead_model
