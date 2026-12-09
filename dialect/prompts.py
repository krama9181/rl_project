"""변환 프롬프트. SFT, RL, 평가가 모두 같은 프롬프트를 쓴다.

U  (기본) 시스템 메시지 없이 사용자 메시지에 지시와 문장을 넣는다.
U2 U에 "변환한 문장만 답하라"는 지시를 더한 것 (원천 모델 비교용)
S  시스템 메시지에 지시, 사용자 메시지에 문장만 (원천 모델 비교용)

원천 모델 시험에서 S는 입력을 질문으로 받아 대답하거나 설명을 붙였고, U는 변환 요청을 알아들었다.
그래서 학습과 평가는 U로 한다.
"""

INSTRUCTION = '입력으로 들어온 문장을 전라도 사투리로 바꿔줘. 뜻은 그대로 두고 말투만 바꾸고, 바꾼 문장만 답해.'
PROMPTS = {
    'U': dict(system=None, user='다음 문장을 전라도 사투리로 바꿔줘.\n\n{text}'),
    'U2': dict(system=None, user='다음 문장을 전라도 사투리로 바꿔줘. 입력된 표준어를 사투리로 변환한 문장만 답변해줘. '
                                 '그외에는 추가 설명하지마.\n\n{text}'),
    'S': dict(system=INSTRUCTION, user='{text}'),
}


def build_chat(text, key='U'):
    """HyperCLOVAX 채팅 템플릿용 메시지 목록. 이 모델 템플릿은 tool_list 역할을 맨 앞에 둔다."""
    p = PROMPTS[key]
    chat = [{'role': 'tool_list', 'content': ''}]
    if p['system']:
        chat.append({'role': 'system', 'content': p['system']})
    chat.append({'role': 'user', 'content': p['user'].format(text=text)})
    return chat
