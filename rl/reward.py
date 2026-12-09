"""verl 보상 함수 2종 (run.sh의 REWARD 인자로 고른다).

rule  compute_score_rule : 사전 기반 규칙 보상 (API 호출 없음)
llm   compute_score_llm  : 규칙 검사 + Claude Sonnet 채점 보상

학습 행(extra_info.split == 'train')에만 보상을 계산하고, 검증 행(split == 'val')은 두 보상 모두
API를 쓰지 않고 평가 지표(정답 사투리 어절 F1, eval/evaluate.py와 같은 계산)를 score로 남긴다.
그래서 학습 로그의 검증 점수가 곧 평가셋 사투리 F1이다.

---------------------------------------------------------------------------
1. 규칙 보상 (compute_score_rule)
  sim   = 출력과 입력 표준어의 글자 유사도 (문장부호, 공백 제외 difflib)
  sim < 0.6  -> -1   (뜻을 잃었거나, 원문을 버리고 다른 말을 함)
  sim >= 0.6 -> min(1, aligned / gold_aligned)
    aligned      출력의 사전 단어 중 그 단어의 표준어 값이 입력 어절에 있는 것의 종류 수
    gold_aligned 정답의 같은 값 (학습 데이터는 1 이상인 행만 씀)
  예: 입력 "엄청 좋아 예뻐 죽겠어 며느리가", 정답 "겁나 좋아 예뻐 죽겄어 메누리가" (gold_aligned 2)
      출력 "엄청 좋아 예뻐 죽겄어 며느리가" -> 0.5
  대응 확인 없이 사전 단어 수만 세면, 원문 뒤에 사투리 단어를 덧붙인 출력이 정답보다 높은 보상을 받는다.

2. LLM 채점 보상 (compute_score_llm)
  1단계 규칙 검사 (API 호출 없음)
    이상 출력: 출력 길이 > 입력의 2배, 또는 입력에 없는 설명 낱말 -> -1
    원문 베낌: 문장부호와 공백을 빼고 입력과 같음 -> 0
  2단계 채점: Claude Sonnet, effort low, 구조화 출력으로 점수 JSON만 받음(이유 없음),
    시스템 프롬프트(채점 기준)에 프롬프트 캐싱. 채점 기준과 보상 식은 dialect/judge.py.
    A 정확성, P 뜻 보존, N 자연스러움 (각각 0 / 0.25 / 0.5 / 0.75 / 1)
  3단계 보상: P <= 0.25 -> -1, P = 0.5 -> -0.5, 아니면 P x (A + N) / 2
  채점 실패(재시도 후에도 API 오류, 거절, 파싱 실패) -> 0, judge_failed = 1로 기록

  캐시 데우기: 캐시가 식었으면(마지막 응답 후 4분) 한 호출만 먼저 보내 캐시를 쓰고 나머지는 기다린다.
    한꺼번에 보내면 여러 호출이 각자 캐시 쓰기 비용(1.25배)을 낸다. 캐시 유지 시간은 5분.
  verl은 reward_extra_info(A, P, N, 토큰 수)를 학습 로그에 남기지 않아서,
    학습 행마다 JUDGE_LOG 파일(run.sh가 runs/rl/<이름>/judge.jsonl로 지정)에 한 줄씩 적는다.
---------------------------------------------------------------------------
"""
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import judge as J  # noqa: E402
from dialect import lexicon as L  # noqa: E402
from dialect.text import char_sim, dialect_tokens, is_abnormal, is_copy  # noqa: E402

SIM_THRESH = 0.6


def _val_metrics(out, src, gold):
    """검증 행: 정답 사투리 어절 F1 (행 단위)과 집계용 값. 평가표의 micro P/R은 d_hit, d_out, d_gold 합으로 다시 계산한다."""
    from collections import Counter
    od, gd = dialect_tokens(out, src), dialect_tokens(gold, src)
    hit = sum((Counter(od) & Counter(gd)).values())
    p = hit / len(od) if od else 0.0
    r = hit / len(gd) if gd else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(score=f1, lex_hits=float(L.count(out)['n_hits']), d_hit=float(hit), d_out=float(len(od)),
                d_gold=float(len(gd)), copy=float(is_copy(out, src)), abnormal=float(is_abnormal(out, src)),
                other=float(len(L.match_other(out)) > 0), sim_src=float(char_sim(out, src)),
                resp_chars=float(len(out)))


# ---------------------------------------------------------------------------
# 1. 규칙 보상
# ---------------------------------------------------------------------------
def compute_score_rule(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    src = extra_info['standard']
    if extra_info.get('split') == 'val':
        return _val_metrics(solution_str, src, ground_truth)
    gold = int(extra_info['gold_aligned'])
    sim = char_sim(solution_str, src)
    ok = sim >= SIM_THRESH
    al = L.aligned(solution_str, src) if ok else 0
    ratio = min(1.0, al / gold) if gold > 0 else 0.0
    score = ratio if ok else -1.0
    return dict(score=score, sim=sim, passed=float(ok), aligned=float(al), aligned_ratio=ratio,
                copy=float(is_copy(solution_str, src)), abnormal=float(is_abnormal(solution_str, src)),
                resp_chars=float(len(solution_str)))


# ---------------------------------------------------------------------------
# 2. LLM 채점 보상
# ---------------------------------------------------------------------------
CJ_MODEL = os.environ.get('JUDGE_MODEL', 'claude-sonnet-5-5')
CJ_EFFORT = 'low'
CJ_CONCURRENCY = int(os.environ.get('JUDGE_CONCURRENCY', '8'))  # 보상 worker 하나당 동시 호출 수
CJ_ATTEMPTS = 3
CJ_WARM_SEC = 240
_cj = dict(client=None, sem=None, lock=None, warm_until=0.0)


def _cj_setup():
    if _cj['client'] is None:
        import anthropic
        J.load_env()
        _cj['client'] = anthropic.AsyncAnthropic(max_retries=5, timeout=120)
        _cj['sem'] = asyncio.Semaphore(CJ_CONCURRENCY)
        _cj['lock'] = asyncio.Lock()
    return _cj['client']


async def _cj_call(src, gold, out):
    """A, P, N과 토큰 사용량. 실패하면 scores = None."""
    import anthropic
    client = _cj_setup()
    use = dict(judge_in_tok=0.0, judge_out_tok=0.0, judge_cache_w=0.0, judge_cache_r=0.0)
    for attempt in range(CJ_ATTEMPTS):
        try:
            async with _cj['sem']:
                resp = await client.messages.create(
                    model=CJ_MODEL, max_tokens=8000,
                    system=[{'type': 'text', 'text': J.SYSTEM, 'cache_control': {'type': 'ephemeral'}}],
                    messages=[{'role': 'user', 'content': J.USER.format(source=src, gold=gold, output=out)}],
                    output_config={'effort': CJ_EFFORT, 'format': {'type': 'json_schema', 'schema': J.SCHEMA}},
                )
        except anthropic.APIError:
            await asyncio.sleep(5 * (attempt + 1))
            continue
        u = resp.usage
        use['judge_in_tok'] += u.input_tokens
        use['judge_out_tok'] += u.output_tokens
        use['judge_cache_w'] += u.cache_creation_input_tokens or 0
        use['judge_cache_r'] += u.cache_read_input_tokens or 0
        _cj['warm_until'] = time.time() + CJ_WARM_SEC
        if resp.stop_reason == 'refusal':
            return None, use
        text = next((b.text for b in resp.content if b.type == 'text'), '')
        try:
            s = json.loads(text)
            a, p, n = (float(s[k]) for k in ('accuracy', 'preservation', 'naturalness'))
            if all(v in J.LEVELS for v in (a, p, n)):
                return (a, p, n), use
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
    return None, use


async def _cj_judge(src, gold, out):
    _cj_setup()
    if time.time() >= _cj['warm_until']:
        async with _cj['lock']:
            if time.time() >= _cj['warm_until']:
                return await _cj_call(src, gold, out)
    return await _cj_call(src, gold, out)


async def _llm_score(solution_str, ground_truth, extra_info):
    src = extra_info['standard']
    abnormal = is_abnormal(solution_str, src)
    copy = is_copy(solution_str, src)
    rec = dict(abnormal=float(abnormal), copy=float(copy), judge_called=0.0, judge_failed=0.0,
               A=-1.0, P=-1.0, N=-1.0, judge_in_tok=0.0, judge_out_tok=0.0, judge_cache_w=0.0, judge_cache_r=0.0,
               resp_chars=float(len(solution_str)))
    if abnormal:
        return dict(score=-1.0, **rec)
    if copy:
        return dict(score=0.0, **rec)
    scores, use = await _cj_judge(src, ground_truth, solution_str)
    rec.update(use, judge_called=1.0)
    if scores is None:
        rec['judge_failed'] = 1.0
        return dict(score=0.0, **rec)
    a, p, n = scores
    rec.update(A=a, P=p, N=n)
    return dict(score=float(J.reward(a, p, n)), **rec)


async def compute_score_llm(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if extra_info.get('split') == 'val':
        return _val_metrics(solution_str, extra_info['standard'], ground_truth)
    res = await _llm_score(solution_str, ground_truth, extra_info)
    path = os.environ.get('JUDGE_LOG')
    if path:
        line = json.dumps(dict(t=round(time.time(), 1), id=extra_info.get('id'), out=solution_str, **res),
                          ensure_ascii=False)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    return res
