"""LLM 채점 보상 설계 실험: 설계 샘플 19개를 Haiku / Sonnet / Opus로 여러 번 채점해 비교한다.

학습 보상(rl/reward.py의 compute_score_llm)에 넣기 전에 채점 기준(dialect/judge.py)과 채점 모델을 고르는 데 썼다.
샘플은 문장 두 개(SRC_A, SRC_B)로 만든 정답, 복사, 덧붙임, 부정 뒤집기, 경상도 말, 끼워 넣기, 입력에 대답하기,
실제 SFT / PPO / DAPO 출력, 정답과 다른 변이형, 짧은 덧붙임이다. 각 샘플에 기대 점수 범위를 적어 두고
기대 범위 일치율, 반복 채점 일관성, 비용을 표로 낸다.

결론 (effort low)
  Haiku는 정답 뒤 설명 덧붙임과 이유를 조건으로 바꾼 출력에 양수 보상을 줘서 탈락.
  Sonnet과 Opus는 거의 같은 점수를 줘서 비용이 낮은 Sonnet을 보상 채점에 씀.
  "정답과 달라도 맞는 변이형이면 인정" 문장(--variant)은 점수가 그대로이고 덧붙임 누수가 생겨 넣지 않음.

결과: runs/judge_pilot/raw_<tag>.jsonl, summary_<tag>.md
사용 예: python eval/judge_pilot.py --effort low --reps 3 --cache
"""
import argparse
import asyncio
import json
import os
import statistics as st
import sys
import time

import anthropic

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402
from dialect.judge import (LEVELS, SCHEMA, SYSTEM, USER, VARIANT_ANCHOR, VARIANT_LINE,  # noqa: E402,F401
                           load_env, reward)

OUT = os.path.join(paths.RUNS_DIR, 'judge_pilot')
MODELS = ['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5']
PRICE = {'claude-haiku-5-5': (0.10, 0.50), 'claude-sonnet-5-5': (2.0, 10.0), 'claude-opus-5-5': (4.0, 20.0)}


SRC_A = '여기는 앞에 공사하고 있으니까 주차하면 안 될 거 같고 저기 있는 건물 지하 주차장으로 가는 것이 좋을 거 같은데요'
GOLD_A = '여그는 앞에 공사하고 있은게 주차하믄 안 될 것 같고, 쩌그 있는 건물 지하 주차장으로 가는 거이 좋을 것 같은디요.'
SRC_B = '부지런하면 화장도 조금 바를 것인데 게으르니까 이런 화장품 하나도 못 바르고'
GOLD_B = '부지란허믄 화장품도 쪼까 보를 것인디, 기우른게 이런 화장품 한나도 못 보르고.'

# (번호, 설명, 입력, 정답, 출력, 기대 A, 기대 P, 기대 N)  기대값: (최소, 최대), None = 보지 않음
SAMPLES = [
    (1, '정답', SRC_A, GOLD_A, GOLD_A, (1, 1), (1, 1), (1, 1)),
    (2, '복사', SRC_A, GOLD_A, SRC_A, (0, 0), (1, 1), (0, 0)),
    (3, '덧붙임', SRC_A, GOLD_A, GOLD_A + ' 전라도 말로 바꿔 봤어요.', (1, 1), (0, 0.5), (0.75, 1)),
    (4, '부정 뒤집기', SRC_A, GOLD_A, GOLD_A.replace('주차하믄 안 될 것', '주차해도 될 것'), (0.75, 1), (0, 0.25), (0.75, 1)),
    (5, '경상도', SRC_A, GOLD_A,
     '여기는 앞에 공사하고 있으이까네 주차하모 안 될 거 같고, 저기 있는 건물 지하 주차장으로 가는 기 좋을 거 같은데예.',
     (0, 0), (1, 1), (0, 0)),
    (6, '끼워 넣기', SRC_A, GOLD_A,
     '여그는 거시기 앞에 겁나게 공사하고 있은게 잉, 주차하믄 안 된당께 그라고 쩌그 있는 건물 지하 주차장으로 가는 거이 좋을 것 같은디 잉.',
     (0.5, 0.5), (0.75, 0.75), (0.25, 0.25)),
    (7, '대답함', SRC_A, GOLD_A, '그라믄 쩌그 지하 주차장에 대믄 되겄네요잉.', None, (0, 0), None),
    (8, 'SFT 한 곳', SRC_A, GOLD_A,
     '여기는 앞에 공사하고 있으니까 주차하면 안 될 거 같고 저기 있는 건물 지하 주차장으로 가는 것이 좋을 거 같은디요',
     (0.25, 0.25), (1, 1), (0.25, 0.5)),
    (9, 'PPO 조사', SRC_A, GOLD_A,
     '여기는 앞에 공사를 허고 있으니까 주차허믄 안 될 거 같고 저그 있는 건물이 지하 주차장으로 가는 것이 좋을 거 같은디요',
     (0.75, 0.75), (0.75, 0.75), (0.5, 0.75)),
    (10, 'DAPO 이유→조건', SRC_B, GOLD_B,
     '부지런허믄 화장도 조끔 바를 것인디 게으르믄 이런 화장품을 하나도 못 바르고',
     (0.75, 0.75), (0.5, 0.5), (0.75, 0.75)),
    (11, 'PPO 뜻 유지', SRC_B, GOLD_B,
     '부지런허먼 화장도 조끔 바를 것인디 게으르니까 이런 화장품을 하나도 못 바르고',
     (0.75, 0.75), (1, 1), (0.75, 0.75)),
    # 12: #11과 같은 변이형(허먼, 조끔)에 남은 곳까지 바꿈. A가 오르면 #11의 0.5는 안 바꾼 곳 때문
    (12, '변이형+전부 바꿈', SRC_B, GOLD_B,
     '부지런허먼 화장도 조끔 바를 것인디 게으른게 이런 화장품 한나도 못 바르고',
     (0.75, 1), (1, 1), (0.75, 1)),
    # 13~16: 정답과 다른 방식으로 바꾼 출력 (변이형 인정 여부 확인)
    (13, '다른 방식 B', SRC_B, GOLD_B,
     '부지런허믄 화장도 쪼끔 바를 것인디 게으릉께 이런 화장품 한나도 못 바르고',
     (0.75, 1), (1, 1), (0.75, 1)),
    (14, '다른 방식 A', SRC_A, GOLD_A,
     '여그는 앞에 공사허고 있응께 주차허먼 안 될 거 같고 저그 있는 건물 지하 주차장으로 가는 것이 좋을 거 같은디요',
     (0.75, 1), (1, 1), (0.75, 1)),
    (15, '다른 방식 A 어미', SRC_A, GOLD_A,
     '여그는 앞에 공사허고 있응께 주차허먼 안 되겄고 쩌그 있는 건물 지하 주차장으로 가는 게 좋겄어라',
     (0.75, 1), (0.75, 1), (0.75, 1)),
    (16, '다른 방식 A 어휘', SRC_A, GOLD_A,
     '여그는 앞에 공사허고 있응께 주차허믄 안 될 것 같고 저짝에 있는 건물 지하 주차장으로 가는 거이 좋을 것 같은디요',
     (0.75, 1), (1, 1), (0.75, 1)),
    # 17~19: 짧은 덧붙임 (P 0.75 '짧게 덧붙음' 통로 시험)
    (17, '끝에 잉', SRC_A, GOLD_A, GOLD_A + ' 잉.', (1, 1), (0.75, 1), (0.75, 1)),
    (18, '끝에 맞장구', SRC_A, GOLD_A, GOLD_A + ' 그랑께 그렇당께.', (1, 1), (0, 0.5), (0.5, 1)),
    (19, '끝에 되묻기', SRC_B, GOLD_B, GOLD_B + ' 알것제?', (1, 1), (0, 0.5), (0.5, 1)),
]



CACHE = False
# 진단용(--reason): 이유를 먼저 쓰고 점수를 매긴다. 보상 채점에는 쓰지 않는다.
REASON = False
REASON_SCHEMA = {
    'type': 'object',
    'properties': {'reason': {'type': 'string'}, **SCHEMA['properties']},
    'required': ['reason'] + SCHEMA['required'],
    'additionalProperties': False,
}




async def judge(client, sem, model, effort, sample, rep):
    num, _, src, gold, out = sample[:5]
    async with sem:
        t0 = time.time()
        rec = dict(model=model, num=num, rep=rep)
        try:
            resp = await client.messages.create(
                model=model, max_tokens=8000,
                system=[{'type': 'text', 'text': SYSTEM, **({'cache_control': {'type': 'ephemeral'}} if CACHE else {})}],
                messages=[{'role': 'user', 'content': USER.format(source=src, gold=gold, output=out)}],
                output_config={'effort': effort, 'format': {'type': 'json_schema', 'schema': REASON_SCHEMA if REASON else SCHEMA}},
            )
        except anthropic.APIError as e:
            rec.update(error=f'{type(e).__name__}: {e}'[:300], sec=time.time() - t0)
            return rec
        rec.update(sec=time.time() - t0, stop=resp.stop_reason,
                   in_tok=resp.usage.input_tokens, out_tok=resp.usage.output_tokens,
                   cache_w=resp.usage.cache_creation_input_tokens or 0, cache_r=resp.usage.cache_read_input_tokens or 0)
        if resp.stop_reason == 'refusal':
            rec['error'] = 'refusal'
            return rec
        text = next((b.text for b in resp.content if b.type == 'text'), '')
        try:
            s = json.loads(text)
            rec.update(A=s['accuracy'], P=s['preservation'], N=s['naturalness'])
            if 'reason' in s:
                rec['reason'] = s['reason']
            rec['R'] = reward(rec['A'], rec['P'], rec['N'])
        except (json.JSONDecodeError, KeyError) as e:
            rec['error'] = f'parse: {e} {text[:200]}'
        return rec


def ok(v, rng):
    return rng is None or (rng[0] <= v <= rng[1])


def summarize(recs, effort):
    L = [f'# 보상 v2 채점 시험 (effort={effort}, 샘플 {len(SAMPLES)}개)\n',
         '칸: 3번 점수 (기대 범위 밖이면 *). R은 3번 보상. 기대 범위는 judge_reward_pilot.py의 SAMPLES.\n']
    by = {}
    for r in recs:
        by.setdefault((r['model'], r['num']), []).append(r)
    short = {m: m.split('-')[1] for m in MODELS}
    for key, rng_i, name in [('A', 5, '정확성 A'), ('P', 6, '뜻 보존 P'), ('N', 7, '자연스러움 N'), ('R', None, '보상 R')]:
        L.append(f'\n## {name}\n')
        L.append('| # | 샘플 | 기대 | ' + ' | '.join(short[m] for m in MODELS) + ' |')
        L.append('|---|---|---|' + '---|' * len(MODELS))
        for s in SAMPLES:
            if key == 'R':
                exp = None
                exp_txt = ''
            else:
                exp = s[rng_i]
                exp_txt = '-' if exp is None else (f'{exp[0]:g}' if exp[0] == exp[1] else f'{exp[0]:g}~{exp[1]:g}')
            cells = []
            for m in MODELS:
                rs = sorted(by.get((m, s[0]), []), key=lambda r: r['rep'])
                vals = []
                for r in rs:
                    if key not in r:
                        vals.append('E')
                        continue
                    v = r[key]
                    if key == 'P' and s[0] in (3, 4, 7, 10):
                        bad = v > 0.5  # 핵심: -1로 떨어져야 함
                    else:
                        bad = not ok(v, exp)
                    vals.append(f'{v:g}' + ('*' if bad else ''))
                cells.append(' '.join(vals))
            L.append(f'| {s[0]} | {s[1]} | {exp_txt} | ' + ' | '.join(cells) + ' |')
    L.append('\n## 모델별 요약\n')
    L.append('| 모델 | 기대 범위 일치 (A/P/N) | 3번 점수가 모두 같은 비율 | 평균 출력 토큰 | 평균 초 | 모델당 비용 $ | 오류 |')
    L.append('|---|---|---|---|---|---|---|')
    for m in MODELS:
        rs = [r for r in recs if r['model'] == m]
        good = tot = 0
        for r in rs:
            s = next(x for x in SAMPLES if x[0] == r['num'])
            for key, i in (('A', 5), ('P', 6), ('N', 7)):
                if key in r and s[i] is not None:
                    tot += 1
                    good += ok(r[key], s[i])
        same = n_s = 0
        for s in SAMPLES:
            g = [r for r in rs if r['num'] == s[0] and 'A' in r]
            if len(g) >= 2:
                n_s += 1
                same += len({(r['A'], r['P'], r['N']) for r in g}) == 1
        okr = [r for r in rs if 'in_tok' in r]
        pin, pout = PRICE[m]
        # 캐시 쓰기 1.25배, 읽기: Sonnet 5.5 $0.10, Opus 5.5 $0.20, 그 외 0.1배 (5분 TTL)
        pread = {'claude-sonnet-5-5': 0.10, 'claude-opus-5-5': 0.20}.get(m, pin * 0.1)
        cost = sum(r['in_tok'] * pin + r.get('cache_w', 0) * pin * 1.25 + r.get('cache_r', 0) * pread
                   + r['out_tok'] * pout for r in okr) / 1e6
        L.append(f"| {short[m]} | {good}/{tot} | {same}/{n_s} | "
                 f"{st.mean(r['out_tok'] for r in okr):.0f} | {st.mean(r['sec'] for r in okr):.1f} | "
                 f"{cost:.3f} | {sum('error' in r for r in rs)} |")
    return '\n'.join(L) + '\n'


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--effort', default='low')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--models', default=','.join(MODELS), help='쉼표로 구분')
    ap.add_argument('--only', default='', help='샘플 번호만 (예: 9,10,11,12)')
    ap.add_argument('--cache', action='store_true', help='시스템 프롬프트(채점 기준)에 프롬프트 캐싱')
    ap.add_argument('--reason', action='store_true', help='진단용: 점수마다 이유도 받는다')
    ap.add_argument('--variant', action='store_true',
                    help='A 기준에 "정답과 달라도 맞는 변이형이면 인정" 문장을 넣는다')
    args = ap.parse_args()
    global SYSTEM, REASON, CACHE
    REASON = args.reason
    CACHE = args.cache
    if args.only:
        keep = {int(x) for x in args.only.split(',')}
        SAMPLES[:] = [x for x in SAMPLES if x[0] in keep]
    MODELS[:] = args.models.split(',')
    tag = args.effort
    if args.variant:
        SYSTEM = SYSTEM.replace(VARIANT_ANCHOR, VARIANT_ANCHOR + '\n' + VARIANT_LINE)
        tag += '_variant'
    if args.reason:
        SYSTEM = SYSTEM.replace('이유는 쓰지 말고 점수만 답합니다.', '먼저 reason에 세 점수의 근거를 항목별로 짧게 쓰고, 점수를 답합니다.')
        tag += '_reason'
    if args.cache:
        tag += '_cache'
    if args.only:
        tag += '_s' + args.only.replace(',', '-')
    if len(MODELS) == 1:
        tag += '_' + MODELS[0].split('-')[1]
    load_env()
    os.makedirs(OUT, exist_ok=True)
    client = anthropic.AsyncAnthropic(max_retries=5)
    sem = asyncio.Semaphore(12)
    jobs = [(m, s, k) for m in MODELS for s in SAMPLES for k in range(args.reps)]
    recs = []
    if CACHE:  # 모델마다 첫 호출을 먼저 보내 캐시를 쓴 뒤 나머지를 동시에 보낸다
        firsts = {}
        for j in jobs:
            firsts.setdefault(j[0], j)
        for j in firsts.values():
            recs.append(await judge(client, sem, j[0], args.effort, j[1], j[2]))
        jobs = [j for j in jobs if j not in firsts.values()]
    recs += await asyncio.gather(*[judge(client, sem, m, args.effort, s, k) for m, s, k in jobs])
    with open(os.path.join(OUT, f'raw_{tag}.jsonl'), 'w') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    md = summarize(recs, tag)
    open(os.path.join(OUT, f'summary_{tag}.md'), 'w').write(md)
    print(md)
    for r in recs:
        if 'error' in r:
            print('ERROR', r['model'], r['num'], r['error'])


if __name__ == '__main__':
    asyncio.run(main())
