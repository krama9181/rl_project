"""변환 평가 (v1_convert/eval.jsonl 273행). API를 쓰지 않는다.

점수 1. 사전 맵핑 단어 수 (lex_hits)
  출력 어절 중 전라도 사투리 사전(resources/dialect_lexicon_v1.json) 단어와 같은 어절 수 (중복 포함).

점수 2. 정답 사투리 어절 precision / recall / F1 (주 지표)
  사투리 어절 = 입력 표준어와 비교해 바뀐 어절 (dialect.text.dialect_tokens, 띄어쓰기만 다른 것은 제외)
  gold_d    정답의 사투리 어절 (정답을 입력과 비교)
  out_d     출력의 사투리 어절 (출력을 입력과 비교)
  hit       out_d와 gold_d에 함께 있는 어절 수 (같은 어절이 여러 번이면 적은 쪽 횟수까지)
  precision = hit / out_d 수   출력이 바꾼 어절 중 정답 사투리와 같은 비율 (과하게 바꾸면 떨어짐)
  recall    = hit / gold_d 수  정답 사투리 어절 중 출력이 맞힌 비율 (덜 바꾸면 떨어짐)
  표의 값은 전체 행의 hit, out_d, gold_d를 모두 더해서 계산한다(micro). F1 = 2PR / (P + R)

  "입력 표준어와의 유사도"는 점수로 쓰지 않는다. 많이 바꾼 문장일수록 떨어지기 때문이다
  (정답 사투리도 273행 중 6행이 유사도 0.6 미만). 또 출력 전체의 어절 F1은 바꾸지 않은 어절도 맞힌 것으로 세서,
  입력을 그대로 베낀 출력이 0.72가 나온다. 그래서 바뀐 어절만 비교한다.

기록 (점수에 넣지 않음)
  copy      문장부호와 공백을 빼고 입력과 똑같은 출력
  abnormal  출력 길이 > 입력의 2배, 또는 입력에 없는 설명 낱말(사투리, 전라도, 표준어, 변환, 바꾸)
  trunc     최대 토큰까지 감
  other     다른 지역 사전에 걸린 어절이 있음
  sim_src   입력 표준어와 글자 유사도 (참고)

비교 기준 행: copy(입력 그대로), gold(정답 사투리)
결과: runs/eval/results.md, <모델>/scored.jsonl
사용 예: python eval/evaluate.py                    # runs/eval의 모든 모델
        python eval/evaluate.py base sft_mix4      # 고른 모델만 화면에 출력
"""
import json
import os
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import lexicon as L  # noqa: E402
from dialect import paths  # noqa: E402
from dialect.text import char_sim, dialect_tokens, is_abnormal, is_copy  # noqa: E402

EVAL_DIR = os.path.join(paths.RUNS_DIR, 'eval')


def one(out, src, gold, truncated=False):
    od, gd = dialect_tokens(out, src), dialect_tokens(gold, src)
    hit = sum((Counter(od) & Counter(gd)).values())
    return dict(
        lex_hits=L.count(out)['n_hits'],
        hit=hit, n_out_d=len(od), n_gold_d=len(gd), out_d=od, gold_d=gd,
        copy=is_copy(out, src),
        sim_src=char_sim(out, src),
        other=len(L.match_other(out)) > 0,
        abnormal=is_abnormal(out, src),
        trunc=bool(truncated),
    )


def prf(hit, n_out, n_gold):
    p = hit / n_out if n_out else 0.0
    r = hit / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(rows, field):
    per = []
    for r in rows:
        trunc = r.get('truncated', False) if field == 'output' else False
        per.append(dict(pid=r['pid'], dataset=r['dataset'], n_dialect=r['n_dialect'],
                        **one(r[field], r['source'], r['gold'], trunc)))
    return per


HEAD = ['사전 맵핑 단어 수', '사투리 P', '사투리 R', '사투리 F1', '바꾼 어절/행',
        '원문 베낌', '이상 출력', '잘림', '다른 지역', '입력 유사도']


def agg(per):
    def mean(k):
        v = [x[k] for x in per if x[k] is not None]
        return st.mean(v) if v else 0.0
    hit, no, ng = (sum(x[k] for x in per) for k in ('hit', 'n_out_d', 'n_gold_d'))
    p, r, f = prf(hit, no, ng)
    return [f'{mean("lex_hits"):.2f}', f'{p:.2f}', f'{r:.2f}', f'{f:.2f}',
            f'{no / len(per):.1f}', f'{mean("copy"):.0%}', f'{mean("abnormal"):.0%}', f'{mean("trunc"):.0%}',
            f'{mean("other"):.0%}', f'{mean("sim_src"):.2f}']


def table(title, groups):
    lines = [f'### {title}', '', '| 설정 | n | ' + ' | '.join(HEAD) + ' |', '|---|---|' + '---|' * len(HEAD)]
    for name, per in groups:
        lines.append(f'| {name} | {len(per)} | ' + ' | '.join(agg(per)) + ' |')
    return '\n'.join(lines) + '\n'


def bucket(n):
    return '3' if n <= 3 else '4' if n == 4 else '5+'


def order(name):
    return (not name.startswith('base'), name)   # 원천 모델 먼저, 그다음 이름순


def main():
    names = sys.argv[1:]
    write_md = not names
    if write_md:
        names = sorted((d for d in os.listdir(EVAL_DIR) if os.path.exists(os.path.join(EVAL_DIR, d, 'gen.jsonl'))),
                       key=order)
    files = [os.path.join(EVAL_DIR, n, 'gen.jsonl') for n in names]
    base = [json.loads(l) for l in open(files[0], encoding='utf-8')]
    systems = [('copy(입력 그대로)', evaluate(base, 'source')), ('gold(정답 사투리)', evaluate(base, 'gold'))]
    for f in files:
        rows = [json.loads(l) for l in open(f, encoding='utf-8')]
        per = evaluate(rows, 'output')
        with open(os.path.join(os.path.dirname(f), 'scored.jsonl'), 'w', encoding='utf-8') as fo:
            for r, m in zip(rows, per):
                fo.write(json.dumps(dict(m, output=r['output']), ensure_ascii=False) + '\n')
        systems.append((os.path.basename(os.path.dirname(f)), per))
    md = ['## 변환 평가 (사전 맵핑 단어 수 + 정답 사투리 어절 P/R/F1)', '', table('전체', systems)]
    for ds in ['v1_follow', 'v1_qa', 'v1_talk']:
        md.append(table(ds, [(n, [x for x in p if x['dataset'] == ds]) for n, p in systems]))
    for b in ['3', '4', '5+']:
        md.append(table(f'정답 사투리 어절 {b}개', [(n, [x for x in p if bucket(x['n_dialect']) == b]) for n, p in systems]))
    print('\n'.join(md))
    if write_md:
        with open(os.path.join(EVAL_DIR, 'results.md'), 'w', encoding='utf-8') as fo:
            fo.write('\n'.join(md))


if __name__ == '__main__':
    main()
