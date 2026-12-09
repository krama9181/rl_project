"""전라도 사투리 사전 v1을 만든다 (resources/dialect_lexicon_v1.json).

사전은 규칙 보상(rl/reward.py)과 평가의 "사전 맵핑 단어 수"에 쓴다.
입력: v1_follow/v1_follow.jsonl, v1_qa/v1_qa_all.jsonl, v1_talk/v1_talk_all.jsonl 전체.
  사투리 문장은 target, 표준어 문장은 standard, 사투리 표시는 dialect_pairs.
매칭: 어절(문장부호 제거)이 사전 단어와 정확히 같을 때만. 어미 규칙은 쓰지 않는다.

규칙
1. dialect_pairs의 사투리 쪽 단어를 모은다. '#'이 들어간 가림 표시, 띄어쓰기만 다른 쌍,
   여러 어절짜리 표시는 뺀다. 문장부호를 지운다.
2. 2글자 이상만 (MIN_LEN).
3. 사투리로 3번 이상 표시된 단어만 남긴다 (MIN_COUNT).
4. 표시 비율 = 사투리 문장 전체에서 그 어절이 나온 횟수 중 사투리로 표시된 횟수. 50% 미만이면 뺀다 (MIN_PRECISION).
   예: 표준어와 같은 '인제', '갖고'.
5. 표준어 문장(standard)에서 나온 횟수가 사투리 표시 횟수의 10%를 넘으면 뺀다 (MAX_STD_RATIO).
6. 검수 결과(resources/dialect_lexicon_v1_review.json)를 적용한다.
   remove: 규칙을 통과했지만 사투리가 아닌 것(표준어 동형, 전국 구어, 타지역 방언, 전사 오류)
   add_count2: 사투리로 2번 표시된 단어 중 전라도 사투리로 판단한 것 (규칙 4, 5는 똑같이 통과해야 함)
   add_representative: 대표 전라도 사투리 (예: 거시기허다, 얼척없다). 표준어 문장에서 걸리지 않아야 한다.
7. 원천 모델의 표준어 답변(사투리 지시 없이 생성한 답변, --negative_glob)에서 한 번이라도 나오면 뺀다.
8. 수동 차단 단어(MANUAL_BLOCK_WORDS)를 뺀다.
단어마다 origin을 적는다: rule(규칙 3), count2(2번 검수), representative(대표 사투리).

사용 예: python preprocess/build_lexicon.py --negative_glob 'data/base_answers/answers_*.jsonl'
"""
import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402
from dialect.lexicon import _strip, tokens  # noqa: E402

INPUTS = ['v1_follow/v1_follow.jsonl', 'v1_qa/v1_qa_all.jsonl', 'v1_talk/v1_talk_all.jsonl']
MIN_LEN = 2
MIN_COUNT = 3
MIN_PRECISION = 0.5
MAX_STD_RATIO = 0.1
MANUAL_BLOCK_WORDS = {
    '한자': '표준어(漢字), 원본 표시 오류', '커리': '표준어', '주부를': '표준어, 원본 표시 오류',
    '억수로': '경상도 말', '먹구': '서울, 충청 구어체에도 흔함',
    '같은게': "표준어 '같은 게'를 붙여 쓴 것과 구별 불가",
}


def build(neg_files, out_json, out_report):
    marked = collections.Counter()
    std_of = collections.defaultdict(collections.Counter)
    src_of = collections.defaultdict(collections.Counter)
    total = collections.Counter()
    std_total = collections.Counter()
    n_rows = {}
    for rel in INPUTS:
        name = rel.split('/')[0]
        n = 0
        for line in open(os.path.join(paths.DATA_DIR, rel), encoding='utf-8'):
            r = json.loads(line)
            n += 1
            total.update(tokens(r['target']))
            std_total.update(tokens(r['standard']))
            for d, s in r['dialect_pairs']:
                if '#' in d or ' ' in d or d.replace(' ', '') == s.replace(' ', ''):
                    continue
                d = _strip.sub('', d)
                if d:
                    marked[d] += 1
                    std_of[d][s] += 1
                    src_of[d][name] += 1
        n_rows[name] = n

    review = json.load(open(paths.DIALECT_REVIEW, encoding='utf-8'))
    add_count2 = set(review['add_count2'])
    add_rep = review['add_representative']

    report = []
    words = {}
    dropped = collections.Counter()
    for w, n in marked.most_common():
        prec = n / max(n, total[w])
        if len(w) < MIN_LEN:
            dropped['1글자'] += 1
            continue
        origin = 'rule'
        if n < MIN_COUNT:
            if n == 2 and w in add_count2:
                origin = 'count2'
            else:
                dropped['3번 미만'] += 1
                continue
        if prec < MIN_PRECISION:
            dropped['표시 비율 50% 미만'] += 1
            report.append(f'DROP 표시비율 {prec:.2f}  {w} (사투리 {n} / 전체 {total[w]})')
            continue
        if std_total[w] > MAX_STD_RATIO * n:
            dropped['표준어 문장에도 나옴'] += 1
            report.append(f'DROP 표준어오탐 {w} (사투리 {n} / 표준어문장 {std_total[w]})')
            continue
        words[w] = dict(count=n, precision=round(prec, 3), standard=std_of[w].most_common(1)[0][0],
                        sources=dict(src_of[w]), origin=origin)

    for w, std in add_rep.items():
        if w in words:
            continue
        n = marked[w]
        if (n and n / max(n, total[w]) < MIN_PRECISION) or std_total[w] > MAX_STD_RATIO * max(n, 1):
            report.append(f'SKIP 대표사투리 규칙 위반 {w} (사투리 {n} / 전체 {total[w]} / 표준어문장 {std_total[w]})')
            continue
        words[w] = dict(count=n, precision=round(n / max(n, total[w]), 3) if n else None, standard=std,
                        sources=dict(src_of[w]), origin='representative')

    for w, why in review['remove'].items():
        if words.pop(w, None):
            report.append(f'DROP 검수 {w} ({why})')
            dropped['검수 제거'] += 1

    neg_hits = collections.Counter()
    for f in neg_files:
        for line in open(f, encoding='utf-8'):
            for w in tokens(json.loads(line)['answer']):
                if w in words:
                    neg_hits[w] += 1
    for w, k in neg_hits.most_common():
        words.pop(w)
        report.append(f'DROP 모델표준어오탐 {w} (답변 {k}번)')
    dropped['모델 표준어 답변에서 걸림'] = len(neg_hits)

    for w, why in MANUAL_BLOCK_WORDS.items():
        if words.pop(w, None):
            report.append(f'DROP 수동차단 {w} ({why})')
            dropped['수동 차단'] += 1

    lex = dict(
        rules=dict(INPUTS=INPUTS, MIN_LEN=MIN_LEN, MIN_COUNT=MIN_COUNT, MIN_PRECISION=MIN_PRECISION,
                   MAX_STD_RATIO=MAX_STD_RATIO, NEGATIVE_FILES=[os.path.basename(f) for f in neg_files],
                   MATCH='어절 완전 일치'),
        stats=dict(rows=n_rows, raw_forms=len(marked), kept_words=len(words), dropped=dict(dropped),
                   origin=dict(collections.Counter(v['origin'] for v in words.values()))),
        words=words,
    )
    json.dump(lex, open(out_json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(out_report, 'w', encoding='utf-8') as fo:
        fo.write('\n'.join(report))
    return lex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--negative_glob', default=os.path.join(paths.DATA_DIR, 'base_answers', 'answers_*.jsonl'),
                    help='원천 모델 표준어 답변 jsonl (answer 필드). 여기서 걸리는 단어는 오탐으로 보고 뺀다')
    ap.add_argument('--skip_negative', action='store_true', help='원천 모델 답변 검사를 건너뛴다')
    ap.add_argument('--out', default=paths.DIALECT_LEXICON)
    a = ap.parse_args()
    neg = [] if a.skip_negative else sorted(glob.glob(a.negative_glob))
    if not neg and not a.skip_negative:
        raise SystemExit(f'원천 모델 표준어 답변 파일이 없음: {a.negative_glob} (건너뛰려면 --skip_negative)')
    lex = build(neg, a.out, os.path.join(paths.DATA_DIR, 'dialect_lexicon_v1_report.txt'))
    print(json.dumps(lex['stats'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
