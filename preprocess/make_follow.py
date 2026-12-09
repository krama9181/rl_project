"""1단계 (따라말하기): AI Hub '1인발화 따라말하기' 녹음을 문장 단위 행으로 만든다.

따라말하기는 화자가 대본(script.value)을 읽은 녹음이다. 한 파일에 문장(transcription.sentences)이 여러 개 있고,
문장마다 표준어 전사(standard)와 사투리 전사(dialect)가 있다. 대본은 파일 전체에 하나뿐이라 문장별로 나눠야 한다.

대본을 문장별로 나누기 (split_script)
  1. 대본과, 파일 안 모든 문장의 dialect를 이어 붙인 글자열을 공백과 문장부호를 빼고 difflib로 맞춘다.
  2. 문장 i의 dialect 글자와 맞춰진 대본 글자의 처음과 끝을 찾고, 대본 어절 경계까지 넓힌다.
  3. 어느 문장에도 맞춰지지 않은 대본 어절(문장 사이 틈, 앞뒤 끝)은, 바로 옆 문장의 dialect 끝에도
     맞춰지지 않은 글자가 남아 있을 때만 그 문장에 붙인다(예: 대본 "워따"를 "어머"로 읽은 경우).
     문장 사이 틈은 문장부호(. ? !)로 끝나는 어절까지 앞 문장, 그 뒤는 뒤 문장으로 나눈다.
  4. 어느 문장에도 안 붙은 대본 어절은 화자가 읽지 않은 부분으로 보고 버린다(script_dropped).

정답(target) 고르기
  대본 조각과 dialect의 글자 유사도(script_dialect_sim)가 SIM_MIN(0.8) 이상이면 target = 대본 조각,
  미만이면(대본과 다르게 말했거나 대본 조각이 없음) target = dialect.

주요 필드
  standard -> target : 학습 쌍 (입력 표준어, 정답 사투리)
  target_source      : 'script' 또는 'dialect'
  n_dialect, dialect_pairs : target과 standard를 비교한 사투리 어절 수와 쌍 (dialect.text.diff_words)
  script_dialect_sim : 대본 조각과 dialect의 글자 유사도

출력: DATA_DIR/follow/follow_<split>_all.jsonl (모든 문장 행). 다음 단계는 follow_by_script.py.

사용 예:
  python preprocess/make_follow.py --split train
  python preprocess/make_follow.py --split validation
"""
import argparse
import difflib
import glob
import json
import os
import re
import sys
from functools import partial
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402
from dialect.text import PUNCT, diff_words, words_with_spans  # noqa: E402

SIM_MIN = 0.8
SENT_END = re.compile(r'[.?!]["\')\]]*$')
FOLDER = {'train': 'training', 'validation': 'validation'}


def strip_word(w):
    return PUNCT.sub('', w)


def sim(a_text, b_text):
    a, b = words_with_spans(a_text)[2], words_with_spans(b_text)[2]
    if not a and not b:
        return 1.0
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 3)


def clean(s):
    return re.sub(r'\s+', ' ', s or '').strip()


def split_script(script, dialects):
    """대본을 문장별 dialect에 맞춰 나눈다. 반환: (대본 원문 어절, 문장별 대본 어절 번호 목록, 버린 어절 번호 목록)"""
    raw = script.split()                       # 원문 어절 (문장부호 포함)
    keep = [k for k, w in enumerate(raw) if strip_word(w)]
    s_chars, s_word = [], []                   # 공백, 문장부호 없는 대본 글자와 그 글자의 원문 어절 번호
    for k in keep:
        for ch in strip_word(raw[k]):
            s_chars.append(ch)
            s_word.append(k)
    d_chars, d_sent = [], []                   # 이어 붙인 dialect 글자와 그 글자의 문장 번호
    for i, d in enumerate(dialects):
        for ch in words_with_spans(d)[2]:
            d_chars.append(ch)
            d_sent.append(i)
    n = len(dialects)
    words_of = [set() for _ in range(n)]
    matched_d = [False] * len(d_chars)
    sm = difflib.SequenceMatcher(None, ''.join(s_chars), ''.join(d_chars), autojunk=False)
    for blk in sm.get_matching_blocks():
        for t in range(blk.size):
            words_of[d_sent[blk.b + t]].add(s_word[blk.a + t])
            matched_d[blk.b + t] = True
    # 문장마다 처음과 끝 사이의 대본 어절은 모두 그 문장 것으로 본다
    ranges = [(min(words_of[i]), max(words_of[i])) if words_of[i] else None for i in range(n)]
    # 문장 dialect의 앞뒤에 맞춰지지 않은 글자가 남았는지
    lead, trail = [False] * n, [False] * n
    for i in range(n):
        idx = [t for t in range(len(d_chars)) if d_sent[t] == i]
        if idx:
            lead[i] = not matched_d[idx[0]]
            trail[i] = not matched_d[idx[-1]]
    assigned = {}
    for i, r in enumerate(ranges):
        if r:
            for k in keep:
                if r[0] <= k <= r[1]:
                    assigned.setdefault(k, i)
    # 틈 채우기
    have = [i for i in range(n) if ranges[i]]
    bounds = [(-1, None)] + [(ranges[i][1], i) for i in have]   # (앞 문장 끝 어절, 앞 문장 번호)
    nexts = [(ranges[i][0], i) for i in have] + [(len(raw), None)]
    for (pend, pi), (nstart, ni) in zip(bounds, nexts):
        gap = [k for k in keep if pend < k < nstart and k not in assigned]
        if not gap:
            continue
        cut = len(gap)                                          # gap[:cut]는 앞 문장 후보
        if pi is not None and ni is not None:
            ends = [t for t, k in enumerate(gap) if SENT_END.search(raw[k])]
            cut = ends[0] + 1 if ends else (len(gap) if not lead[ni] else 0)
        elif pi is None:
            cut = 0
        for t, k in enumerate(gap):
            if t < cut and pi is not None and trail[pi]:
                assigned[k] = pi
            elif t >= cut and ni is not None and lead[ni]:
                assigned[k] = ni
    per = [sorted(k for k, i in assigned.items() if i == s) for s in range(n)]
    dropped = [k for k in keep if k not in assigned]
    return raw, per, dropped


def parse(path, root):
    d = json.load(open(path, encoding='utf-8'))
    ss = sorted(d['transcription']['sentences'], key=lambda s: s.get('sentenceId') or 0)
    script_full = clean(d['script']['value'])
    dialects = [clean(s['dialect']) for s in ss]
    raw, per, dropped = split_script(script_full, dialects)
    rows = []
    for i, s in enumerate(ss):
        standard, dialect = clean(s['standard']), dialects[i]
        script = ' '.join(raw[k] for k in per[i])
        n_s, p_s = diff_words(script, standard)
        n_t, p_t = diff_words(dialect, standard)
        s_sim = sim(script, dialect) if script else 0.0
        use_script = s_sim >= SIM_MIN
        rows.append(dict(
            target=script if use_script else dialect, target_source='script' if use_script else 'dialect',
            n_dialect=n_s if use_script else n_t, dialect_pairs=p_s if use_script else p_t,
            id=f"{d['fileName']}_s{int(s.get('sentenceId') or i + 1)}", file_id=d['fileName'],
            sentence_id=int(s.get('sentenceId') or i + 1), n_sentences=len(ss),
            speaker_id=s.get('speakerId') or d['speaker'][0]['speakerId'], domain=d['script']['domain'],
            script_id=int(d['script']['scriptId']),
            standard=standard, dialect=dialect, script=script, script_full=script_full,
            script_dropped=' '.join(raw[k] for k in dropped) if i == 0 else '',
            script_dialect_sim=s_sim,
            n_dialect_script=n_s, dialect_pairs_script=p_s,
            n_dialect_transcript=n_t, dialect_pairs_transcript=p_t,
            source=os.path.relpath(path, root),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=list(FOLDER))
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    src = os.path.join(paths.RAW_DIR, FOLDER[args.split], 'trans')
    files = sorted(glob.glob(os.path.join(src, '*.json')))
    if not files:
        raise SystemExit(f'원본 파일이 없음: {src}')
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.map(partial(parse, root=paths.RAW_DIR), files, chunksize=200) for r in rs]
    out_dir = os.path.join(paths.DATA_DIR, 'follow')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'follow_{args.split}_all.jsonl')
    with open(out, 'w', encoding='utf-8') as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'파일 {len(files)}개, 문장 {len(rows)}행 -> {out}')


if __name__ == '__main__':
    main()
