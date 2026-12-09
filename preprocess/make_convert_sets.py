"""3단계: v1_follow, v1_qa, v1_talk로 변환 평가셋(273행)과 학습 혼합(mix1~mix4)을 만든다.

사용하는 행
  v1_follow : 모든 행 (사투리 어절 1개 이상, 396행)
  v1_qa     : 사투리 어절 3개 이상
  v1_talk   : 사투리 어절 3개 이상 (파일 전체)

평가 (eval.jsonl, 273행)
  평가 후보는 한 행씩 검토했고 결과는 resources/eval_review.jsonl에 있다(id, dataset, ok, reason).
  부적절 기준: A 표준어 쪽에 사투리나 오타가 남음, B 표준어와 사투리의 내용이 다름, C 뜻을 알기 어려운 조각 문장,
              D 차이가 받아 적기 잡음이거나 가림 표시(#이름#)가 있음.
  ok=false인 행은 평가에서도 학습 후보에서도 뺀다.
  v1_follow : 원래 validation 폴더에서 온 33행 중 통과한 행 + 모자란 만큼 나머지 follow 행(seed 7로 섞은 순서)에서
              통과한 행으로 채운다. 이미 뽑힌 평가 행의 대본 문장과 0.8 이상 비슷한 행은 건너뛴다.
  v1_qa, v1_talk : 각각 120행 = 사투리 3개 40 + 4개 40 + 5개 이상 40
    원래 validation 폴더에서 온 행을 seed 42로 섞은 순서대로 뽑는다. #(가림 표시)와 괄호 등 특수문자가 있는 행은
    빼고, 같은 녹음 파일과 같은 standard는 한 번만 뽑는다. 검토에서 떨어졌거나 검토하지 않은 행은 건너뛴다.

학습 후보 (pool_<name>.jsonl)
  평가에 쓰지 않았고 검토에서 떨어지지 않은 나머지 전부. standard나 target(공백, 문장부호 제외)이
  평가 행과 같은 행은 뺀다(누출 방지). v1_follow는 target이 평가 행의 대본 문장과 0.8 이상 비슷한 행도 뺀다
  (대본 연결 오류로 다른 대본에 붙어 있지만 실제로는 평가 대본을 읽은 녹음).

학습 혼합 (train_mix<k>.jsonl): v1_follow 학습 후보 수(N=304)를 기준으로 follow:qa:talk 비율
  mix1 = 1:1:1 (912행), mix2 = 1:2:2, mix3 = 1:5:5, mix4 = 학습 후보 전부 (30,009행)
  qa, talk는 학습 후보를 seed 42로 한 번 섞고 앞에서부터 가져온다. 그래서 mix1 ⊂ mix2 ⊂ mix3 ⊂ mix4.

출력 폴더: DATA_DIR/v1_convert/
사용 예: python preprocess/make_convert_sets.py
"""
import collections
import difflib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402

OUT = paths.CONVERT_DIR
SEED = 42
MIXES = {'mix1': (1, 1, 1), 'mix2': (1, 2, 2), 'mix3': (1, 5, 5), 'mix4': (1, None, None)}  # None: 학습 후보 전부
EVAL_BINS = [(3, 3), (4, 4), (5, 99)]
EVAL_PER_BIN = 40
N_FOLLOW_EVAL = 33
SPECIAL = re.compile(r'[#()\[\]{}/*&+@<>~=_|\\`]')


def norm(s):
    return re.sub(r'[^\w#]', '', s)


def load(name, dmin):
    rows = [json.loads(l) for l in open(os.path.join(paths.DATA_DIR, name, f'{name}.jsonl'), encoding='utf-8')]
    return [dict(r, dataset=name) for r in rows if r['n_dialect'] >= dmin]


def load_review():
    rv = {}
    for l in open(paths.EVAL_REVIEW, encoding='utf-8'):
        x = json.loads(l)
        rv[x['id']] = x
    return rv


def pick_eval(rows, rng, review):
    cand = [r for r in rows if r['orig_split'] == 'validation' and not SPECIAL.search(r['standard'] + r['target'])]
    rng.shuffle(cand)
    used_files, used_std, out = set(), set(), []
    for lo, hi in EVAL_BINS:
        k = 0
        for r in cand:
            if k == EVAL_PER_BIN:
                break
            if lo <= r['n_dialect'] <= hi and r['file_id'] not in used_files and norm(r['standard']) not in used_std:
                if r['id'] not in review or not review[r['id']]['ok']:
                    continue
                out.append(r)
                used_files.add(r['file_id'])
                used_std.add(norm(r['standard']))
                k += 1
        assert k == EVAL_PER_BIN, (lo, hi, k)
    return out


def near_eval_script(target, eval_rows, th=0.8):
    t = norm(target)
    for e in eval_rows:
        full = e['script_full'] or ''
        for p in [full] + re.split(r'(?<=[.?!])\s+', full):
            p = norm(p)
            if p and difflib.SequenceMatcher(None, t, p, autojunk=False).ratio() >= th:
                return True
    return False


def pick_follow_eval(rows, review):
    out = [r for r in rows if r['orig_split'] == 'validation']
    for r in out:
        assert r['id'] in review, f'검토 안 된 평가 후보: {r["id"]}'
    out = [r for r in out if review[r['id']]['ok']]
    spare = [r for r in rows if r['orig_split'] != 'validation']
    random.Random(7).shuffle(spare)
    for r in spare:
        if len(out) == N_FOLLOW_EVAL:
            break
        if r['id'] in review and not review[r['id']]['ok']:
            continue
        if near_eval_script(r['target'], out):
            continue
        assert r['id'] in review, f'검토 안 된 평가 후보: {r["id"]}'
        out.append(r)
    assert len(out) == N_FOLLOW_EVAL
    return out


def write(path, rows):
    with open(path, 'w', encoding='utf-8') as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    data = {'v1_follow': load('v1_follow', 1), 'v1_qa': load('v1_qa', 3), 'v1_talk': load('v1_talk', 3)}
    review = load_review()
    rejected = {i for i, x in review.items() if not x['ok']}
    rng = random.Random(SEED)
    ev = {'v1_follow': pick_follow_eval(data['v1_follow'], review)}
    for n in ['v1_qa', 'v1_talk']:
        ev[n] = pick_eval(data[n], rng, review)
    eval_rows = [r for n in data for r in ev[n]]
    eval_ids = {r['id'] for r in eval_rows}
    eval_std = {norm(r['standard']) for r in eval_rows}
    eval_tgt = {norm(r['target']) for r in eval_rows}

    os.makedirs(OUT, exist_ok=True)
    write(os.path.join(OUT, 'eval.jsonl'), eval_rows)
    pools = {}
    for n, rows in data.items():
        rest = [r for r in rows if r['id'] not in eval_ids]
        n_rej = sum(r['id'] in rejected for r in rest)
        rest = [r for r in rest if r['id'] not in rejected]
        pools[n] = [r for r in rest if norm(r['standard']) not in eval_std and norm(r['target']) not in eval_tgt]
        if n == 'v1_follow':
            pools[n] = [r for r in pools[n] if not near_eval_script(r['target'], ev[n])]
        write(os.path.join(OUT, f'pool_{n}.jsonl'), pools[n])
        print(f'{n}: 전체 {len(rows)}, 평가 {len(ev[n])}, 검토 탈락 {n_rej}, 평가와 겹쳐 뺀 행 {len(rest) - len(pools[n])}, '
              f'학습 후보 {len(pools[n])}')

    order = {}
    for n in ['v1_qa', 'v1_talk']:
        order[n] = pools[n][:]
        random.Random(SEED).shuffle(order[n])
    N = len(pools['v1_follow'])
    for mix, (a, b, c) in MIXES.items():
        rows = (pools['v1_follow'][:] * a + order['v1_qa'][:None if b is None else N * b]
                + order['v1_talk'][:None if c is None else N * c])
        random.Random(SEED).shuffle(rows)
        write(os.path.join(OUT, f'train_{mix}.jsonl'), rows)
        cnt = collections.Counter(r['dataset'] for r in rows)
        print(f'train_{mix}: {len(rows)}행 {dict(cnt)}')


if __name__ == '__main__':
    main()
