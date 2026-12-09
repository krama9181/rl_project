"""2단계 (따라말하기): 대본마다 녹음 하나만 남겨 v1_follow를 만든다.

따라말하기는 같은 대본을 여러 화자가 읽어서, 그대로 쓰면 같은 문장의 변형이 수십 개씩 들어간다.
그래서 대본(script.value)마다 녹음 파일 하나만 남긴다.

입력: make_follow.py가 만든 follow_train_all.jsonl, follow_validation_all.jsonl (합쳐서 처리, orig_split 필드로 구분)

1. script_full(공백과 문장부호 제외)이 같은 녹음 파일끼리 묶고, 묶음마다 파일 하나만 남긴다.
   남길 파일: 대본대로 읽은 파일(모든 문장의 script_dialect_sim >= 0.8)이 있으면 그중에서,
             없으면 전체에서 파일 안 모든 문장의 n_dialect 합이 가장 큰 것.
             같으면 script_dialect_sim 평균이 높은 것, 그것도 같으면 file_id 순서가 앞선 것.
2. 남은 파일을 문장 단위 행으로 쓰고, 사투리 어절이 없는 행(n_dialect == 0)은 뺀다.

출력: DATA_DIR/v1_follow/v1_follow.jsonl
  추가 필드: read_script(대본대로 읽은 파일인지), file_dialect(그 파일의 n_dialect 합), n_dup_file(같은 대본을 읽은 녹음 수)

사용 예: python preprocess/follow_by_script.py
"""
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402

SIM_MIN = 0.8


def norm(s):
    return re.sub(r'[^\w#]', '', s or '')


def stats(xs):
    return f'min {min(xs)}, max {max(xs)}, median {st.median(xs)}, avg {st.mean(xs):.2f}'


def main():
    rows = []
    for sp in ['train', 'validation']:
        path = os.path.join(paths.DATA_DIR, 'follow', f'follow_{sp}_all.jsonl')
        rows += [dict(json.loads(l), orig_split=sp) for l in open(path, encoding='utf-8')]
    files = {}
    for r in rows:
        files.setdefault(r['file_id'], []).append(r)
    by_script = {}
    for fid, rs in files.items():
        by_script.setdefault(norm(rs[0]['script_full']), []).append(fid)

    def read_script(fid):
        return all(r['script_dialect_sim'] >= SIM_MIN for r in files[fid])

    def rank(fid):
        rs = files[fid]
        return (not read_script(fid), -sum(r['n_dialect'] for r in rs), -st.mean(r['script_dialect_sim'] for r in rs), fid)

    out = []
    for fids in by_script.values():
        best = min(fids, key=rank)
        fd = sum(r['n_dialect'] for r in files[best])
        for r in sorted(files[best], key=lambda r: r['sentence_id']):
            if r['n_dialect'] > 0:
                out.append(dict(r, read_script=read_script(best), file_dialect=fd, n_dup_file=len(fids)))

    path = os.path.join(paths.DATA_DIR, 'v1_follow', 'v1_follow.jsonl')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')

    src = {}
    for r in out:
        src[r['target_source']] = src.get(r['target_source'], 0) + 1
    print(f'녹음 파일 {len(files)}, 문장 {len(rows)}, 대본 {len(by_script)}')
    print(f'사투리 1개 이상 {len(out)}행 -> {path}')
    print(f'  target 출처: {src}')
    print(f'  standard 글자 수: {stats([len(r["standard"]) for r in out])}')
    print(f'  사투리 어절 수  : {stats([r["n_dialect"] for r in out])}')


if __name__ == '__main__':
    main()
