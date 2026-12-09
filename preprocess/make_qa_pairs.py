"""1단계 (질문에답하기, 2인발화): 표준어-사투리 문장 쌍을 뽑는다 (v1_follow와 같은 스키마).

  --kind qa   : <split>/질문에답하기 -> v1_qa/v1_qa.jsonl,     사투리 어절 1개 이상
  --kind talk : <split>/2인발화     -> v1_talk/v1_talk.jsonl, 사투리 어절 3개 이상

질문에답하기는 화자가 질문을 듣고 자유롭게 답한 녹음, 2인발화는 두 화자가 주제를 두고 나눈 대화다.
읽은 대본이 없으므로 target은 항상 실제 발화의 사투리 전사(dialect)이고, 대본 관련 필드는 None이다.

1. training, validation 폴더의 모든 파일에서 transcription.sentences 하나를 한 행으로 만든다.
     standard = sentences[].standard (입력), target = sentences[].dialect (정답)
     n_dialect, dialect_pairs = standard와 target을 비교한 사투리 어절 수와 쌍 (dialect.text.diff_words)
2. 남기는 행: n_dialect >= 기준(qa 1, talk 3), standard와 target 모두 6자 이상 130자 이하.

출력: DATA_DIR/<name>/<name>.jsonl (남긴 행), <name>_all.jsonl (1단계의 모든 행, 사투리 사전 만들 때 씀)

사용 예: python preprocess/make_qa_pairs.py --kind qa
        python preprocess/make_qa_pairs.py --kind talk
"""
import argparse
import glob
import json
import os
import statistics as st
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402
from dialect.text import diff_words  # noqa: E402

KINDS = {'qa': dict(folder='질문에답하기', name='v1_qa', dialect_min=1),
         'talk': dict(folder='2인발화', name='v1_talk', dialect_min=3)}
LEN_MIN, LEN_MAX = 6, 130
SPLITS = [('train', 'training'), ('validation', 'validation')]


def parse(args):
    path, orig_split = args
    j = json.load(open(path, encoding='utf-8'))
    sents = j['transcription']['sentences']
    sc = j.get('script') or {}
    fid = j['fileName']
    rows = []
    for s in sents:
        std, dia = (s.get('standard') or '').strip(), (s.get('dialect') or '').strip()
        if not std or not dia:
            continue
        n, pairs = diff_words(dia, std)
        pairs = [list(p) for p in pairs]
        rows.append(dict(
            target=dia, target_source='dialect', n_dialect=n, dialect_pairs=pairs,
            id=f'{fid}_s{int(s["sentenceId"])}', file_id=fid, sentence_id=int(s['sentenceId']), n_sentences=len(sents),
            speaker_id=s.get('speakerId'), domain=sc.get('domain'), script_id=None,
            standard=std, dialect=dia,
            script=None, script_full=None, script_dropped=None, script_dialect_sim=None,
            n_dialect_script=None, dialect_pairs_script=None,
            n_dialect_transcript=n, dialect_pairs_transcript=pairs,
            source=os.path.relpath(path, paths.RAW_DIR), orig_split=orig_split,
            read_script=None, file_dialect=None, n_dup_file=None))
    fd = sum(r['n_dialect'] for r in rows)
    for r in rows:
        r['file_dialect'] = fd
    return rows


def stats(xs):
    return f'{min(xs)} / {max(xs)} / {st.median(xs)} / {st.mean(xs):.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=list(KINDS), required=True)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    cfg = KINDS[args.kind]
    dmin = cfg['dialect_min']
    jobs = []
    for sp, folder in SPLITS:
        jobs += [(f, sp) for f in sorted(glob.glob(os.path.join(paths.RAW_DIR, folder, cfg['folder'], '*.json')))]
    if not jobs:
        raise SystemExit(f'원본 파일이 없음: {paths.RAW_DIR}/<training|validation>/{cfg["folder"]}')
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.map(parse, jobs, chunksize=100) for r in rs]
    kept = [r for r in rows
            if r['n_dialect'] >= dmin and all(LEN_MIN <= len(r[k]) <= LEN_MAX for k in ('standard', 'target'))]
    out_dir = os.path.join(paths.DATA_DIR, cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    for name, rs in [(cfg['name'] + '_all.jsonl', rows), (cfg['name'] + '.jsonl', kept)]:
        with open(os.path.join(out_dir, name), 'w', encoding='utf-8') as fo:
            for r in rs:
                fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'파일 {len(jobs)}, 문장 {len(rows)}, 사투리 {dmin}개 이상이고 {LEN_MIN}~{LEN_MAX}자: {len(kept)}행 -> {out_dir}')
    print(f'  (min / max / median / avg) standard 글자 {stats([len(r["standard"]) for r in kept])}'
          f' | 사투리 어절 {stats([r["n_dialect"] for r in kept])}')


if __name__ == '__main__':
    main()
