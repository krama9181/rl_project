"""verl 학습용 parquet을 만든다.

train_<mix>.parquet
  train_<mix>.jsonl에서 train_mix1(SFT 시작 모델이 이미 학습한 행)을 빼고,
  정답(target)의 대응 사전 단어 수(gold_aligned)가 0인 행을 뺀다. 규칙 보상은 gold_aligned로 나누므로
  0인 행은 좋고 나쁨을 가릴 수 없다. mix4 기준 30,009행 -> 25,160행.
val.parquet
  평가셋 eval.jsonl 273행 전부 (학습 중 10 step마다 greedy 생성으로 사투리 F1을 본다).

프롬프트는 dialect/prompts.py의 U (SFT, 평가와 같음). 보상 계산에 필요한 standard, gold_aligned를 extra_info에 넣는다.

사용 예: python rl/prepare_data.py --mix mix4
"""
import argparse
import collections
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402
from dialect.lexicon import aligned  # noqa: E402
from dialect.prompts import build_chat  # noqa: E402


def load(name):
    return [json.loads(l) for l in open(os.path.join(paths.CONVERT_DIR, name), encoding='utf-8')]


def to_row(r, i, split):
    return dict(
        data_source='jeolla_convert',
        prompt=build_chat(r['standard'], 'U'),
        ability='convert',
        reward_model=dict(style='rule', ground_truth=r['target']),
        extra_info=dict(index=i, id=r['id'], dataset=r['dataset'], standard=r['standard'],
                        gold_aligned=aligned(r['target'], r['standard']), split=split),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mix', default='mix4', help='mix1 ~ mix4 (v1_convert/train_<mix>.jsonl)')
    a = ap.parse_args()
    os.makedirs(paths.PARQUET_DIR, exist_ok=True)
    mix1 = {r['id'] for r in load('train_mix1.jsonl')}
    rows = load(f'train_{a.mix}.jsonl')
    rest = [r for r in rows if r['id'] not in mix1]
    train = [to_row(r, i, 'train') for i, r in enumerate(rest)]
    kept = [t for t in train if t['extra_info']['gold_aligned'] > 0]
    val = [to_row(r, i, 'val') for i, r in enumerate(load('eval.jsonl'))]
    out = os.path.join(paths.PARQUET_DIR, f'train_{a.mix}.parquet')
    pd.DataFrame(kept).to_parquet(out)
    pd.DataFrame(val).to_parquet(os.path.join(paths.PARQUET_DIR, 'val.parquet'))
    by = collections.Counter(t['extra_info']['dataset'] for t in kept)
    print(f'{a.mix} {len(rows)} - mix1 {len(mix1)} = {len(rest)}, gold_aligned 0 제외 {len(rest) - len(kept)}'
          f' -> train {len(kept)} {dict(by)} -> {out}')
    print(f'val {len(val)}')


if __name__ == '__main__':
    main()
