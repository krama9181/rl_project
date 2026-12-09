"""평가셋(v1_convert/eval.jsonl, 273행)에 대해 변환 결과를 생성한다.

greedy, repetition_penalty 1.0(기본), 최대 384토큰. 프롬프트는 dialect/prompts.py (기본 U).
repetition_penalty 1.2(모델 권장값)는 입력 문장의 토큰에도 벌점을 줘서 원문을 버리고 다른 말을 하게 만든다.
그래서 변환 평가는 1.0으로 한다.

--shard k/n 으로 나눠서 GPU마다 하나씩 돌리고 합친다 (eval/run_infer.sh).

사용 예:
  CUDA_VISIBLE_DEVICES=0 python eval/infer.py --model runs/sft/mix4/ckpt_3of3 --out runs/eval/sft_mix4/gen.jsonl
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402
from dialect.prompts import PROMPTS, build_chat  # noqa: E402


def load_eval():
    """입력 source = standard, 정답 gold = target."""
    pairs = []
    for r in (json.loads(l) for l in open(paths.EVAL_FILE, encoding='utf-8')):
        pairs.append(dict(pid=r['id'], dataset=r['dataset'], n_dialect=r['n_dialect'], source=r['standard'],
                          gold=r['target'], dialect_pairs=r['dialect_pairs']))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prompt', choices=list(PROMPTS), default='U')
    ap.add_argument('--rep', type=float, default=1.0, help='repetition_penalty')
    ap.add_argument('--batch', type=int, default=50)
    ap.add_argument('--max_new_tokens', type=int, default=384)
    ap.add_argument('--shard', default='0/1', help='k/n: n개로 나눈 것 중 k번째만')
    args = ap.parse_args()

    pairs = load_eval()
    k, n = map(int, args.shard.split('/'))
    pairs = pairs[k::n]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to('cuda').eval()
    stops = [t for t in ['<|endofturn|>', '<|stop|>', '<|im_end|>'] if t in tok.get_vocab()]
    stop_ids = [tok.convert_tokens_to_ids(t) for t in stops] + [tok.eos_token_id]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    with open(args.out, 'w', encoding='utf-8') as fo:
        for i in range(0, len(pairs), args.batch):
            chunk = pairs[i:i + args.batch]
            texts = [tok.apply_chat_template(build_chat(p['source'], args.prompt), add_generation_prompt=True,
                                             tokenize=False) for p in chunk]
            enc = tok(texts, return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False, repetition_penalty=args.rep,
                                     max_new_tokens=args.max_new_tokens, eos_token_id=stop_ids,
                                     pad_token_id=tok.pad_token_id)
            for p, seq in zip(chunk, out):
                gen = seq[enc['input_ids'].shape[1]:]
                n_tok = int((gen != tok.pad_token_id).sum())
                ans = tok.decode(gen, skip_special_tokens=True).strip()
                fo.write(json.dumps(dict(p, prompt=args.prompt, rep=args.rep, output=ans, n_tokens=n_tok,
                                         truncated=n_tok >= args.max_new_tokens, model=args.model),
                                    ensure_ascii=False) + '\n')
            print(f'{i + len(chunk)}/{len(pairs)}  {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
