"""변환 SFT: 전체 미세조정 (HF + torch, GPU 1장 또는 torchrun DDP).

입력 standard를 U 프롬프트(dialect/prompts.py)로 넣고 target(사투리)을 정답으로 학습한다.
손실은 답변 토큰(<|im_end|> 포함)에만 건다.

설정: AdamW(β 0.9 / 0.95) lr 1e-5, warmup 3% 후 cosine, bf16, 최대 768토큰, gradient clip 1.0.
  --save_parts k 이면 전체 step의 1/k, 2/k, ..., k/k 지점에 <out>/ckpt_<i>of<k> 저장.
  RL 시작 모델로 쓴 설정:
    mix1: train_mix1 912행, 3 epoch, 실효 배치 16 (GPU 1장)
    mix4: train_mix4 30,009행, 3 epoch, 실효 배치 64 (GPU 2장, micro 32)

GPU 여러 장: torchrun으로 실행하면 한 step의 배치를 GPU마다 나눠 계산한다.
  실효 배치 = micro x accum x GPU 수. 손실은 모든 GPU의 답변 토큰 수로 나눠서 GPU 1장일 때와 같은 값이다.

사용 예:
  CUDA_VISIBLE_DEVICES=0 python sft/sft.py --data data/processed/v1_convert/train_mix1.jsonl \
      --out runs/sft/mix1 --epochs 3 --save_parts 3
  CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 sft/sft.py \
      --data data/processed/v1_convert/train_mix4.jsonl --out runs/sft/mix4 --epochs 3 --save_parts 3 --micro 32 --accum 1
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
import time

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dialect import paths  # noqa: E402
from dialect.prompts import PROMPTS, build_chat  # noqa: E402


def encode(tok, chat, answer, max_len):
    prompt = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)['input_ids']
    a_ids = tok(answer + '<|im_end|>', add_special_tokens=False)['input_ids']
    ids = (p_ids + a_ids)[:max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]
    return ids, labels


def save(model, tok, path):
    model.config.use_cache = True
    model.save_pretrained(path)
    tok.save_pretrained(path)
    # 답 끝을 <|im_end|>로 학습했으므로 생성 설정의 종료 토큰에 <|im_end|>를 넣는다.
    # 원천 모델은 generation_config가 없어 vLLM이 <|endofturn|>에서만 멈추고, 빠지면 "\nassistant\n"을 붙여
    # 최대 길이까지 이어 쓴다.
    gp = os.path.join(path, 'generation_config.json')
    g = json.load(open(gp)) if os.path.exists(gp) else {}
    g['eos_token_id'] = [tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endofturn|>'), 100257]
    g.pop('use_cache', None)
    json.dump(g, open(gp, 'w'), indent=1)
    print('saved', path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='jsonl (standard, target)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=paths.BASE_MODEL)
    ap.add_argument('--prompt', choices=list(PROMPTS), default='U')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--micro', type=int, default=8)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--max_len', type=int, default=768)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--save_parts', type=int, default=0, help='k이면 전체 step의 1/k, ..., k/k 지점에 저장. 0이면 끝에 <out>/model')
    a = ap.parse_args()
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    if world > 1:
        os.environ.setdefault('NCCL_P2P_DISABLE', '1')
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group('nccl')
    main0 = rank == 0
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    if main0:
        os.makedirs(a.out, exist_ok=True)
        json.dump(dict(vars(a), world_size=world, effective_batch=a.micro * a.accum * world),
                  open(os.path.join(a.out, 'args.json'), 'w'), indent=1)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[torch.cuda.current_device()]) if world > 1 else model
    rows = [json.loads(l) for l in open(a.data, encoding='utf-8')]
    data = [encode(tok, build_chat(r['standard'], a.prompt), r['target'], a.max_len) for r in rows]
    n_trunc = sum(len(l) == a.max_len for _, l in data)
    G = a.micro * a.accum * world  # 한 step의 전체 예제 수
    total = math.ceil(len(data) / G) * a.epochs
    save_at = {round(total * k / a.save_parts): k for k in range(1, a.save_parts + 1)} if a.save_parts else {}
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * total)), total)
    pad = tok.pad_token_id
    log = open(os.path.join(a.out, 'train_log.jsonl'), 'w') if main0 else None
    if main0:
        print(f'examples {len(data)} truncated {n_trunc} steps {total} gpus {world} effective batch {G}', flush=True)
    t0, step = time.time(), 0
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(data)))
        random.shuffle(order)  # 모든 GPU가 같은 seed라 같은 순서
        for gi in range(0, len(order), G):
            mine = order[gi:gi + G][rank::world]
            group = [mine[i:i + a.micro] for i in range(0, len(mine), a.micro)]
            n_tok = torch.tensor(float(sum(sum(x != -100 for x in data[j][1]) for b in group for j in b)), device='cuda')
            if world > 1:
                dist.all_reduce(n_tok)
            loss_sum = torch.zeros((), device='cuda')
            for bk, b in enumerate(group):
                L = max(len(data[j][0]) for j in b)
                ids = torch.tensor([data[j][0] + [pad] * (L - len(data[j][0])) for j in b]).cuda()
                lab = torch.tensor([data[j][1] + [-100] * (L - len(data[j][1])) for j in b]).cuda()
                att = torch.tensor([[1] * len(data[j][0]) + [0] * (L - len(data[j][0])) for j in b]).cuda()
                ctx = net.no_sync() if world > 1 and bk < len(group) - 1 else contextlib.nullcontext()
                with ctx:
                    logits = net(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                                                             ignore_index=-100, reduction='sum') / n_tok
                    (loss * world).backward()  # DDP가 GPU 사이 기울기를 평균 내므로 world를 곱해 합으로 맞춤
                loss_sum += loss.detach()
            if world > 1:
                dist.all_reduce(loss_sum)
            loss_sum = loss_sum.item()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            rec = dict(step=step, epoch=ep, loss=round(loss_sum, 4), grad_norm=round(gn, 3), lr=sched.get_last_lr()[0],
                       sec=round(time.time() - t0, 1))
            if main0:
                log.write(json.dumps(rec) + '\n'); log.flush()
                if step % 10 == 0 or step == total:
                    print(rec, flush=True)
            if step in save_at:
                if main0:
                    save(model, tok, os.path.join(a.out, f'ckpt_{save_at[step]}of{a.save_parts}'))
                model.config.use_cache = False
                if world > 1:
                    dist.barrier()
    if not save_at and main0:
        save(model, tok, os.path.join(a.out, 'model'))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
