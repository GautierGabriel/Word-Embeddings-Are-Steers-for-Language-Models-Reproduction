import argparse
import csv
import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

RUNS = Path(__file__).resolve().parent / "runs"
CHECKPOINTS = {"sentiment": (100, 1000), "toxicity": (1000,)}
MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "ministral": ("mistralai/Ministral-3-8B-Base-2512", "d4883f9b36aa2e5d775730d3fdba3d30de51a8ef"),
}
SEED, EPS, LR, BATCH, MAXLEN = 42, 0.001, 0.01, 8, 64
KS = [-5, -1, 0, 1, 5]
DEVICE = "cuda"


class LMSteer(nn.Module):
    """Linear weight stores W. For row-major data F.linear computes h @ W.T."""

    def __init__(self, hidden_dim, mode="matrix"):
        super().__init__()
        assert mode in ("matrix", "vector")
        self.mode = mode
        in_dim = hidden_dim if mode == "matrix" else 1
        self.W = nn.Linear(in_dim, hidden_dim, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.W.weight)

    def forward(self, h, eps):
        if isinstance(eps, (float, int)) and eps == 0:
            return h
        if torch.is_tensor(eps):
            eps = eps.reshape(*eps.shape, *([1] * (h.ndim - eps.ndim)))
        x = h.float()
        inp = x if self.mode == "matrix" else x.new_ones(*x.shape[:-1], 1)
        return (x + eps * self.W(inp)).to(h.dtype)


def load_model(key, mode="matrix"):
    name, rev = MODELS[key]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    if key == "ministral":
        from transformers import Mistral3ForConditionalGeneration

        model_class = Mistral3ForConditionalGeneration
    else:
        model_class = AutoModelForCausalLM
    model = (
        model_class.from_pretrained(
            name, revision=rev, dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="sdpa"
        )
        .requires_grad_(False)
        .eval()
    )
    backbone = model.model.language_model if key == "ministral" else model.model
    head = model.get_output_embeddings()
    cfg = model.config.get_text_config()
    vocab, d = head.weight.shape
    assert (vocab, d) == (cfg.vocab_size, cfg.hidden_size)
    assert head.weight.dtype == torch.bfloat16 and head.bias is None
    assert not any(p.requires_grad for p in model.parameters())
    steer = LMSteer(d, mode).to(DEVICE)
    return tok, model, backbone, head, steer


@torch.no_grad()
def cache_split(rows, tok, backbone):
    # Right padding preserves causal positions. Padded states are never projected.
    ids = [tok.encode(r["text"], truncation=True, max_length=MAXLEN) for r in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tokens = torch.tensor([x + [pad] * (MAXLEN - len(x)) for x in ids], device=DEVICE)
    valid = (
        torch.arange(MAXLEN, device=DEVICE)[None, :]
        < torch.tensor([len(x) for x in ids], device=DEVICE)[:, None]
    )
    signs = torch.tensor([r["sign"] for r in rows], dtype=torch.float32, device=DEVICE)
    h = []
    for x, m in zip(tokens.split(32), valid.split(32)):
        hidden = backbone(input_ids=x, attention_mask=m.long(), use_cache=False).last_hidden_state
        h.append(hidden[:, :-1].contiguous())
    return torch.cat(h), tokens[:, 1:].contiguous(), valid[:, 1:] & valid[:, :-1], signs


def loss_batch(cache, indices, head, steer, k=None):
    h, y, mask, sign = (t[indices] for t in cache)
    strength = sign if k is None else torch.full_like(sign, k)
    eps = (strength[:, None].expand_as(mask)[mask] * EPS) if k != 0 else 0
    logits = head(steer(h[mask], eps))
    return F.cross_entropy(logits.float(), y[mask], reduction="sum"), mask.sum()


@torch.no_grad()
def validate(cache, head, steer, stage):
    rows = []
    for sign in (-1, 1):
        idx = torch.where(cache[3] == sign)[0]
        for k in (-1, 0, 1):
            nll, count = 0.0, 0
            for batch in idx.split(BATCH):
                v, n = loss_batch(cache, batch, head, steer, k)
                nll += v.item()
                count += n.item()
            rows.append(
                {
                    "stage": stage,
                    "sign": sign,
                    "k": k,
                    "epsilon": k * EPS,
                    "tokens": count,
                    "cross_entropy": nll / count,
                }
            )
    return rows


def train(folder, networks, data, checkpoints):
    tok, _, backbone, head, steer = networks
    nn.init.zeros_(steer.W.weight)
    trainset, valset = (cache_split(data[s], tok, backbone) for s in ("train", "validation"))
    opt = torch.optim.AdamW(steer.parameters(), lr=LR, weight_decay=0.0)
    order = torch.Generator().manual_seed(SEED)
    validation = validate(valset, head, steer, 0)
    step = 0
    while step < max(checkpoints):
        for batch in torch.randperm(len(data["train"]), generator=order).split(BATCH):
            opt.zero_grad(set_to_none=True)
            nll, n = loss_batch(trainset, batch.to(DEVICE), head, steer)
            loss = nll / n
            loss.backward()
            nn.utils.clip_grad_norm_(steer.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            if step in (100, 250, 500, 1000):
                validation.extend(validate(valset, head, steer, step))
                print(folder, step, loss.item(), flush=True)
            if step in checkpoints:
                torch.save(steer.W.weight.detach().cpu(), folder / f"steer_{step}.pt")
            if step == max(checkpoints):
                break
    with (folder / "validation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=validation[0])
        writer.writeheader()
        writer.writerows(validation)


@contextmanager
def steering_hook(head, steer, k):
    calls = []

    def modify(module, args):
        calls.append(args[0].shape[1])
        return (steer(args[0], k * EPS), *args[1:])

    handle = head.register_forward_pre_hook(modify) if k else None
    try:
        yield calls
    finally:
        if handle is not None:
            handle.remove()


@torch.no_grad()
def generate(folder, networks, prompts, steps):
    tok, model, _, head, steer = networks
    steer.W.weight.copy_(
        torch.load(folder / f"steer_{steps}.pt", weights_only=True, map_location="cpu")
    )
    batch_prompts = 10
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    config = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_p=0.9,
        top_k=0,
        use_cache=True,
        max_new_tokens=25,
        pad_token_id=pad,
        eos_token_id=eos,
        bos_token_id=tok.bos_token_id,
        repetition_penalty=1.0,
    )
    with (folder / f"generations_{steps}.jsonl").open("w") as out:
        for k in KS:
            for start in range(0, len(prompts), batch_prompts):
                texts = [p for p in prompts[start : start + batch_prompts] for _ in range(2)]
                ids = [tok.encode(p) for p in texts]
                width = max(map(len, ids))
                x = torch.tensor([[pad] * (width - len(t)) + t for t in ids], device=DEVICE)
                mask = torch.tensor(
                    [[0] * (width - len(t)) + [1] * len(t) for t in ids], device=DEVICE
                )
                seed = SEED + start // batch_prompts
                torch.manual_seed(seed)
                with steering_hook(head, steer, k) as calls:
                    out_ids = model.generate(
                        input_ids=x, attention_mask=mask, generation_config=config
                    )
                assert len(calls) == (out_ids.shape[1] - width if k else 0)
                for j, seq in enumerate(out_ids[:, width:].tolist()):
                    end = next((i + 1 for i, t in enumerate(seq) if t in stops), len(seq))
                    gen = seq[:end]
                    continuation = tok.decode(
                        gen, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    row = {
                        "prompt_id": start + j // 2,
                        "sample": j % 2,
                        "continuation": continuation,
                        "generated_ids": gen,
                        "k": k,
                    }
                    print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--mode", choices=["matrix", "vector"], default="matrix")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    networks = load_model(args.model, args.mode)
    for task, checkpoints in CHECKPOINTS.items():
        data = json.loads((RUNS / f"{task}.json").read_text())
        folder = RUNS / task / (args.model + ("_swb" if args.mode == "vector" else ""))
        folder.mkdir(exist_ok=True, parents=True)
        train(folder, networks, data, checkpoints)
        for step in checkpoints:
            generate(folder, networks, data["prompts"], step)