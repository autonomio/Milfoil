"""Reproduce the paired CPU/Metal observations on Apple silicon.

Pass the Tiny Shakespeare input file. Outputs fresh JSON measurements only.
See the ML training section of the README for dependencies and measurement scope.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from zeus_apple_silicon import AppleEnergyMonitor


LENGTH, BLOCK, HEADS, STEPS = 2048, 128, 4, 192
HOLDOUT = 110592
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def attention(q, k, v, mode, mask):
    if mode == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def split(t):
        return t.view(HEADS, -1, BLOCK, t.size(-1)).transpose(0, 1)

    def extend(t):
        ends = t[:, :, -1].transpose(0, 1)
        return torch.cat((t, ends.expand(t.shape[0], -1, -1, -1)), dim=2)

    q, k, v = map(split, (q, k, v))
    if mode == "local":
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        y = F.scaled_dot_product_attention(q, extend(k), extend(v), attn_mask=mask)
    return y.transpose(0, 1).reshape(1, HEADS, LENGTH, -1)


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x, mode, cos, sin, mask):
        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            return t * cos + torch.cat((-b, a), dim=-1) * sin

        q, k, v = self.qkv(self.norm(x)).view(1, LENGTH, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        y = attention(rotate(q), rotate(k), v, mode, mask)
        x = x + self.proj(y.transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class Transformer(nn.Module):
    def __init__(self, width, sparse):
        super().__init__()
        self.modes = ("local", "bridge") if sparse else ("dense", "dense")
        self.embed = nn.Embedding(65, width)
        self.layers = nn.ModuleList([Layer(width), Layer(width)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 65))
        dim = width // HEADS
        angles = torch.outer(torch.arange(LENGTH), 10000.0 ** (-torch.arange(0, dim, 2) / dim))
        self.register_buffer("cos", angles.cos().repeat(1, 2))
        self.register_buffer("sin", angles.sin().repeat(1, 2))
        count = LENGTH // BLOCK
        within = torch.ones(BLOCK, BLOCK, dtype=torch.bool).tril().expand(count, -1, -1)
        prior = torch.ones(count, count, dtype=torch.bool).tril(-1)[:, None].expand(-1, BLOCK, -1)
        allowed = torch.cat((within, prior), -1)[:, None]
        self.register_buffer("mask", torch.zeros(allowed.shape).masked_fill_(~allowed, -torch.inf))

    def forward(self, x):
        x = self.embed(x)
        for layer, mode in zip(self.layers, self.modes):
            x = layer(x, mode, self.cos, self.sin, self.mask)
        return self.out(x)


def train(model, tokens, offsets):
    optimizer = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95), weight_decay=0.01)
    for i, pos in enumerate(offsets):
        if i < 16:
            rate = 0.003 * (i + 1) / 16
        else:
            rate = 0.0003 + 0.00135 * (1 + math.cos(math.pi * (i - 16) / (STEPS - 17)))
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(tokens[pos : pos + LENGTH]), tokens[pos + 1 : pos + LENGTH + 1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def score(model, test):
    model = model.cpu().eval()
    hits, losses = 0, []
    for pos in range(0, HOLDOUT, LENGTH):
        logits = model(test[pos : pos + LENGTH]).double()
        y = test[pos + 1 : pos + LENGTH + 1]
        hits += int((logits.argmax(-1) == y).sum())
        losses.append(F.cross_entropy(logits, y, reduction="sum").item())
    return round(math.fsum(losses) * 1_000_000), hits


def main(source):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Requires Metal with CPU fallback disabled")
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expected the pinned Tiny Shakespeare file")
    torch.set_num_threads(6)
    vocab = {c: i for i, c in enumerate(sorted(set(raw[: -HOLDOUT - 1])))}
    ids = torch.tensor([vocab[c] for c in raw])
    text, test = ids[: -HOLDOUT - 1], ids[-HOLDOUT - 1 :]
    meter = AppleEnergyMonitor()

    def measure(fn):
        torch.mps.synchronize()
        meter.begin_window("run")
        start = time.perf_counter_ns()
        fn()
        torch.mps.synchronize()
        elapsed = time.perf_counter_ns() - start
        e = meter.end_window("run")
        if None in (e.cpu_total_mj, e.gpu_mj, e.dram_mj):
            raise RuntimeError("Incomplete energy counters")
        return dict(elapsed_ns=elapsed, cpu_mj=e.cpu_total_mj, gpu_mj=e.gpu_mj, dram_mj=e.dram_mj)

    rows = []
    for index, seed in enumerate((11, 23, 37)):
        rng = random.Random(seed)
        offsets = [rng.randrange(len(text) - LENGTH) for _ in range(STEPS)]
        for j, width in enumerate((64, 128, 256)):
            for device in ("cpu", "mps") if (index + j) % 2 == 0 else ("mps", "cpu"):
                data = text.to(device)
                for sparse in (False, True):
                    torch.manual_seed(0)
                    train(Transformer(width, sparse).to(device), data, offsets[:4])
                baseline = measure(lambda: time.sleep(2))
                pair = dict(
                    device="gpu" if device == "mps" else "cpu", seed=seed, width=width, background=baseline
                )
                for sparse in (False, True) if (index + j) % 2 == 0 else (True, False):
                    torch.manual_seed(seed)
                    model = Transformer(width, sparse).to(device)
                    window = measure(lambda: train(model, data, offsets))
                    loss, hits = score(model, test)
                    name = "sparse" if sparse else "dense"
                    pair.setdefault("first", name)
                    pair["parameters"] = sum(p.numel() for p in model.parameters())
                    pair[name] = dict(window, nll_micronats=loss, correct=hits)
                rows.append(pair)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
