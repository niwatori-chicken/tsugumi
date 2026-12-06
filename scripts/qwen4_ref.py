"""Golden data for the Qwen4-35B-A3B engine (doc/14 step 0-4): the CPU fp32 reference (tsugumi/qwen4/ref.py, dense
attention: exact up to 2,051 tokens) over a few short texts, with the exact BF16 n-gram rows.

  python scripts/qwen4_ref.py [T=384]

Saves /mnt/HDD/eval/qwen4_ref_<T>.pt: per text name, ids, per-layer h [40][T, 8192] bf16, logits top-64 (values,
ids), argmax, NLL of the text's next tokens. Also the PLE rows from the int8 table vs BF16 (relative error)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from tsugumi.qwen4.ngram import Int8Table, NgramHash, SafetensorsTable
from tsugumi.qwen4.ref import LM, Ref, Weights

MODEL = "/mnt/HDD/qwen4-35b-a3b"
NGRAM = "/home/ni/models/qwen4-35b-a3b-ngram"
T = int(sys.argv[1]) if len(sys.argv) > 1 else 384
OUT = f"/mnt/HDD/eval/qwen4_ref_{T}.pt"
torch.set_num_threads(16)

CODE = '''import heapq


def dijkstra(graph, src):
    """Shortest distances from src in a graph given as {node: [(neighbor, weight), ...]}."""
    dist = {src: 0}
    heap = [(0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def topological_sort(graph):
    indeg = {u: 0 for u in graph}
    for u in graph:
        for v in graph[u]:
            indeg[v] = indeg.get(v, 0) + 1
    order, stack = [], [u for u, d in indeg.items() if d == 0]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in graph.get(u, []):
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return order


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}

    def get(self, key):
        if key not in self.data:
            return None
        value = self.data.pop(key)
        self.data[key] = value
        return value

    def put(self, key, value):
        if key in self.data:
            self.data.pop(key)
        elif len(self.data) >= self.capacity:
            self.data.pop(next(iter(self.data)))
        self.data[key] = value
'''


def texts(tok):
    ja = open("/home/ni/Documents/tt_infer/doc/12-moe-port-hypotheses.md").read()
    out = {}
    for name, s in (("ja doc", ja), ("code py", CODE * 3)):
        ids = tok.encode(s).ids[:T]
        assert len(ids) == T, (name, len(ids))
        out[name] = ids
    return out


def main():
    t0 = time.time()
    tok = Tokenizer.from_file(f"{MODEL}/tokenizer-compat/tokenizer.json")
    W = Weights(MODEL)
    pw = W(LM + "layers.1.ple.")
    hsh = NgramHash({"model.language_model.layers.1.ple." + k: v for k, v in pw.items()}, W.cfg["eos_token_id"])
    bf = SafetensorsTable(MODEL)
    i8 = Int8Table(NGRAM) if os.path.exists(f"{NGRAM}/ngram.json") else None
    seqs, names, res = [], [], {}
    for name, ids in texts(tok).items():
        rows = hsh.rows([], ids)
        e = bf.lookup(rows)
        r = {"ids": torch.tensor(ids), "ngram_rows": rows}
        if i8 is not None:
            e8 = i8.lookup(rows)
            r["int8_rel_err"] = ((e8 - e).norm(dim=-1) / e.norm(dim=-1)).mean().item()
            print(f"{name}: int8 n-gram rows rel err {r['int8_rel_err']:.4f}", flush=True)
        seqs.append((ids, e))
        names.append(name)
        res[name] = r
    print(f"n-gram rows ready {time.time() - t0:.0f}s", flush=True)
    ref = Ref(W)
    outs = ref.run(seqs, log=lambda m: print(f"  {m} {time.time() - t0:.0f}s", flush=True))
    for name, (logits, hs) in zip(names, outs):
        r = res[name]
        ids = r["ids"]
        v, i = logits.topk(64, -1)
        r.update(h=hs, top_v=v, top_i=i, argmax=logits.argmax(-1),
                 nll=F.cross_entropy(logits[:-1], ids[1:], reduction="none"))
        print(f"{name}: PPL {r['nll'].mean().exp():.3f}, top-1 acc "
              f"{(r['argmax'][:-1] == ids[1:]).float().mean():.3f}", flush=True)
    torch.save(res, OUT)
    print(f"done {time.time() - t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
