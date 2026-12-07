"""Qwen4 PLE n-gram embedding on the host (doc/14): the hash of the 2- and 3-gram ending at each token, and row
lookups in the 160M x 128 table.

Hash (transformers qwen4_exp Qwen4ExpTextNGramEmbedding): for position t, the tokens t, t-1, t-2 of the same EOS
segment (a token before the last EOS before t, or before the sequence start, is replaced by EOS), mixed as
  m_n = tok_t * M0 ^ tok_{t-1} * M1 [^ tok_{t-2} * M2]   (int64, wrapping)
and per head j of the n-gram's 8 heads: row = m_n mod size_j + offset_j. 16 rows of 128 = a [2048] embedding.

Tables:
  Int8Table      : scripts/convert_qwen4_ngram.py output on the SSD (int8 rows + one fp16 scale per row, ~0.6% error)
  SafetensorsTable: the checkpoint's BF16 shards (exact; random reads from the HDD are slow: for references)"""
import json
import os

import numpy as np
import torch

PLE_PREFIX = "model.language_model.layers.1.ple."
SHARD_PREFIX = PLE_PREFIX + "ple_embedding.ngram_embedding.shard_"
_RWF_NOWAIT = 8  # linux/fs.h (os.preadv's flags are unavailable in this Python build: libc preadv2 via ctypes)


class NgramHash:
    def __init__(self, sd, eos):
        p = PLE_PREFIX + "ple_embedding."
        self.mult = sd[p + "layer_multipliers"].long()
        self.sizes = sd[p + "ngram_heads_vocab_sizes"].long()
        self.offs = sd[p + "ngram_heads_offsets"].long()
        self.eos = eos

    def rows(self, history, toks):
        """Table rows [len(toks), 16] for tokens toks following history (the sequence's earlier tokens; only the
        last two matter). Vectorized (the per-token loop took ~14 ms for 2,048 tokens: _rows_loop, the reference)."""
        seq = np.asarray(list(history[-2:]) + list(toks), dtype=np.int64)
        h0 = len(seq) - len(toks)
        n = len(toks)
        t = np.arange(h0, h0 + n)
        noeos = seq != self.eos
        sh = [torch.from_numpy(seq[h0:].copy())]
        ok = np.ones(n, dtype=bool)
        for s in (1, 2):  # shift s valid if t - s >= 0 and none of the s tokens before t is EOS
            ok &= (t - s >= 0) & noeos[np.maximum(t - s, 0)]
            sh.append(torch.from_numpy(np.where(ok, seq[np.maximum(t - s, 0)], self.eos)))
        blocks = []
        for ng in (2, 3):
            m = sh[0] * self.mult[0]
            for p in range(1, ng):
                m = torch.bitwise_xor(m, sh[p] * self.mult[p])
            a, b = (ng - 2) * 8, (ng - 1) * 8
            blocks.append(torch.remainder(m.unsqueeze(-1), self.sizes[a:b].view(1, -1)) + self.offs[a:b].view(1, -1))
        return torch.cat(blocks, -1)

    def _rows_loop(self, history, toks):
        seq = list(history[-2:]) + list(toks)
        h0 = len(seq) - len(toks)
        ids = torch.tensor(seq, dtype=torch.long)
        n = len(toks)
        # shifted tokens with the EOS rule: shift s is valid if none of the s tokens before t is EOS and t - s >= 0
        # (history before the sequence start counts as EOS, as the reference pads its context with EOS)
        sh = [ids[h0:]]
        for s in (1, 2):
            out = torch.full((n,), self.eos, dtype=torch.long)
            for i in range(n):
                t = h0 + i
                if t - s >= 0 and all(int(ids[t - r]) != self.eos for r in range(1, s + 1)):
                    out[i] = ids[t - s]
            sh.append(out)
        blocks = []
        for ng in (2, 3):
            m = sh[0] * self.mult[0]
            for p in range(1, ng):
                m = torch.bitwise_xor(m, sh[p] * self.mult[p])
            a, b = (ng - 2) * 8, (ng - 1) * 8
            blocks.append(torch.remainder(m.unsqueeze(-1), self.sizes[a:b].view(1, -1)) + self.offs[a:b].view(1, -1))
        return torch.cat(blocks, -1)


def _libc_preadv2():
    import ctypes

    class IOVec(ctypes.Structure):
        _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]

    try:
        f = ctypes.CDLL(None, use_errno=True).preadv2
    except (OSError, AttributeError):
        return None, IOVec
    f.argtypes = [ctypes.c_int, ctypes.POINTER(IOVec), ctypes.c_int, ctypes.c_long, ctypes.c_int]
    f.restype = ctypes.c_ssize_t
    return f, IOVec


_preadv2, _IOVec = _libc_preadv2()


def _native_gather():
    """ngram_gather.c built into ~/.cache/tsugumi (once) and loaded; None if that fails (the Python path is used)."""
    import ctypes
    import subprocess
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ngram_gather.c")
    d = os.path.join(os.path.expanduser("~"), ".cache", "tsugumi")
    so = os.path.join(d, "ngram_gather.so")
    try:
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            os.makedirs(d, exist_ok=True)
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", so + ".tmp", src], check=True,
                           capture_output=True)
            os.replace(so + ".tmp", so)
        f = ctypes.CDLL(so).gather
    except (OSError, subprocess.CalledProcessError):
        return None
    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    f.restype = ctypes.c_int
    return f


class Int8Table:
    """int8 rows + fp16 per-row scales (scripts/convert_qwen4_ngram.py). The scales (320 MB, fp16) are held in RAM;
    the rows (20 GB, on the SSD) are read with parallel preads: 64 cold random rows (one T=4 step) took ~27 ms read
    one after the other through np.memmap, ~1 ms in parallel (the SSD answers many requests at once; this SATA one
    ~100K random reads/s: a cold 2,048-token chunk's 32,768 rows take ~320 ms whatever the threads, doc/14)."""

    def __init__(self, path, threads=32):
        from concurrent.futures import ThreadPoolExecutor

        meta = json.load(open(os.path.join(path, "ngram.json")))
        self.N, self.D = meta["rows"], meta["dim"]
        self.fd = os.open(os.path.join(path, "ngram_int8.bin"), os.O_RDONLY)
        if os.environ.get("QWEN4_NGRAM_RANDOM", "1") == "1":  # no readahead around each 128 B row (random reads)
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        self.s = torch.from_numpy(np.fromfile(os.path.join(path, "ngram_scale.f16"), dtype=np.float16))
        assert len(self.s) == self.N
        self.threads = threads
        self.pool = ThreadPoolExecutor(threads)
        self.native = _native_gather() if os.environ.get("QWEN4_NGRAM_NATIVE", "1") == "1" else None
        self.cold = 0  # rows read from the SSD (native path)

    def _read(self, rs):
        fd, D = self.fd, self.D
        return b"".join([os.pread(fd, D, r * D) for r in rs])

    def _prefetch(self, fl):
        D = self.D
        for r in fl:
            os.posix_fadvise(self.fd, r * D, D, os.POSIX_FADV_WILLNEED)

    def prefetch(self, rows):
        """Start reading rows into the page cache, on a pool thread (no wait: ~12 us of syscall per row): the MTP
        passes run while the next step's rows arrive."""
        self.pool.submit(self._prefetch, rows.reshape(-1).tolist())

    def _read_cached(self, fl):
        """The rows already in the page cache into one buffer, one after the other (preadv2 with RWF_NOWAIT: ~1 us
        each, against ~8 us per row of thread-pool overhead) -> (buffer, indices of the rows not in the cache)."""
        import ctypes

        D = self.D
        buf = bytearray(len(fl) * D)
        base = ctypes.addressof((ctypes.c_char * len(buf)).from_buffer(buf))
        iov = _IOVec(0, D)
        miss = []
        for i, r in enumerate(fl):
            iov.base = base + i * D
            if _preadv2(self.fd, ctypes.byref(iov), 1, r * D, _RWF_NOWAIT) != D:
                miss.append(i)
        return buf, miss

    def lookup(self, rows):
        """rows [n, 16] -> [n, 16 * D] float32. The rows go to the threads in a few slices (one task per row cost
        ~19 us of pool overhead each: 0.6 s for a 2,048-token chunk)."""
        flat = rows.reshape(-1)
        if self.native is not None and flat.numel() >= 1024:  # prefill chunks (decode steps: the pool below)
            r64 = flat.to(torch.int64).contiguous()
            q = torch.empty(len(r64), self.D, dtype=torch.int8)
            self.cold += self.native(self.fd, r64.data_ptr(), len(r64), self.D, q.data_ptr(), int(os.environ.get("QWEN4_NGRAM_THREADS", "32")))
            return (q.float() * self.s[flat].float()[:, None]).view(rows.shape[0], -1)
        fl = flat.tolist()
        buf, miss = self._read_cached(fl) if _preadv2 is not None else (bytearray(len(fl) * self.D), range(len(fl)))
        if miss:
            mr = [fl[i] for i in miss]
            k = max(1, min(self.threads * 4, len(mr)))
            step = -(-len(mr) // k)
            data = b"".join(self.pool.map(self._read, [mr[i:i + step] for i in range(0, len(mr), step)]))
            D = self.D
            for j, i in enumerate(miss):
                buf[i * D:(i + 1) * D] = data[j * D:(j + 1) * D]
        q = torch.frombuffer(buf, dtype=torch.int8).view(len(fl), self.D).float()
        return (q * self.s[flat].float()[:, None]).view(rows.shape[0], -1)


class SafetensorsTable:
    """BF16 rows straight from the checkpoint's shard tensors (np.memmap at their data offsets)."""

    def __init__(self, model_dir):
        wm = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self.parts = []
        s = 0
        while f"{SHARD_PREFIX}{s}.weight" in wm:
            k = f"{SHARD_PREFIX}{s}.weight"
            fn = os.path.join(model_dir, wm[k])
            with open(fn, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                hdr = json.loads(f.read(n))
            info = hdr[k]
            assert info["dtype"] == "BF16"
            rows, D = info["shape"]
            self.parts.append(np.memmap(fn, dtype=np.uint16, mode="r", offset=8 + n + info["data_offsets"][0],
                                        shape=(rows, D)))
            s += 1
        self.per = self.parts[0].shape[0]
        self.D = self.parts[0].shape[1]
        assert all(p.shape[0] == self.per for p in self.parts[:-1])

    def lookup(self, rows):
        flat = rows.reshape(-1).tolist()
        out = np.empty((len(flat), self.D), dtype=np.uint16)
        for i, r in enumerate(flat):
            out[i] = self.parts[r // self.per][r % self.per]
        t = torch.from_numpy(out.astype(np.int32) << 16).view(torch.float32)
        return t.view(rows.shape[0], -1)
