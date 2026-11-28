# Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
# See the LICENSE file at the project root.
"""A GLM-5.3-Flash Q4_K GGUF with only its dense Q8_0 attention, shared
expert and output head weights changed to Q4_K, quantized from BF16.

    dense_q4k.py WORK SRC1.gguf SRC2.gguf plan
    dense_q4k.py WORK fetch      BF16 bytes of the targets (HTTP ranges)
    dense_q4k.py WORK check      BF16 against the dequantized Q8_0
    dense_q4k.py WORK quant      BF16 -> Q4_K (bf16_to_q4k next to this)
    dense_q4k.py WORK OUT.gguf assemble

Every other tensor and every metadata entry (but the split ones) is
copied byte for byte, so the routed experts and the rest stay as they
are. Reads and writes go in chunks and are dropped from the page cache:
the hosts run other GPU work in the remaining memory.
"""
import json
import os
import re
import struct
import subprocess
import sys
import urllib.request

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as T
from gguf import quants

REPO = "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/a38483c8cd5df544f53d70fb281afe97369d5ab6/BF16/"
BF16 = ["GLM-5.3-Flash-BF16-%05d-of-00014.gguf" % i for i in range(1, 15)]
TARGETS = re.compile(
    r"^(blk\.\d+\.(attn_output|attn_q|attn_k|attn_v|attn_q_a|attn_q_b|ffn_(gate|up|down)_shexp)\.weight|output\.weight)$")
CHUNK = 64 << 20

# --- GGUF headers -------------------------------------------------------------

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Buf:
    def __init__(self, data):
        self.d, self.p = data, 0

    def take(self, n):
        if self.p + n > len(self.d):
            raise EOFError
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def u(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def s(self):
        return self.take(self.u("<Q")).decode()


def skip_value(b, t):
    if t == 8:
        b.s()
    elif t == 9:
        et, n = b.u("<I"), b.u("<Q")
        for _ in range(n):
            skip_value(b, et)
    else:
        b.u(SCALAR[t])


def header(data):
    """Metadata entries as raw bytes, the tensors, and where data starts."""
    b = Buf(data)
    assert b.take(4) == b"GGUF" and b.u("<I") == 3
    n_t, n_kv = b.u("<Q"), b.u("<Q")
    kvs, align = [], 32
    for _ in range(n_kv):
        start = b.p
        key, t = b.s(), b.u("<I")
        vstart = b.p
        skip_value(b, t)
        if key == "general.alignment":
            align = struct.unpack("<I", data[vstart:vstart + 4])[0]
        kvs.append((key, data[start:b.p]))
    tensors = []
    for _ in range(n_t):
        name = b.s()
        dims = [b.u("<Q") for _ in range(b.u("<I"))]
        tensors.append({"name": name, "dims": dims, "type": b.u("<I"), "offset": b.u("<Q")})
    data_start = (b.p + align - 1) // align * align
    return kvs, tensors, data_start, align


def nbytes(t):
    n = int(np.prod(t["dims"]))
    blk, size = GGML_QUANT_SIZES[T(t["type"])]
    return n // blk * size


def remote_header(name):
    n = 1 << 20
    while True:
        data = get(name, 0, n, exact=False)
        try:
            return header(data)
        except EOFError:
            if len(data) < n:
                raise
            n *= 4


def get(name, off, size, exact=True):
    """`size' bytes at `off'; fewer only at the end of the file when not `exact'."""
    req = urllib.request.Request(REPO + name, headers={"Range": "bytes=%d-%d" % (off, off + size - 1)})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    if len(data) != size and (exact or len(data) > size):
        raise IOError("%s: asked %d bytes at %d, got %d" % (name, size, off, len(data)))
    return data


def drop(f):
    try:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass

# --- stages -------------------------------------------------------------------


def local(srcs):
    out = []
    for path in srcs:
        with open(path, "rb") as f:
            n = 1 << 20
            while True:
                f.seek(0)
                try:
                    kvs, ts, ds, al = header(f.read(n))
                    break
                except EOFError:
                    n *= 4
        out.append({"path": path, "kvs": kvs, "tensors": ts, "data_start": ds, "align": al})
    return out


def plan(work, srcs):
    srcs_h = local(srcs)
    remote = {}
    for name in BF16:
        _, ts, ds, _ = remote_header(name)
        for t in ts:
            remote[t["name"]] = {"file": name, "offset": ds + t["offset"], "dims": t["dims"], "type": t["type"]}
    targets = []
    for s in srcs_h:
        for t in s["tensors"]:
            if TARGETS.match(t["name"]) and t["type"] == T.Q8_0:
                r = remote[t["name"]]
                assert r["dims"] == t["dims"] and r["type"] == T.BF16, (t["name"], r)
                targets.append({
                    "name": t["name"], "dims": t["dims"], "src": s["path"],
                    "src_offset": s["data_start"] + t["offset"], "src_bytes": nbytes(t),
                    "bf16": r, "bf16_bytes": int(np.prod(t["dims"])) * 2})
    json.dump({"srcs": srcs, "targets": targets}, open(os.path.join(work, "plan.json"), "w"), indent=1)
    print("%d targets, %.3f GB Q8_0, %.3f GB BF16 to fetch" % (
        len(targets), sum(t["src_bytes"] for t in targets) / 1e9, sum(t["bf16_bytes"] for t in targets) / 1e9))


def fetch(work):
    p = json.load(open(os.path.join(work, "plan.json")))
    for t in p["targets"]:
        path = os.path.join(work, t["name"] + ".bf16")
        if os.path.exists(path) and os.path.getsize(path) == t["bf16_bytes"]:
            continue
        with open(path + ".part", "wb") as f:
            done = 0
            while done < t["bf16_bytes"]:
                n = min(CHUNK, t["bf16_bytes"] - done)
                f.write(get(t["bf16"]["file"], t["bf16"]["offset"] + done, n))
                done += n
            f.flush()
            drop(f)
        os.rename(path + ".part", path)
    print("fetched %d tensors" % len(p["targets"]))


def rows(t, rows_per):
    return t["dims"][0], int(np.prod(t["dims"][1:])), rows_per


def rel_err(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(1e-30, np.sqrt(np.mean(b ** 2))))


def compare(work, t, qtype, qpath, qoff):
    """RMS error of a quantized copy against the BF16, relative to the BF16's RMS."""
    ne0, nrows, step = rows(t, 512)
    qrow = ne0 // GGML_QUANT_SIZES[qtype][0] * GGML_QUANT_SIZES[qtype][1]
    se = ss = 0.0
    with open(os.path.join(work, t["name"] + ".bf16"), "rb") as fb, open(qpath, "rb") as fq:
        fq.seek(qoff)
        for r in range(0, nrows, step):
            k = min(step, nrows - r)
            b = np.frombuffer(fb.read(k * ne0 * 2), dtype=np.uint16).astype(np.uint32) << 16
            b = b.view(np.float32).reshape(k, ne0).astype(np.float64)
            q = quants.dequantize(np.frombuffer(fq.read(k * qrow), dtype=np.uint8).reshape(k, qrow), qtype)
            se += float(np.sum((q.astype(np.float64) - b) ** 2))
            ss += float(np.sum(b ** 2))
        drop(fb)
        drop(fq)
    return float(np.sqrt(se / max(1e-30, ss)))


def check(work):
    p = json.load(open(os.path.join(work, "plan.json")))
    out = {}
    for t in p["targets"]:
        out[t["name"]] = compare(work, t, T.Q8_0, t["src"], t["src_offset"])
    json.dump(out, open(os.path.join(work, "check.json"), "w"), indent=1)
    worst = max(out.items(), key=lambda kv: kv[1])
    print("Q8_0 against BF16: relative RMS error median %.5f, worst %.5f (%s)" % (
        float(np.median(list(out.values()))), worst[1], worst[0]))


def quant(work):
    p = json.load(open(os.path.join(work, "plan.json")))
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bf16_to_q4k")
    out = {}
    for t in p["targets"]:
        src = os.path.join(work, t["name"] + ".bf16")
        dst = os.path.join(work, t["name"] + ".q4k")
        want = int(np.prod(t["dims"])) // 256 * 144
        if not (os.path.exists(dst) and os.path.getsize(dst) == want):
            subprocess.run([tool, src, dst, str(t["dims"][0])], check=True, capture_output=True)
        assert os.path.getsize(dst) == want, t["name"]
        out[t["name"]] = {"q4k_bytes": want, "q4k_err": compare(work, t, T.Q4_K, dst, 0)}
    json.dump(out, open(os.path.join(work, "quant.json"), "w"), indent=1)
    print("quantized %d tensors to Q4_K" % len(out))


def assemble(work, out_path):
    p = json.load(open(os.path.join(work, "plan.json")))
    srcs = local(p["srcs"])
    targets = {t["name"]: t for t in p["targets"]}
    kvs = [raw for key, raw in srcs[0]["kvs"] if not key.startswith("split.")]
    align = srcs[0]["align"]
    items = []
    for s in srcs:
        for t in s["tensors"]:
            if t["name"] in targets:
                items.append((t, T.Q4_K, os.path.join(work, t["name"] + ".q4k"), 0))
            else:
                items.append((t, T(t["type"]), s["path"], s["data_start"] + t["offset"]))
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(items), len(kvs)))
    for raw in kvs:
        head += raw
    off = 0
    layout = []
    for t, ty, path, src_off in items:
        size = nbytes({"dims": t["dims"], "type": int(ty)})
        name = t["name"].encode()
        head += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(t["dims"]))
        head += b"".join(struct.pack("<Q", d) for d in t["dims"]) + struct.pack("<IQ", int(ty), off)
        layout.append((path, src_off, size, off))
        off = (off + size + align - 1) // align * align
    head += b"\0" * ((-len(head)) % align)
    with open(out_path + ".part", "wb") as fo:
        fo.write(head)
        base = len(head)
        for path, src_off, size, toff in layout:
            fo.seek(base + toff)
            with open(path, "rb") as fi:
                fi.seek(src_off)
                left = size
                while left:
                    chunk = fi.read(min(CHUNK, left))
                    fo.write(chunk)
                    left -= len(chunk)
                drop(fi)
            fo.flush()
            drop(fo)
        fo.truncate(base + off)
    os.rename(out_path + ".part", out_path)
    changed = [{"name": n, "from": "Q8_0", "to": "Q4_K", "dims": t["dims"], "from_bytes": t["src_bytes"],
                "to_bytes": int(np.prod(t["dims"])) // 256 * 144} for n, t in targets.items()]
    json.dump({"out": out_path, "bytes": os.path.getsize(out_path), "changed": changed},
              open(os.path.join(work, "manifest.json"), "w"), indent=1)
    print("%s: %.3f GB, %d tensors changed, %.3f GB -> %.3f GB" % (
        out_path, os.path.getsize(out_path) / 1e9, len(changed),
        sum(c["from_bytes"] for c in changed) / 1e9, sum(c["to_bytes"] for c in changed) / 1e9))


if __name__ == "__main__":
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    if sys.argv[-1] == "plan":
        plan(work, sys.argv[2:-1])
    elif sys.argv[-1] == "assemble":
        assemble(work, sys.argv[2])
    else:
        {"fetch": fetch, "check": check, "quant": quant}[sys.argv[2]](work)
