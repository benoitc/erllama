# Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
# See the LICENSE file at the project root.
"""Freeze the held-out quality set for comparing GLM-5.3-Flash GGUFs.

    build_set.py CODE.json OUT.json

Four workloads, every document picked by a fixed rule (sorted by a hash
of its id, never by how a model scores it), every source at a pinned
revision:

  chat          16 conversations, HuggingFaceH4/ultrachat_200k test_sft
                (MIT); only the assistant turns are scored
  code          16 erllama sources (CODE.json, from git at a commit)
  multilingual  16 documents, 2 each in 8 languages, the human
                translations of google/wmt24pp (Apache-2.0)
  long          8 book windows, PG-19 test (emozilla/pg19-test,
                public-domain books); 14,336 tokens of context, the
                next 2,048 scored

The scoring rule of each workload is in the file; erllama_tp_mtp_SUITE
tokenizes the texts with the model's vocabulary and scores both GGUFs on
the same tokens.
"""
import hashlib
import io
import json
import sys
import urllib.request

import pyarrow.parquet as pq

ULTRACHAT = ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a",
             "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet")
WMT = ("google/wmt24pp", "fd7405c06494bc66a57b25f55d217a72f96e60dc")
LANGS = ["de_DE", "fr_FR", "es_MX", "ru_RU", "zh_CN", "ja_JP", "ar_EG", "hi_IN"]
PG19 = ("emozilla/pg19-test", "c5e39bf32e33f9111323aa68d7d9000d22722035",
        "data/test-00000-of-00001-29a571947c0b5ccc.parquet")


def fetch(repo, rev, path):
    url = "https://huggingface.co/datasets/%s/resolve/%s/%s" % (repo, rev, path)
    with urllib.request.urlopen(url, timeout=600) as r:
        return r.read()


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def chat():
    t = pq.read_table(io.BytesIO(fetch(*ULTRACHAT))).to_pylist()
    picked = []
    for row in sorted(t, key=lambda r: key(r["prompt_id"])):
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        n_asst = sum(1 for m in msgs if m["role"] == "assistant")
        chars = sum(len(m["content"]) for m in msgs)
        if msgs and msgs[0]["role"] == "user" and 1 <= n_asst <= 3 and 1500 <= chars <= 7000:
            picked.append({"id": "chat/" + row["prompt_id"][:16], "workload": "chat", "messages": msgs})
        if len(picked) == 16:
            break
    return picked


def multilingual():
    docs = []
    for lang in LANGS:
        rows = [json.loads(l) for l in fetch(WMT[0], WMT[1], "en-%s.jsonl" % lang).decode().splitlines() if l]
        by = {}
        for r in rows:
            if r["domain"] == "canary" or r["is_bad_source"]:
                continue
            by.setdefault(r["document_id"], []).append(r)
        cands = []
        for doc_id, segs in by.items():
            text = "\n".join(s["target"] for s in sorted(segs, key=lambda s: s["segment_id"]))
            if 1200 <= len(text) <= 6000:
                cands.append((key(lang + doc_id), doc_id, text))
        for _, doc_id, text in sorted(cands)[:2]:
            docs.append({"id": "multilingual/%s/%s" % (lang, doc_id), "workload": "multilingual", "text": text})
    return docs


def long():
    t = pq.read_table(io.BytesIO(fetch(*PG19))).to_pylist()
    docs = []
    for row in sorted(t, key=lambda r: key(r["short_book_title"] + str(r.get("publication_date")))):
        text = row["text"]
        if len(text) < 300000:
            continue
        start = len(text) * 3 // 10
        start = text.index("\n", start) + 1
        docs.append({"id": "long/" + row["short_book_title"][:60], "workload": "long",
                     "text": text[start:start + 90000]})
        if len(docs) == 8:
            break
    return docs


RULES = {
    "chat": {"score": "assistant turns", "max_tokens": 3072},
    "code": {"context": 256, "max_tokens": 1536},
    "multilingual": {"context": 64, "max_tokens": 1024},
    "long": {"context": 14336, "scored": 2048},
}

if __name__ == "__main__":
    code = json.load(open(sys.argv[1]))
    docs = chat() + code["docs"] + multilingual() + long()
    out = {
        "sources": {
            "chat": "%s@%s %s" % ULTRACHAT,
            "code": code["source"],
            "multilingual": "%s@%s %s" % (WMT[0], WMT[1], ",".join(LANGS)),
            "long": "%s@%s %s" % PG19,
        },
        "rules": RULES,
        "docs": docs,
    }
    blob = json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True).encode()
    open(sys.argv[2], "wb").write(blob)
    counts = {}
    for d in docs:
        counts[d["workload"]] = counts.get(d["workload"], 0) + 1
    print(counts, "sha256", hashlib.sha256(blob).hexdigest())
