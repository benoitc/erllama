"""Collect and score deterministic GLM downstream tasks via the chat API."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
WORKLOADS = ("chat", "code", "multilingual", "long")
OPTIONS = {
    "stream": False,
    "reasoning_effort": "none",
    "speculative": {"type": "mtp", "n_max": 1},
    "max_tokens": 96,
}
MIN_LONG_TOKENS = 8192


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def cases():
    cases = json.loads((HERE / "cases.json").read_text())
    ids = [case["id"] for case in cases]
    require(
        len(ids) == len(set(ids)) and {i.split("/")[0] for i in ids} == set(WORKLOADS),
        "bad case IDs",
    )
    return cases


def request_body(case):
    if "ledger" in case:
        ledger = case["ledger"]
        seed, size, query = ledger["seed"], ledger["rows"], ledger["query"]
        require(size == 1024 and all(0 <= n < size for n in query), "bad ledger query")
        rows = []
        for n in range(size):
            value = hashlib.sha256(f"ledger-v1/{seed}/{n}".encode()).hexdigest()[:12]
            rows.append(f"R{n:04d} | {value}")
        labels = ", ".join(f"R{n:04d}" for n in query)
        turns = [
            "Archive register (record ID | seal):\n"
            + "\n".join(rows)
            + f"\nRead the seals for {labels} in exactly that order. Return only a JSON array of strings."
        ]
    else:
        turns = case["turns"]
    require(len(turns) % 2 == 1, "expected a final user turn")
    messages = [
        {"role": ("user", "assistant")[i % 2], "content": turn}
        for i, turn in enumerate(turns)
    ]
    return {**OPTIONS, "messages": messages}


def manifest(items):
    return {
        "cases_sha256": hashlib.sha256((HERE / "cases.json").read_bytes()).hexdigest(),
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "request_sha256": {item["id"]: digest(request_body(item)) for item in items},
    }


def protocol(path, items):
    freeze = json.loads(path.read_text())
    require(
        freeze.get("status") == "frozen"
        and isinstance(freeze.get("approved_by"), str)
        and freeze["approved_by"].strip(),
        "a release-owner freeze is required before model collection or scoring",
    )
    require(
        freeze.get("manifest_sha256") == digest(manifest(items)),
        "fixture, scorer or requests changed",
    )
    for field in ("min_control_correct", "max_new_failures"):
        limits = freeze[field]
        require(set(limits) == set(WORKLOADS), f"missing {field} workload")
        for group, limit in limits.items():
            n = sum(item["id"].split("/")[0] == group for item in items)
            require(
                type(limit) is int and 0 <= limit <= n, f"invalid {field} for {group}"
            )
    return freeze


def fetch(url, payload):
    req = Request(
        url,
        data=canonical(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=600) as response:
        require(response.status == 200, f"HTTP status {response.status}")
        return json.load(response)


def collect(args, items, freeze):
    with args.output.open("x", encoding="utf-8") as out:
        for case in items:
            body = request_body(case)
            response = fetch(args.url, {**body, "model": args.model})
            (choice,) = response["choices"]
            message, usage = choice["message"], response["usage"]
            require(
                message["role"] == "assistant"
                and isinstance(message.get("content"), str),
                f"invalid reply to {case['id']}",
            )
            row = {
                "id": case["id"],
                "arm": args.arm,
                "model": args.model,
                "model_sha256": args.model_sha256,
                "request_sha256": digest(body),
                "protocol_sha256": digest(freeze),
                "finish": choice["finish_reason"],
                "text": message["content"],
                "usage": usage,
                "reasoning_present": bool(
                    message.get("reasoning_content") or message.get("reasoning")
                ),
                "speculative": response.get("speculative", {}),
            }
            validate_row(row, case, freeze)
            out.write(canonical(row) + "\n")
            out.flush()


def validate_row(row, case, freeze):
    name = case["id"]
    require(
        row["id"] == name and row["request_sha256"] == digest(request_body(case)),
        f"request mismatch for {name}",
    )
    require(row["protocol_sha256"] == digest(freeze), f"freeze mismatch for {name}")
    require(
        isinstance(row["text"], str)
        and row["reasoning_present"] is False
        and row["finish"] in ("stop", "length"),
        f"unexpected generation mode for {name}",
    )
    spec = row["speculative"]
    require(
        all(type(spec.get(k)) is int and spec[k] > 0 for k in ("rounds", "drafted")),
        f"one-guess MTP did not run for {name}",
    )
    count = row["usage"]["prompt_tokens"]
    require(
        type(count) is int and count >= (MIN_LONG_TOKENS if "ledger" in case else 1),
        f"prompt too short for {name}",
    )
    require(
        type(row["usage"]["completion_tokens"]) is int
        and row["usage"]["completion_tokens"] > 0,
        f"missing completion for {name}",
    )


def unique_pairs(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key {key}")
        obj[key] = value
    return obj


def correct(expected, row):
    if row["finish"] != "stop":
        return False
    try:
        value = json.loads(row["text"], object_pairs_hook=unique_pairs)
        return canonical(expected) == canonical(value)
    except (ValueError, RecursionError):
        return False


def read_arm(path, items, freeze):
    with path.open() as inp:
        rows = [json.loads(line) for line in inp]
    require(len(rows) == len(items), f"{path} lacks the complete corpus")
    hashes = {row["model_sha256"] for row in rows}
    require(
        len({(r["arm"], r["model"]) for r in rows}) == len(hashes) == 1,
        "mixed inputs in one arm",
    )
    (fingerprint,) = hashes
    require(
        len(fingerprint) == 64 and all(c in "0123456789abcdef" for c in fingerprint),
        "expected lowercase SHA-256 for the model or shard manifest",
    )
    for row, item in zip(rows, items):
        validate_row(row, item, freeze)
    return rows


def compare(control, candidate, items, freeze):
    require(control[0]["arm"] != candidate[0]["arm"], "use distinct arm labels")
    report = {}
    for group in WORKLOADS:
        results = []
        for case, a, b in zip(items, control, candidate):
            if case["id"].split("/")[0] != group:
                continue
            require(
                a["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"],
                f"token counts differ for {case['id']}",
            )
            results.append(
                {
                    "id": case["id"],
                    "control": correct(case["expected"], a),
                    "candidate": correct(case["expected"], b),
                }
            )
        baseline = sum(r["control"] for r in results)
        losses = sum(r["control"] and not r["candidate"] for r in results)
        report[group] = {
            "cases": results,
            "control_correct": baseline,
            "candidate_correct": sum(r["candidate"] for r in results),
            "new_failures": losses,
            "control_sufficient": baseline >= freeze["min_control_correct"][group],
            "within_loss_limit": losses <= freeze["max_new_failures"][group],
        }
    if any(not r["control_sufficient"] for r in report.values()):
        status = "inconclusive_control"
    elif any(not r["within_loss_limit"] for r in report.values()):
        status = "fails_task_screen"
    else:
        status = "passes_task_screen"
    return {
        "status": status,
        "workloads": report,
        "protocol_sha256": digest(freeze),
        "arms": [
            {k: arm[0][k] for k in ("arm", "model", "model_sha256")}
            for arm in (control, candidate)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="cmd", required=True)
    cli.add_parser("manifest")
    col = cli.add_parser("collect")
    for field in ("url", "model", "arm", "model-sha256"):
        col.add_argument("--" + field, required=True)
    col.add_argument("--output", type=Path, required=True)
    cmp = cli.add_parser("compare")
    cmp.add_argument("control", type=Path)
    cmp.add_argument("candidate", type=Path)
    for sub in (col, cmp):
        sub.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    items = cases()
    if args.cmd == "manifest":
        m = manifest(items)
        print(json.dumps({**m, "manifest_sha256": digest(m)}, indent=2))
        return
    freeze = protocol(args.freeze, items)
    if args.cmd == "collect":
        require(
            len(args.model_sha256) == 64
            and all(c in "0123456789abcdef" for c in args.model_sha256),
            "provide the model SHA-256 or SHA-256 of its checksummed shard manifest",
        )
        collect(args, items, freeze)
        return
    left, right = [
        read_arm(path, items, freeze) for path in (args.control, args.candidate)
    ]
    result = compare(left, right, items, freeze)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passes_task_screen" else 1


if __name__ == "__main__":
    raise SystemExit(main())
