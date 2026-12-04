"""Contract tests using HTTP-shaped synthetic replies; no model is loaded."""

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import task_eval as ev


class TasksTest(unittest.TestCase):
    def setUp(self):
        self.items = ev.cases()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = ev.manifest(self.items)
        self.freeze = {
            "status": "frozen",
            "approved_by": "unit-test fixture",
            "manifest_sha256": ev.digest(self.manifest),
            "min_control_correct": dict.fromkeys(ev.WORKLOADS, 3),
            "max_new_failures": dict.fromkeys(ev.WORKLOADS, 0),
        }
        self.freeze_path = self.root / "freeze.json"
        self.freeze_path.write_text(json.dumps(self.freeze))

    def arm(self, label):
        output = self.root / (label + ".jsonl")
        args = SimpleNamespace(
            arm=label,
            url="http://fixture.invalid/v1/chat/completions",
            model=label + "-model",
            model_sha256=("a" if label == "control" else "b") * 64,
            output=output,
        )
        seen = []

        def reply(request, timeout):
            i = len(seen)
            payload = json.loads(request.data)
            self.assertEqual(payload.pop("model"), args.model)
            self.assertEqual(request.method, "POST")
            self.assertEqual(payload, ev.request_body(self.items[i]))
            seen.append(self.items[i]["id"])
            data = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": ev.canonical(self.items[i]["expected"]),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 14400 if "ledger" in self.items[i] else 45,
                    "completion_tokens": 15,
                },
                "speculative": {"drafted": 8, "rounds": 8, "accepted": 6},
            }
            response = io.BytesIO(json.dumps(data).encode())
            response.status = 200
            return response

        with patch.object(ev, "urlopen", side_effect=reply):
            ev.collect(args, self.items, ev.protocol(self.freeze_path, self.items))
        self.assertEqual(len(seen), 16)
        return ev.read_arm(output, self.items, self.freeze)

    def test_matched_http(self):
        left, right = self.arm("control"), self.arm("candidate")
        self.assertEqual(
            ev.compare(left, right, self.items, self.freeze)["status"],
            "passes_task_screen",
        )
        left[0]["text"] = "[]"
        right[1]["text"] = "[]"
        report = ev.compare(left, right, self.items, self.freeze)
        self.assertEqual(report["status"], "fails_task_screen")
        self.assertEqual(report["workloads"]["chat"]["new_failures"], 1)
        self.assertEqual(report["workloads"]["chat"]["control_correct"], 3)
        self.assertEqual(report["workloads"]["chat"]["candidate_correct"], 3)
        left[2]["text"] = "[]"
        self.assertEqual(
            ev.compare(left, right, self.items, self.freeze)["status"],
            "inconclusive_control",
        )
        right[0]["usage"]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "token counts differ"):
            ev.compare(left, right, self.items, self.freeze)

    def test_output_is_data(self):
        for text in (
            '{"x":0,"x":1}',
            '{"x":true}',
            '{"x":1} extra',
            '```json\n{"x":1}\n```',
            "import os; print(1)",
            "null",
            "NaN",
        ):
            self.assertFalse(ev.correct({"x": 1}, {"finish": "stop", "text": text}))
        self.assertFalse(ev.correct([7], {"finish": "length", "text": "[7]"}))
        self.assertTrue(
            ev.correct(
                {"a": 1, "b": "é"}, {"finish": "stop", "text": ' { "b":"é", "a":1 } '}
            )
        )

    def test_long_keys_and_coverage(self):
        for case in self.items:
            if "ledger" not in case:
                continue
            prompt = ev.request_body(case)["messages"][-1]["content"]
            lines = prompt.splitlines()
            entries = dict(row.split(" | ") for row in lines[1:-1])
            self.assertEqual(len(entries), 1024)
            self.assertEqual(
                case["expected"],
                [entries[f"R{i:04d}"] for i in case["ledger"]["query"]],
            )
            self.assertTrue(all(answer not in lines[-1] for answer in case["expected"]))
        left = self.arm("control")
        for field, value in (
            ("request_sha256", "abc"),
            ("reasoning_present", True),
            ("speculative", {}),
        ):
            with self.assertRaises(ValueError):
                ev.validate_row({**left[-1], field: value}, self.items[-1], self.freeze)
        left[-1]["usage"]["prompt_tokens"] = 20
        with self.assertRaisesRegex(ValueError, "prompt too short"):
            ev.validate_row(left[-1], self.items[-1], self.freeze)
        path = self.root / "control.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "complete corpus"):
            ev.read_arm(path, self.items, self.freeze)

    def test_freeze_is_required(self):
        for override in (
            {"status": "proposed"},
            {"approved_by": ""},
            {"manifest_sha256": "stale"},
            {"max_new_failures": dict.fromkeys(ev.WORKLOADS, 5)},
        ):
            self.freeze_path.write_text(json.dumps({**self.freeze, **override}))
            with self.assertRaises(ValueError):
                ev.protocol(self.freeze_path, self.items)


if __name__ == "__main__":
    unittest.main()
