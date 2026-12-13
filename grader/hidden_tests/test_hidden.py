import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch

from tinytext.data import load_records
from tinytext.infer import load_bundle, predict_records
from tinytext.vocab import encode

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT = os.path.join(REPO_ROOT, "checkpoints", "model.pt")


def _record(record_id, text, label=None):
    return {"id": record_id, "text": text, "expected_label": label}


class HiddenTorchTaskTests(unittest.TestCase):
    def setUp(self):
        self.model, self.vocab, self.config, self.device = load_bundle(
            CHECKPOINT, device="cpu"
        )

    def test_checkpoint_loads_on_cpu_and_is_in_eval_mode(self):
        self.assertEqual(str(self.device), "cpu")
        self.assertFalse(self.model.training)

    def test_empty_input(self):
        report = predict_records([], [], self.model, self.vocab, batch_size=4, device="cpu")

        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["total"], 0)
        self.assertEqual(report["processed"], 0)
        self.assertEqual(report["labeled"], 0)
        self.assertEqual(report["skipped"], 0)
        self.assertEqual(report["correct"], 0)
        self.assertEqual(report["accuracy"], 0.0)
        self.assertEqual(report["tokens"], 0)
        self.assertEqual(report["tokens_per_second"], 0.0)
        self.assertEqual(report["errors"], [])

    def test_all_malformed_lines(self):
        handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl", delete=False)
        try:
            handle.write("{bad\n")
            handle.write("[]\n")
            handle.write('{"id": "x"}\n')
        finally:
            handle.close()
        self.addCleanup(lambda: os.path.exists(handle.name) and os.unlink(handle.name))

        records, errors = load_records(handle.name)
        report = predict_records(records, errors, self.model, self.vocab, batch_size=4, device="cpu")

        self.assertEqual(len(records), 0)
        self.assertEqual(len(errors), 3)
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["processed"], 0)
        self.assertEqual(report["skipped"], 3)
        self.assertEqual(report["accuracy"], 0.0)

    def test_no_labels_means_zero_accuracy(self):
        records = [
            _record("1", "good"),
            _record("2", "bad"),
            _record("3", "good very good"),
        ]
        report = predict_records(records, [], self.model, self.vocab, batch_size=2, device="cpu")

        self.assertEqual(report["processed"], 3)
        self.assertEqual(report["labeled"], 0)
        self.assertEqual(report["correct"], 0)
        self.assertEqual(report["accuracy"], 0.0)

    def test_batch_size_does_not_change_summary(self):
        texts = ["good", "bad", "good very good", "terrible", "great", "awful", "nice", "slow", "happy"]
        records = [_record(str(index), text) for index, text in enumerate(texts)]

        reports = [
            predict_records(records, [], self.model, self.vocab, batch_size=size, device="cpu")
            for size in (1, 4, 100)
        ]

        keys = ("total", "processed", "labeled", "skipped", "correct", "accuracy", "tokens")
        for report in reports[1:]:
            for key in keys:
                self.assertEqual(report[key], reports[0][key], key)

        first = [(item["id"], item["predicted_label"]) for item in reports[0]["predictions"]]
        for report in reports[1:]:
            self.assertEqual(
                [(item["id"], item["predicted_label"]) for item in report["predictions"]],
                first,
            )

    def test_same_sentence_is_invariant_to_padding(self):
        ids = encode("good", self.vocab)
        one = torch.tensor([ids], dtype=torch.long)
        padded = torch.tensor([ids + [0, 0, 0, 0]], dtype=torch.long)

        self.model.eval()
        with torch.no_grad():
            one_logits = self.model(one)
            padded_logits = self.model(padded)

        self.assertTrue(torch.allclose(one_logits, padded_logits, atol=1e-6))

    def test_repeated_runs_are_deterministic(self):
        records = [_record("1", "good"), _record("2", "bad"), _record("3", "great")]
        first = predict_records(records, [], self.model, self.vocab, batch_size=2, device="cpu")
        second = predict_records(records, [], self.model, self.vocab, batch_size=2, device="cpu")

        self.assertEqual(
            [(item["id"], item["predicted_label"], item["confidence"]) for item in first["predictions"]],
            [(item["id"], item["predicted_label"], item["confidence"]) for item in second["predictions"]],
        )

    def test_accuracy_uses_labeled_records(self):
        probe = [_record("1", "good"), _record("2", "bad"), _record("3", "great")]
        probe_report = predict_records(probe, [], self.model, self.vocab, batch_size=3, device="cpu")
        predicted = [item["predicted_label"] for item in probe_report["predictions"]]
        wrong = "positive" if predicted[1] == "negative" else "negative"
        records = [
            _record("1", "good", predicted[0]),
            _record("2", "bad", wrong),
            _record("3", "great", None),
        ]

        report = predict_records(records, [], self.model, self.vocab, batch_size=3, device="cpu")

        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["labeled"], 2)
        self.assertAlmostEqual(report["accuracy"], 0.5)

    def test_tokens_use_word_tokenizer(self):
        report = predict_records(
            [_record("1", "good...very")],
            [],
            self.model,
            self.vocab,
            batch_size=1,
            device="cpu",
        )
        self.assertEqual(report["tokens"], 2)

    def test_cli_processes_partial_last_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "input.jsonl")
            output_path = os.path.join(tmp, "report.json")
            with open(input_path, "w", encoding="utf-8") as handle:
                for index, text in enumerate(["good", "bad", "great", "awful", "nice"]):
                    handle.write(
                        json.dumps(
                            {"id": str(index), "text": text, "expected_label": None}
                        )
                        + "\n"
                    )

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tinytext.cli",
                    "--checkpoint",
                    CHECKPOINT,
                    "--input",
                    input_path,
                    "--output",
                    output_path,
                    "--batch-size",
                    "4",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            with open(output_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["processed"], 5)
            self.assertEqual(report["total"], 5)


if __name__ == "__main__":
    unittest.main()
