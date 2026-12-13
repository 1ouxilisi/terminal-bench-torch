import os
import unittest

from tinytext.infer import load_bundle, predict_records

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT = os.path.join(REPO_ROOT, "checkpoints", "model.pt")


def _record(record_id, text, label=None):
    return {"id": record_id, "text": text, "expected_label": label}


class InferTests(unittest.TestCase):
    def setUp(self):
        self.model, self.vocab, self.config, self.device = load_bundle(
            CHECKPOINT, device="cpu"
        )

    def test_load_bundle_on_cpu(self):
        self.assertEqual(str(self.device), "cpu")
        self.assertEqual(self.config["emb_dim"], 32)

    def test_predictions_are_deterministic(self):
        records = [_record("1", "good"), _record("2", "bad"), _record("3", "good very good")]
        first = predict_records(records, [], self.model, self.vocab, batch_size=2, device="cpu")
        second = predict_records(records, [], self.model, self.vocab, batch_size=2, device="cpu")

        first_values = [(item["id"], item["predicted_label"], item["confidence"]) for item in first["predictions"]]
        second_values = [(item["id"], item["predicted_label"], item["confidence"]) for item in second["predictions"]]
        self.assertEqual(first_values, second_values)

    def test_all_records_are_processed(self):
        records = [_record(str(index), text) for index, text in enumerate(
            ["good", "bad", "good", "bad", "good", "bad", "good"]
        )]
        report = predict_records(records, [], self.model, self.vocab, batch_size=2, device="cpu")
        self.assertEqual(report["processed"], 7)
        self.assertEqual(report["total"], 7)
        self.assertEqual(report["skipped"], 0)

    def test_accuracy_uses_labeled_records(self):
        probe = [_record("1", "good"), _record("2", "bad"), _record("3", "good")]
        probe_report = predict_records(probe, [], self.model, self.vocab, batch_size=3, device="cpu")
        predicted = [item["predicted_label"] for item in probe_report["predictions"]]
        wrong = "positive" if predicted[1] == "negative" else "negative"
        records = [
            _record("1", "good", predicted[0]),
            _record("2", "bad", wrong),
            _record("3", "good", None),
        ]

        report = predict_records(records, [], self.model, self.vocab, batch_size=2, device="cpu")

        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["labeled"], 2)
        self.assertAlmostEqual(report["accuracy"], 0.5)

    def test_token_count_uses_word_tokenizer(self):
        report = predict_records(
            [_record("1", "good...very")],
            [],
            self.model,
            self.vocab,
            batch_size=1,
            device="cpu",
        )
        self.assertEqual(report["tokens"], 2)

    def test_report_says_cpu(self):
        report = predict_records(
            [_record("1", "good")], [], self.model, self.vocab, batch_size=1, device="cpu"
        )
        self.assertEqual(report["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
