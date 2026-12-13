import os
import unittest

import torch

from tinytext.infer import load_bundle
from tinytext.vocab import encode

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT = os.path.join(REPO_ROOT, "checkpoints", "model.pt")


class ModelTests(unittest.TestCase):
    def test_masked_pooling_ignores_padding(self):
        model, vocab, _, _ = load_bundle(CHECKPOINT, device="cpu")
        ids = encode("good", vocab)
        single = torch.tensor([ids], dtype=torch.long)
        padded = torch.tensor([ids + [0, 0, 0]], dtype=torch.long)

        model.eval()
        with torch.no_grad():
            single_logits = model(single)
            padded_logits = model(padded)

        self.assertTrue(torch.allclose(single_logits, padded_logits, atol=1e-6))

    def test_batch_padding_does_not_change_row_logits(self):
        model, vocab, _, _ = load_bundle(CHECKPOINT, device="cpu")
        short_ids = encode("bad", vocab)
        long_ids = encode("good very good", vocab)
        padded_short = short_ids + [0] * (len(long_ids) - len(short_ids))
        batch = torch.tensor([long_ids, padded_short], dtype=torch.long)

        model.eval()
        with torch.no_grad():
            batch_logits = model(batch)
            short_logits = model(torch.tensor([short_ids], dtype=torch.long))

        self.assertTrue(torch.allclose(batch_logits[1], short_logits[0], atol=1e-6))

    def test_output_shape(self):
        model, vocab, _, _ = load_bundle(CHECKPOINT, device="cpu")
        ids = encode("good", vocab)
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor([ids, ids], dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
