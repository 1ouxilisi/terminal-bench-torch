import unittest

from tinytext.vocab import UNK_ID, count_tokens, encode, tokenize


class VocabTests(unittest.TestCase):
    def test_tokenize_drops_punctuation(self):
        self.assertEqual(tokenize("Good, VERY good!"), ["good", "very", "good"])

    def test_count_tokens_is_not_whitespace_split(self):
        self.assertEqual(count_tokens("good...very"), 2)

    def test_encode_uses_unk_for_unknown_words(self):
        vocab = {"<pad>": 0, "<unk>": 1, "good": 2}
        self.assertEqual(encode("good mystery", vocab), [2, UNK_ID])


if __name__ == "__main__":
    unittest.main()
