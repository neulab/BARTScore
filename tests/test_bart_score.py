import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import BartConfig, BartForConditionalGeneration

from bart_score import BARTScorer, BartTokenizer


class Tokenizer:
    """Tokenize short variable-length inputs without downloading a checkpoint."""

    def __call__(self, texts, max_length, **kwargs):
        rows = [[0] + [3 + ord(c) % 30 for c in text[:max_length - 2]] + [2] for text in texts]
        width = max(map(len, rows))
        ids = torch.tensor([row + [1] * (width - len(row)) for row in rows])
        return {"input_ids": ids, "attention_mask": ids.ne(1).long()}


class BARTScorerTest(unittest.TestCase):
    def setUp(self):
        model = BartForConditionalGeneration(BartConfig(
            vocab_size=33, d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=32,
            pad_token_id=1, decoder_start_token_id=2,
        ))
        with patch.object(BartTokenizer, "from_pretrained", return_value=Tokenizer()), \
                patch.object(BartForConditionalGeneration, "from_pretrained", return_value=model):
            self.scorer = BARTScorer(device="cpu", max_length=12)
        self.srcs = ["short", "", "a longer source"]
        self.tgts = [["a", "bb"], ["ccc", ""], ["d", "a longer reference"]]

    @torch.no_grad()
    def reference(self, texts):
        src = self.scorer.tokenizer(self.srcs, max_length=12)
        tgt = self.scorer.tokenizer(texts, max_length=12)
        labels = tgt["input_ids"]
        logits = self.scorer.model(**src, labels=labels).logits
        scores = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        mask = tgt["attention_mask"]
        return ((scores * mask).sum(1) / mask.sum(1)).tolist()

    def test_multi_reference(self):
        expected = [self.reference(refs) for refs in zip(*self.tgts)]
        for agg, reduce in [("max", np.max), ("mean", np.mean)]:
            calls = []
            handle = self.scorer.model.get_encoder().register_forward_hook(lambda *args: calls.append(1))
            try:
                actual = self.scorer.multi_ref_score(self.srcs, self.tgts, agg, batch_size=2)
            finally:
                handle.remove()
            np.testing.assert_allclose(actual, reduce(expected, axis=0), atol=1e-5)
            self.assertEqual(len(calls), 2)

    def test_single_reference(self):
        refs = [row[0] for row in self.tgts]
        actual = self.scorer.score(self.srcs, refs, batch_size=2)
        np.testing.assert_allclose(actual, self.reference(refs), atol=1e-5)

    def test_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            self.scorer.score(["x"], ["a", "b"], batch_size=1)

    def test_no_reference_or_unequal_counts(self):
        self.assertEqual(self.scorer.multi_ref_score([], []), [])
        for refs in ([[], []], [["a"], ["b", "c"]]):
            with self.assertRaises(ValueError):
                self.scorer.multi_ref_score(["x", "y"], refs)

    def test_runtime_errors_reach_the_caller(self):
        with patch.object(self.scorer.model, "forward", side_effect=RuntimeError("decoder failed")):
            with self.assertRaisesRegex(RuntimeError, "decoder failed"):
                self.scorer.score(["x"], ["a"])
