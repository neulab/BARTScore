# %%
import torch
import torch.nn as nn
from transformers import BartTokenizer, BartForConditionalGeneration
from typing import List
import numpy as np


class BARTScorer:
    def __init__(self, device='cuda:0', max_length=1024, checkpoint='facebook/bart-large-cnn'):
        # Set up model
        self.device = device
        self.max_length = max_length
        self.tokenizer = BartTokenizer.from_pretrained(checkpoint)
        self.model = BartForConditionalGeneration.from_pretrained(checkpoint)
        self.model.eval()
        self.model.to(device)

        # Set up loss
        self.loss_fct = nn.NLLLoss(reduction='none', ignore_index=self.model.config.pad_token_id)
        self.lsm = nn.LogSoftmax(dim=1)

    def load(self, path=None):
        """ Load model from paraphrase finetuning """
        if path is None:
            path = 'models/bart.pth'
        self.model.load_state_dict(torch.load(path, map_location=self.device))

    def _tokenize(self, texts):
        encoded = self.tokenizer(
            texts, max_length=self.max_length, truncation=True,
            padding=True, return_tensors='pt'
        )
        return encoded['input_ids'].to(self.device), encoded['attention_mask'].to(self.device)

    def _score_targets(self, encoder_outputs, src_mask, texts):
        tgt_tokens, tgt_mask = self._tokenize(texts)
        # Match BART's label shift without computing the reduced training loss.
        decoder_ids = self.model.prepare_decoder_input_ids_from_labels(labels=tgt_tokens)
        output = self.model(
            encoder_outputs=encoder_outputs,
            attention_mask=src_mask,
            decoder_input_ids=decoder_ids,
            use_cache=False
        )
        logits = output.logits.reshape(-1, self.model.config.vocab_size)
        loss = self.loss_fct(self.lsm(logits), tgt_tokens.reshape(-1))
        scores = -loss.view_as(tgt_tokens).sum(dim=1) / tgt_mask.sum(dim=1)
        return scores.tolist()

    @torch.no_grad()
    def _score_references(self, srcs, references, batch_size):
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if any(len(column) != len(srcs) for column in references):
            raise ValueError("Each source must have a corresponding target.")

        scores = [[] for _ in references]
        for start in range(0, len(srcs), batch_size):
            batch = slice(start, start + batch_size)
            src_tokens, src_mask = self._tokenize(srcs[batch])
            # Only keep the current source batch while scoring its references.
            encoded = self.model.get_encoder()(input_ids=src_tokens, attention_mask=src_mask)
            for row, column in zip(scores, references):
                row.extend(self._score_targets(encoded, src_mask, list(column[batch])))
        return scores

    def score(self, srcs, tgts, batch_size=4):
        """Score a batch of source-target pairs."""
        return self._score_references(srcs, [tgts], batch_size)[0]

    def multi_ref_score(self, srcs, tgts: List[List[str]], agg="mean", batch_size=4):
        if len(srcs) != len(tgts):
            raise ValueError("Each source must have a corresponding target.")
        if len(tgts) == 0:
            return []
        if len(tgts[0]) == 0 or any(len(row) != len(tgts[0]) for row in tgts):
            raise ValueError("Each source must have the same positive number of references.")

        score_matrix = self._score_references(srcs, list(zip(*tgts)), batch_size)
        if agg == "mean":
            score_list = np.mean(score_matrix, axis=0)
        elif agg == "max":
            score_list = np.max(score_matrix, axis=0)
        else:
            raise NotImplementedError
        return list(score_list)

    def test(self, batch_size=3):
        """ Test """
        src_list = [
            'This is a very good idea. Although simple, but very insightful.',
            'Can I take a look?',
            'Do not trust him, he is a liar.'
        ]

        tgt_list = [
            "That's stupid.",
            "What's the problem?",
            'He is trustworthy.'
        ]

        print(self.score(src_list, tgt_list, batch_size))

