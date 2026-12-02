from transformers import GPT2LMHeadModel, GPT2Config
from torch.nn import functional as F
from torch.distributions import Categorical
from gqe_cudaq.models.policy import Policy
import torch


class SmallConfig(GPT2Config):
    def __init__(self, **kwargs):
        super().__init__(n_layer=6, n_head=6, **kwargs)


class GPT2Model(GPT2LMHeadModel, Policy):
    def __init__(self, small, repetition_penalty, vocab_size):
        gpt2cfg = GPT2Config(vocab_size=vocab_size)
        if small:
            gpt2cfg = SmallConfig(vocab_size=vocab_size)
        self.repetition_penalty = repetition_penalty
        super().__init__(gpt2cfg)

    def log_prob(self, indices, temperature):
        logits_base = self(indices)
        indices = indices[:, 1:]
        log_probs = F.log_softmax(-temperature * logits_base.logits, dim=-1)
        return torch.gather(log_probs, 2, indices.unsqueeze(-1)).squeeze(-1)

    def act(self, state, temperature):
        logits_base = self(state["idx"])
        logits = logits_base.logits[:, -1, :]
        if self.repetition_penalty > 1.0:
            logits = self._apply_repetition_penalty(
                logits, state["idx"], repetition_penalty=self.repetition_penalty
            )
        probs = Categorical(logits=-temperature * logits)
        next_token = probs.sample()
        return next_token

    def _apply_repetition_penalty(self, logits, input_ids, repetition_penalty):
        gathered = torch.gather(logits, 1, input_ids)
        updated = torch.where(
            gathered < 0, gathered / repetition_penalty, gathered * repetition_penalty
        )
        logits = logits.scatter(1, input_ids, updated)
        return logits
