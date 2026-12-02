from abc import ABC, abstractmethod

import torch
from torch.nn import functional as F

class Loss(ABC):
    @abstractmethod
    def __call__(self, **kwargs) -> torch.Tensor:
        """Compute and return a scalar tensor."""

    def validate_context(self, context: dict) -> None:
        missing_keys = self.required_keys - set(context.keys())
        if missing_keys:
            raise ValueError(
                f"{self.__class__.__name__} requires context keys: {sorted(missing_keys)}, "
                f"but received: {sorted(context.keys())}"
            )


class ExpLogitMatchingLoss(Loss):
    """Original logit-matching loss:  ‖exp(-logits) - exp(-E)‖²."""
    def __init__(self, energy_offset: float):
        self.required_keys = {"gate_seqs", "energies"}
        self.energy_offset = float(energy_offset)
        self._mse = torch.nn.MSELoss()

    def __call__(self, gate_logits, context):
        self.validate_context(context)
        # logits_of_generated_gates = torch.gather(gate_logits, 2, context["gate_seqs"].unsqueeze(-1)).squeeze(-1)
        mean_l = gate_logits.mean(dim=1)
        return self._mse(torch.exp(mean_l), torch.exp(-(context["energies"] + self.energy_offset)))
    
class GroupRelativeLoss(Loss):
    def __init__(self, clip_ratio: float = 0.2):
        self.required_keys = {"gate_seqs", "energies", "old_log_probs"}
        self.clip_ratio = clip_ratio
        self.lowest_energy_id = None
    
    def __call__(self):
        pass

    def calc_advantage(self, energies):
        return (energies.mean() - energies) / (energies.std() + 1e-8)

    def calc_log_propability(self, gate_seqs, gate_logits, inverse_temperature):
        log_probs = torch.gather(
            F.log_softmax(-inverse_temperature * gate_logits, dim=-1),
            2,
            gate_seqs.unsqueeze(-1)
        ).squeeze(-1)
        return log_probs
    

class GRPOLoss(GroupRelativeLoss):
    """Generalized-RPO / clipped-PPO variant used in the original code."""
    def __init__(self, clip_ratio: float = 0.2):
        super().__init__(clip_ratio)

    def __call__(self, gate_logits, context):
        """
        Compute the loss for the given gate logits and context.
        Args:
            gate_logits (torch.Tensor): The logits for the generated gates. (batch, seq_len)
        """
        self.validate_context(context)
        current_log_probs = gate_logits

        # nagative log likelihood loss
        win_id = torch.argmin(context["energies"])
        log_prob_sum_win = torch.mean(current_log_probs[win_id])
        loss = -log_prob_sum_win

        # If all the generated circuits are identical, we use the inverse log probability as the loss.
        if torch.std(context["energies"]) == 0:
            return loss
        
        advantages = self.calc_advantage(context["energies"])
        old_log_probs = context["old_log_probs"]
        ratio = torch.exp(current_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1.-self.clip_ratio, 1.+self.clip_ratio)

        loss -= (clipped_ratio * advantages.unsqueeze(1)).mean()
        return loss


class GSPOLoss(GroupRelativeLoss):
    def __init__(self, clip_ratio: float = 0.2):
        super().__init__(clip_ratio)

    def __call__(self, gate_logits, context):
        self.validate_context(context)
        current_token_log_probs = gate_logits
        current_seq_log_probs = current_token_log_probs.sum(dim=1)

        # nagative log likelihood loss
        win_id = torch.argmin(context["energies"])
        log_prob_sum_win = torch.mean(current_token_log_probs[win_id])
        loss = -log_prob_sum_win

        # If all the generated circuits are identical, we use the inverse log probability as the loss.
        if torch.std(context["energies"]) == 0:
            return loss

        advantages = self.calc_advantage(context["energies"])
        seqence_length = context["gate_seqs"].shape[1]
        old_seq_log_probs = context["old_log_probs"].sum(dim=1)
        ratio = torch.exp((current_seq_log_probs - old_seq_log_probs) / seqence_length)
        clipped_ratio = torch.clamp(ratio, 1.-self.clip_ratio, 1.+self.clip_ratio)

        loss -= (clipped_ratio * advantages).mean()
        return loss


class CPOLoss(Loss):
    def __init__(self, beta: float = 0.1):
        self.required_keys = {"gate_seqs", "energies", "inverse_temperature", "current_epoch"}
        self.old_log_probs = None
        self.beta = beta

    def __call__(self, gate_logits, context):
        self.validate_context(context)
        win_id, win_energy, lose_ids, lose_energies = self._make_win_lose_pairs(context["energies"])

        total_loss = torch.tensor(0.0, device=gate_logits.device)
        # log_probs = F.log_softmax(-context["inverse_temperature"] * gate_logits, dim=-1)
        log_probs = gate_logits
        log_probs = torch.gather(log_probs, 2, context["gate_seqs"].unsqueeze(-1)).squeeze(-1)
        log_probs = torch.clamp(log_probs, min=-1e4)
        log_probs_sum_win = torch.mean(log_probs[win_id])
        log_probs_sum_lose = torch.mean(log_probs[lose_ids])

        if lose_ids.numel() > 0:
            _l = (log_probs_sum_win - win_energy) - (log_probs_sum_lose - lose_energies)
            arg = torch.clamp(-self.beta * _l, min=-10, max=10)
            dpo_loss = torch.mean(torch.log1p(torch.exp(arg)))
            total_loss += dpo_loss

        ## Negative log likelihood loss
        total_loss += -log_probs_sum_win

        return total_loss

    def _make_win_lose_pairs(self, energies):
        negative_energy = -energies
        win_id = torch.argmax(negative_energy)
        win_energy = negative_energy[win_id]

        mask_l = (negative_energy != win_energy)
        mask_l[win_id] = False
        lose_ids = torch.nonzero(mask_l).squeeze(-1)
        lose_energies = negative_energy[lose_ids]
        return win_id, win_energy, lose_ids, lose_energies
    

class CombinedLoss(Loss):
    """Linearly-weighted combination of an arbitrary list of losses."""
    def __init__(self, losses: list[tuple[Loss, float]]):
        assert len(losses) > 0, "Need at least one sub-loss"
        self._losses = losses
        self.required_keys = set()
        for loss, _ in losses:
            self.required_keys.update(loss.required_keys)

    def __call__(self, gate_logits, context) -> torch.Tensor:
        self.validate_context(context)
        
        total = 0.0
        for loss, weight in self._losses:
            total = total + weight * loss(gate_logits, context)
        return total