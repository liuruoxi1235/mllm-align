"""Pure logit/loss math: sentence and completion log-probabilities, NTP loss, grad-norm utility.
Independent of any training-loop control flow — every function here takes a model and tensors,
runs (at most) one forward pass, and returns a scalar/tensor with no side effects."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_sentence_logprob(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> float:
    """Like compute_sentence_logprob_and_logits but discards logits immediately.

    Avoids keeping the 2 GiB logits tensor alive when logging is not needed.
    """
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        token_losses = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            input_ids[:, 1:].to(logits.device).reshape(-1),
            reduction='none',
        ).view(input_ids.size(0), -1)
        mask = attention_mask[:, 1:].to(logits.device).float()
        avg_log_prob = (-(token_losses * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)).mean().item()
    return avg_log_prob


def compute_completion_logprob(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    length_normalize: bool = True,
) -> torch.Tensor:
    """Length-normalized mean log p(completion | prompt).

    Uses logits already produced by a forward pass (no extra model call needed).
    Returns a [batch] tensor. Caller is responsible for no_grad context.

    Args:
        logits:          [B, T, V] — raw model logits.
        input_ids:       [B, T]    — token ids (prompt + completion + padding).
        completion_mask: [B, T]    — 1 for completion token positions, 0 elsewhere.
        length_normalize: divide summed log-prob by number of completion tokens.
    """
    shift_logits = logits[:, :-1].contiguous()        # [B, T-1, V]
    shift_labels = input_ids[:, 1:].to(shift_logits.device).contiguous()      # [B, T-1]
    comp_mask    = completion_mask[:, 1:].to(shift_logits.device).float()     # [B, T-1]
    nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction='none',
    ).view(shift_labels.shape)                         # [B, T-1]
    lp = -(nll * comp_mask).sum(-1)                   # [B]
    if length_normalize:
        lp = lp / comp_mask.sum(-1).clamp(min=1)
    return lp


def compute_sentence_logprob_and_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor
) -> Tuple[float, torch.Tensor]:
    """
    Compute average log probability of a sentence (normalized by length) and return logits.

    Args:
        model: Language model
        input_ids: [batch, seq_len]
        attention_mask: [batch, seq_len]

    Returns:
        Tuple of (average log probability per token, logits tensor [batch, seq_len, vocab_size])
    """
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        mask = attention_mask[:, 1:].to(logits.device).float()
        # F.cross_entropy(reduction='none') avoids materialising the full log_probs
        # tensor (a 2 GiB F.log_softmax output that was previously kept alive here).
        token_losses = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            input_ids[:, 1:].to(logits.device).reshape(-1),
            reduction='none',
        ).view(input_ids.size(0), -1)  # [batch, seq-1]
        avg_log_prob = (-(token_losses * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)).mean().item()
    return avg_log_prob, logits


def compute_ntp_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute cross-entropy NTP loss on input text WITH gradients.

    Unlike compute_sentence_logprob_and_logits (which uses no_grad), this
    retains the computation graph so gradients flow back to trainable layers.

    Args:
        model: Language model
        input_ids: [batch, seq_len]
        attention_mask: [batch, seq_len]
        completion_mask: [batch, seq_len], optional. When provided (prompt_completion_format
            mode), the loss is masked to completion positions only — force-decode and score
            only the completion span, never the prompt. When None (no prompt/completion
            split in the data), behavior is unchanged: the whole non-padding sequence counts.

    Returns:
        Scalar loss tensor (not detached) - average cross-entropy per valid token
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits  # [batch, seq_len, vocab_size]

    # Shift for next-token prediction
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].to(shift_logits.device).contiguous()
    if completion_mask is not None:
        shift_mask = (attention_mask[:, 1:].to(shift_logits.device)
                      * completion_mask[:, 1:].to(shift_logits.device)).contiguous().float()
    else:
        shift_mask = attention_mask[:, 1:].to(shift_logits.device).contiguous().float()
    # Free the full logits tensor before the cross-entropy call.
    # shift_logits is a separate contiguous copy, so the graph is preserved
    # through shift_logits.grad_fn; logits.data (~2 GiB) is no longer needed.
    del logits, outputs

    # Per-token cross-entropy (unreduced)
    loss_per_token = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction='none'
    ).view(shift_labels.shape)

    # Mask padding tokens (and, if given, non-completion tokens), average over valid tokens
    loss = (loss_per_token * shift_mask).sum() / shift_mask.sum().clamp(min=1)
    return loss


def compute_param_grad_norm(module: nn.Module) -> float:
    """
    Compute L2 norm of gradients across all parameters of a module.

    Args:
        module: PyTorch module (e.g., a single transformer layer)

    Returns:
        Total L2 gradient norm (float)
    """
    total_norm_sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total_norm_sq += p.grad.data.norm(2).item() ** 2
    return total_norm_sq ** 0.5
