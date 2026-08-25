"""Hook-based and hand-rolled per-layer hidden-state extraction from the underlying HF model."""

import logging
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from .model_utils import _get_text_model, _resolve_pipeline_devices


class HiddenStateExtractor:
    """
    Utility to extract hidden states from specific transformer layers using hooks.
    """

    def __init__(self, model: nn.Module, layer_indices: Optional[List[int]] = None,
                 compute_device: Optional[torch.device] = None):
        """
        Args:
            model: Transformer model
            layer_indices: List of layer indices to extract (None = all layers)
            compute_device: device to normalize captured hidden states to (needed when the
                model's layers are split across multiple GPUs via device_map — different
                layers otherwise produce hidden states on different devices). Defaults to
                the model's own device when not given (matches today's single-device
                behavior).
        """
        self.model = model
        self._text_model = _get_text_model(model)
        self.layer_indices = layer_indices
        self.activations = {}
        self.hooks = []
        self.compute_device = (
            compute_device if compute_device is not None
            else _resolve_pipeline_devices(model)[1]
        )

    def register_hooks(self):
        """Register forward hooks to capture layer outputs."""
        # Determine which layers to hook
        if self.layer_indices is None:
            # Hook all layers
            num_layers = len(self._text_model.layers)
            self.layer_indices = list(range(num_layers))

        for idx in self.layer_indices:
            layer = self._text_model.layers[idx]

            def hook_fn(layer_idx):
                def fn(module, input, output):
                    # output is tuple: (hidden_states, ...)
                    # Store a clone to avoid gradient issues
                    hidden = output[0] if isinstance(output, tuple) else output
                    # Debug: print shape on first capture
                    if layer_idx not in self.activations:
                        logging.getLogger(__name__).debug(
                            f"[HOOK DEBUG] Layer {layer_idx} output type: {type(output)}, hidden shape: {hidden.shape}")
                    # .to() already copies whenever compute_device differs from the source
                    # (multi-GPU device_map); on single-GPU it's a no-op, so an extra
                    # .clone() here just duplicates a full [batch,seq,hidden_dim] tensor for
                    # no reason (nothing mutates the hook output afterward).
                    self.activations[layer_idx] = hidden.to(self.compute_device)
                return fn

            hook = layer.register_forward_hook(hook_fn(idx))
            self.hooks.append(hook)

    def extract(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_outputs: bool = False):
        """
        Extract hidden states for registered layers.

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            return_outputs: If True, also return the model outputs (with logits)

        Returns:
            If return_outputs=False: List of [batch, seq_len, hidden_dim] tensors, one per layer
            If return_outputs=True: Tuple of (hidden_states_list, model_outputs)
        """
        # Clear previous activations
        self.activations.clear()

        # Forward pass (hooks will capture activations)
        with torch.set_grad_enabled(torch.is_grad_enabled()):
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

        # Return activations in order
        hidden_states = [self.activations[idx] for idx in self.layer_indices]

        if return_outputs:
            return hidden_states, outputs
        else:
            return hidden_states

    def clear(self):
        """Remove all hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.activations.clear()



def _mean_pool_excl_bos(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token hidden states, excluding BOS (position 0) and padding.

    hidden: [batch, seq, hidden_dim]
    mask:   [batch, seq]  (1 = real token, 0 = padding)
    returns [batch, hidden_dim] float32
    """
    mask = mask.to(hidden.device)
    m = mask.clone().float()
    m[:, 0] = 0.0                             # drop BOS
    count = m.sum(1, keepdim=True).clamp(min=1)
    return (hidden.float() * m.unsqueeze(-1)).sum(1) / count


def extract_hidden_states_with_local_gradients(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    trainable_layers: List[int],
    compute_device: Optional[torch.device] = None,
    keep_layers: Optional[Iterable[int]] = None,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Single forward pass that prepares hidden states for TRUE LOCAL LEARNING.

    Key insight: For trainable layers, we detach the INPUT (breaking gradient chain
    to previous layers) but keep gradients enabled for the OUTPUT (allowing gradient
    to flow to this layer's parameters).

    For trainable layers: outputs retain gradients, inputs are detached (local learning!)
    For non-trainable layers: everything is detached

    Args:
        model: Transformer model
        input_ids: [batch, seq_len]
        attention_mask: [batch, seq_len]
        trainable_layers: List of layer indices to train locally
        compute_device: device to normalize returned dict values to (needed when the
            model's layers are split across GPUs via device_map — each layer's raw output
            otherwise stays on that layer's own device). The layer-to-layer chain variable
            is NOT touched here — each layer's own hook/dispatch handles that relocation.
            Defaults to the model's own device when not given.
        keep_layers: restricts which NON-TRAINABLE layers' outputs get stored in the
            returned all_hiddens dict (trainable layers are always stored — free, since
            they share underlying storage with trainable_outputs, not an extra copy).
            Every layer's forward pass still runs regardless (required for the sequential
            chain), but layers outside this set have their output discarded immediately
            instead of retained — avoids holding a [batch, seq_len, hidden_dim] tensor for
            every one of the model's (often 28-32) layers when the caller only needs a
            handful (e.g. single-layer RM mode needs exactly 1). None (default) keeps all
            layers, matching the original behavior.

    Returns:
        trainable_outputs: {layer_idx: output_with_grad} - gradient flows to layer params only
        all_hiddens: {layer_idx: detached_hidden} - kept layer outputs (detached, for reference)
    """
    trainable_outputs = {}
    all_hiddens = {}
    keep_set = set(keep_layers) if keep_layers is not None else None

    tm = _get_text_model(model)
    if compute_device is None:
        compute_device = _resolve_pipeline_devices(model)[1]

    # Start with embeddings
    x = tm.embed_tokens(input_ids)

    # Compute position embeddings and prepare attention masks (required for Gemma3)
    # These are computed once and passed to all layers
    batch_size, seq_len = input_ids.shape
    position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

    # Determine model type and compute appropriate position embeddings
    # Gemma3: has both rotary_emb AND rotary_emb_local, uses preprocessed attention masks
    # Llama: has only rotary_emb, uses position_embeddings tuple (cos, sin)
    is_gemma3 = hasattr(tm, 'rotary_emb') and hasattr(tm, 'rotary_emb_local')
    is_llama = hasattr(tm, 'rotary_emb') and not hasattr(tm, 'rotary_emb_local')

    # Initialize variables
    position_embeddings_global = None
    position_embeddings_local = None
    position_embeddings_llama = None  # For Llama: tuple of (cos, sin)
    llama_attention_mask = None  # For Llama: 4D float causal+padding mask
    causal_mask_mapping = None
    cache_position = None

    if is_gemma3:
        position_embeddings_global = tm.rotary_emb(x, position_ids)
        position_embeddings_local = tm.rotary_emb_local(x, position_ids)

        # Preprocess attention masks using Gemma3's utilities
        # This converts the raw 2D mask into 4D float masks for both attention types
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        # cache_position is required by the masking utilities - it's a 1D tensor of position indices
        cache_position = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)

        mask_kwargs = {
            "config": getattr(model.config, 'text_config', model.config),
            "input_embeds": x,
            "attention_mask": attention_mask,
            "cache_position": cache_position,  # Required for mask creation
            "past_key_values": None,
            "position_ids": position_ids,
        }

        # Create preprocessed mask mapping for both attention types
        # The masks need to be float type for SDPA attention
        full_mask = create_causal_mask(**mask_kwargs)
        sliding_mask = create_sliding_window_causal_mask(**mask_kwargs)

        # Convert masks to float dtype matching the model's dtype if they are not already
        if full_mask is not None and full_mask.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.bool):
            full_mask = full_mask.to(dtype=x.dtype)
        if sliding_mask is not None and sliding_mask.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.bool):
            sliding_mask = sliding_mask.to(dtype=x.dtype)

        causal_mask_mapping = {
            "full_attention": full_mask,
            "sliding_attention": sliding_mask,
        }
    elif is_llama:
        # Llama needs position_embeddings computed from rotary_emb
        # Returns tuple of (cos, sin) tensors
        position_embeddings_llama = tm.rotary_emb(x, position_ids)

        # Llama also needs the attention mask converted to 4D causal mask format
        # The raw attention_mask is [batch, seq_len] with 1=valid, 0=padding
        # SDPA expects a float mask where 0=attend, large_negative=mask
        # Use a large negative number (not -inf) to avoid nan from softmax overflow
        MASK_VALUE = -1e9  # Large enough to zero out attention, small enough to avoid overflow

        # Create causal mask: [1, 1, seq_len, seq_len]
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), MASK_VALUE, device=input_ids.device, dtype=x.dtype),
            diagonal=1
        )
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]

        # Apply padding mask: expand [batch, seq_len] to [batch, 1, 1, seq_len]
        # Where attention_mask is 0, we want large negative (don't attend to padding)
        padding_mask = attention_mask.unsqueeze(1).unsqueeze(2).to(dtype=x.dtype)  # [batch, 1, 1, seq_len]
        padding_mask = (1.0 - padding_mask) * MASK_VALUE

        # Combine causal and padding masks
        # Values: 0 for attend, negative for mask. Adding two negatives is fine with -1e9
        llama_attention_mask = causal_mask + padding_mask  # Broadcasting: [batch, 1, seq_len, seq_len]

    # Forward through all layers
    for i, layer in enumerate(tm.layers):
        if i in trainable_layers:
            # === TRAINABLE LAYER (Local Learning) ===
            # Detach input: gradient STOPS here (won't flow to previous layers)
            x_in = x.detach()

            # Forward through this layer WITH gradients enabled for this layer's parameters
            if is_gemma3:
                # Gemma3 requires position embeddings and preprocessed masks to be passed explicitly
                layer_mask = causal_mask_mapping[layer.attention_type]
                layer_output = layer(
                    x_in,
                    position_embeddings_global=position_embeddings_global,
                    position_embeddings_local=position_embeddings_local,
                    attention_mask=layer_mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                )
            elif is_llama:
                # Llama needs position_embeddings (cos, sin tuple) and 4D float attention mask
                layer_output = layer(
                    x_in,
                    attention_mask=llama_attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings_llama,
                )
            else:
                # Generic fallback for other models
                layer_output = layer(x_in, attention_mask=attention_mask, position_ids=position_ids)

            # Handle tuple output (hidden_states, attention_weights, ...)
            if isinstance(layer_output, tuple):
                x_out = layer_output[0]
            else:
                x_out = layer_output

            # Store output WITH gradient connection to THIS layer's parameters ONLY
            # When we call loss.backward() on this output:
            #   - Gradients flow to layer.parameters() ✓
            #   - Gradients DON'T flow to previous layers ✗ (input was detached)
            # Normalized to compute_device (differentiable — gradient still flows through
            # the cross-device copy back to this layer's parameters).
            trainable_outputs[i] = x_out.to(compute_device)

            # Store detached version for all_hiddens and next layer
            all_hiddens[i] = x_out.detach().to(compute_device)

            # Continue with the UN-normalized detached version — the next layer's own
            # dispatch hook relocates it to wherever that layer actually lives.
            x = x_out.detach()

        else:
            # === NON-TRAINABLE LAYER ===
            with torch.no_grad():
                if is_gemma3:
                    # Gemma3 requires position embeddings and preprocessed masks to be passed explicitly
                    layer_mask = causal_mask_mapping[layer.attention_type]
                    layer_output = layer(
                        x,
                        position_embeddings_global=position_embeddings_global,
                        position_embeddings_local=position_embeddings_local,
                        attention_mask=layer_mask,
                        position_ids=position_ids,
                        cache_position=cache_position,
                    )
                elif is_llama:
                    # Llama needs position_embeddings (cos, sin tuple) and 4D float attention mask
                    layer_output = layer(
                        x,
                        attention_mask=llama_attention_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings_llama,
                    )
                else:
                    # Generic fallback for other models
                    layer_output = layer(x, attention_mask=attention_mask, position_ids=position_ids)

                if isinstance(layer_output, tuple):
                    x_out = layer_output[0]
                else:
                    x_out = layer_output

                if keep_set is None or i in keep_set:
                    all_hiddens[i] = x_out.to(compute_device)
                x = x_out

    return trainable_outputs, all_hiddens
