"""
model_utils.py

Utilities for loading Pythia models, running batched inference, and extracting
hidden states and bracket-token logits.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(
    model_name: str = "EleutherAI/pythia-14m",
    revision: str | None = None,
) -> tuple:
    """Load a Pythia model and its tokenizer from HuggingFace.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier, e.g. ``"EleutherAI/pythia-14m"``.
    revision:
        Optional revision string for a specific training checkpoint,
        e.g. ``"step1000"``. Passed directly to ``from_pretrained``.

    Returns
    -------
    tuple
        ``(model, tokenizer)`` where ``model`` is in eval mode on CPU.
    """
    kwargs: dict = {}
    if revision is not None:
        kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Bracket token IDs
# ---------------------------------------------------------------------------

BRACKET_CHARS: list[str] = ["(", ")", "[", "]", "{", "}"]


def format_bracket_prefix(prefix: str) -> str:
    """Convert a compact bracket prefix to space-separated format for tokenization.

    GPT-NeoX BPE merges adjacent brackets (e.g. ``()`` → single token).
    Space-separating prevents this, giving one token per bracket.

    Example: ``"([{"`` → ``"( [ {"``
    """
    return " ".join(prefix)


def get_bracket_token_ids(tokenizer, spaced: bool = True) -> dict[str, int]:
    """Return a mapping from each bracket character to its token ID.

    Parameters
    ----------
    tokenizer:
        A HuggingFace tokenizer for the model of interest.
    spaced:
        If True (default), return token IDs for space-prefixed brackets
        (e.g. `` [``) which are the tokens predicted when using
        space-separated bracket sequences. The first bracket in a
        sequence uses the bare ID, but next-token predictions are
        always space-prefixed.

    Returns
    -------
    dict
        ``{'(': <id>, ')': <id>, '[': <id>, ']': <id>, '{': <id>, '}': <id>}``
    """
    bracket_ids: dict[str, int] = {}
    for char in BRACKET_CHARS:
        text = (" " + char) if spaced else char
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"Bracket {'(space+char)' if spaced else 'character'} "
                f"{text!r} encodes to {len(ids)} tokens "
                f"(expected exactly 1): {ids}"
            )
        bracket_ids[char] = ids[0]
    return bracket_ids


# ---------------------------------------------------------------------------
# Batched inference
# ---------------------------------------------------------------------------

def run_inference(
    model,
    tokenizer,
    prefixes: list[str],
    batch_size: int = 8,
) -> dict:
    """Run batched forward passes through the model and collect per-sample outputs.

    Hidden states and logits are extracted at the last *non-padding* position
    for each sample.

    Parameters
    ----------
    model:
        A HuggingFace causal-LM model in eval mode.
    tokenizer:
        Corresponding tokenizer.
    prefixes:
        List of string prefixes to run through the model.
    batch_size:
        Number of samples to process at once.

    Returns
    -------
    dict with keys:

    ``'logits'``
        ``torch.Tensor`` of shape ``(N, vocab_size)`` — logits at the last
        non-padding position for each sample.
    ``'hidden_states'``
        ``dict[int, torch.Tensor]`` mapping layer index (0 = embedding layer,
        1 … L = transformer layers) to a tensor of shape ``(N, hidden_size)``
        containing hidden states at the last non-padding position.
    """
    # Ensure pad token exists and use right-padding so that the real tokens
    # come first and we can reliably find the last non-padding position.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    all_logits: list[torch.Tensor] = []
    # layer_idx -> list of (N_batch, hidden_size) tensors
    all_hidden: dict[int, list[torch.Tensor]] = {}

    n_samples = len(prefixes)
    n_batches = (n_samples + batch_size - 1) // batch_size

    with torch.no_grad():
        for batch_idx in tqdm(range(n_batches), desc="Running inference"):
            batch_prefixes = prefixes[batch_idx * batch_size : (batch_idx + 1) * batch_size]

            encoding = tokenizer(
                batch_prefixes,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = encoding["input_ids"]          # (B, seq_len)
            attention_mask = encoding["attention_mask"]  # (B, seq_len)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

            # Index of the last non-padding token for each sample.
            # attention_mask.sum(dim=1) gives the number of real tokens;
            # subtract 1 for the 0-based index.
            last_positions = attention_mask.sum(dim=1) - 1  # (B,)
            batch_indices = torch.arange(input_ids.size(0))

            # Logits: outputs.logits has shape (B, seq_len, vocab_size)
            batch_logits = outputs.logits[batch_indices, last_positions, :]  # (B, vocab_size)
            all_logits.append(batch_logits)

            # Hidden states: tuple of (B, seq_len, hidden_size), one per layer
            # (including the embedding layer at index 0).
            for layer_idx, layer_hs in enumerate(outputs.hidden_states):
                hs_at_last = layer_hs[batch_indices, last_positions, :]  # (B, hidden_size)
                if layer_idx not in all_hidden:
                    all_hidden[layer_idx] = []
                all_hidden[layer_idx].append(hs_at_last)

    # Concatenate across batches
    logits_tensor = torch.cat(all_logits, dim=0)  # (N, vocab_size)
    hidden_states: dict[int, torch.Tensor] = {
        layer_idx: torch.cat(tensors, dim=0)  # (N, hidden_size)
        for layer_idx, tensors in all_hidden.items()
    }

    return {
        "logits": logits_tensor,
        "hidden_states": hidden_states,
    }


# ---------------------------------------------------------------------------
# Bracket logit extraction
# ---------------------------------------------------------------------------

def extract_bracket_logits(
    logits: torch.Tensor,
    bracket_token_ids: dict[str, int],
) -> dict:
    """Extract logits and probabilities for the six bracket tokens.

    Parameters
    ----------
    logits:
        Full-vocabulary logits, shape ``(N, vocab_size)``.
    bracket_token_ids:
        Mapping from bracket character to token ID, as returned by
        :func:`get_bracket_token_ids`.

    Returns
    -------
    dict with keys:

    ``'bracket_logits'``
        ``torch.Tensor`` of shape ``(N, 6)`` — raw logits for the six
        bracket tokens in the canonical order ``( ) [ ] { }``.
    ``'bracket_probs'``
        ``torch.Tensor`` of shape ``(N, 6)`` — softmax over the six
        bracket logits only.
    ``'token_order'``
        ``list[str]`` of bracket characters in the order used for the
        columns of ``bracket_logits`` and ``bracket_probs``.
    """
    token_order = BRACKET_CHARS  # canonical order: ( ) [ ] { }
    token_ids = [bracket_token_ids[ch] for ch in token_order]

    bracket_logits = logits[:, token_ids]  # (N, 6)
    bracket_probs = torch.softmax(bracket_logits, dim=-1)  # (N, 6)

    return {
        "bracket_logits": bracket_logits,
        "bracket_probs": bracket_probs,
        "token_order": token_order,
    }
