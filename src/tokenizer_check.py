"""
tokenizer_check.py

Validates that bracket characters encode to exactly one token each in the
GPT-NeoX tokenizer used by Pythia models.

This is a prerequisite check for bracket-matching experiments: if any bracket
character were merged by BPE into a multi-character token, or if bracket
sequences were merged together, synthetic Dyck prefixes would not tokenize as
intended and the experimental design would need adjustment.

Checks performed:
  1. Each individual bracket (, ), [, ], {, } encodes to exactly one token.
  2. Bracket sequences (e.g. `([{}])`) tokenize as individual characters without
     BPE merging across bracket boundaries.
  3. Token IDs are documented for reference in downstream scripts.
  4. BOS token behavior is documented (add_special_tokens=True vs False).
  5. If any merging is detected, a fallback strategy is recommended.
"""

from transformers import AutoTokenizer

MODEL_NAME = "EleutherAI/pythia-14m"

INDIVIDUAL_BRACKETS = ["(", ")", "[", "]", "{", "}"]

BRACKET_SEQUENCES = [
    "()",
    "[]",
    "{}",
    "([])",
    "([{}])",
    "{[()]}",
    "((()))",
    "((([])))",
]


def check_individual_brackets(tokenizer):
    """
    Verify that each bracket character encodes to exactly one token.

    Returns a dict mapping bracket -> token_id (or None if it fails).
    Prints results and returns (passed: bool, bracket_token_ids: dict).
    """
    print("=" * 60)
    print("CHECK 1: Individual bracket token counts (add_special_tokens=False)")
    print("=" * 60)

    bracket_token_ids = {}
    all_passed = True

    for bracket in INDIVIDUAL_BRACKETS:
        ids = tokenizer.encode(bracket, add_special_tokens=False)
        token_count = len(ids)
        token_strings = [tokenizer.decode([tid]) for tid in ids]
        status = "OK" if token_count == 1 else "FAIL — merged or split"
        if token_count != 1:
            all_passed = False

        token_id = ids[0] if token_count == 1 else None
        bracket_token_ids[bracket] = token_id

        print(
            f"  {bracket!r:4s}  ->  token_ids={ids}  "
            f"decoded={token_strings}  count={token_count}  [{status}]"
        )

    print()
    return all_passed, bracket_token_ids


def check_bracket_sequences(tokenizer, bracket_token_ids):
    """
    Verify that bracket sequences tokenize as individual bracket characters
    without BPE merging across bracket boundaries.

    Returns True if all sequences pass.
    """
    print("=" * 60)
    print("CHECK 2: Bracket sequence tokenization (add_special_tokens=False)")
    print("=" * 60)

    all_passed = True

    for seq in BRACKET_SEQUENCES:
        ids = tokenizer.encode(seq, add_special_tokens=False)
        expected_len = len(seq)  # each char should be one token
        token_strings = [tokenizer.decode([tid]) for tid in ids]

        # Verify each token maps back to the expected single bracket character
        chars_match = all(
            tokenizer.decode([ids[i]]) == seq[i] for i in range(len(ids))
        ) if len(ids) == expected_len else False

        if len(ids) == expected_len and chars_match:
            status = "OK"
        else:
            status = "FAIL — merging detected"
            all_passed = False

        print(
            f"  {seq!r:12s}  ->  token_ids={ids}"
        )
        print(
            f"  {'':12s}     decoded={token_strings}  "
            f"expected_len={expected_len}  actual_len={len(ids)}  [{status}]"
        )

    print()
    return all_passed


def check_bos_behavior(tokenizer, bracket_token_ids):
    """
    Document BOS token behavior when add_special_tokens=True.

    The GPT-NeoX tokenizer has a BOS token. When add_special_tokens=True,
    it is prepended to the sequence. This check documents the BOS token ID
    and shows that encoding with BOS shifts token positions by one.
    """
    print("=" * 60)
    print("CHECK 3: BOS token behavior (add_special_tokens=True)")
    print("=" * 60)

    bos_token_id = tokenizer.bos_token_id
    bos_token_str = tokenizer.decode([bos_token_id]) if bos_token_id is not None else None
    print(f"  bos_token_id : {bos_token_id}")
    print(f"  bos_token    : {bos_token_str!r}")
    print()

    example_seq = "([{}])"
    ids_no_bos = tokenizer.encode(example_seq, add_special_tokens=False)
    ids_with_bos = tokenizer.encode(example_seq, add_special_tokens=True)

    print(f"  Sequence: {example_seq!r}")
    print(f"  add_special_tokens=False -> {ids_no_bos}")
    print(f"  add_special_tokens=True  -> {ids_with_bos}")

    if bos_token_id is not None and len(ids_with_bos) == len(ids_no_bos) + 1:
        print(f"  BOS token ({bos_token_id}) is prepended; bracket token positions shift by +1.")
    elif bos_token_id is None:
        print("  No BOS token configured for this tokenizer.")
    else:
        print("  WARNING: Unexpected BOS behavior — manual inspection recommended.")

    print()
    print(
        "  NOTE: For bracket experiments, use add_special_tokens=False when\n"
        "  constructing bracket-only prefixes so token indices align with\n"
        "  character positions. When running full model forward passes that\n"
        "  require a BOS token, prepend it explicitly and account for the\n"
        "  offset in hidden-state extraction."
    )
    print()


def recommend_fallback(bracket_token_ids):
    """
    If any brackets failed to encode as single tokens, print a recommended
    fallback strategy.
    """
    print("=" * 60)
    print("FALLBACK STRATEGY (if merging is detected)")
    print("=" * 60)
    print(
        "  If bracket characters merge into multi-token units, insert a\n"
        "  space between every bracket:\n"
        "\n"
        "    original : '([{}])'\n"
        "    fallback : '( [ { } ] )'\n"
        "\n"
        "  With space-separated brackets, each character is tokenized\n"
        "  independently because the GPT-NeoX tokenizer treats the leading\n"
        "  space as part of the word boundary, preventing BPE merges across\n"
        "  bracket characters.\n"
        "\n"
        "  Re-run this script after applying the fallback to confirm that\n"
        "  each bracket still encodes to exactly one token in that context.\n"
        "\n"
        "  Note: If you use space-separated sequences, update the parser\n"
        "  logic to skip whitespace tokens when computing the bracket stack."
    )
    print()


def summarize(individual_passed, sequence_passed, bracket_token_ids):
    """Print a final summary and the canonical token-ID reference table."""
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    if individual_passed and sequence_passed:
        print("  All checks PASSED.")
        print("  Brackets tokenize as individual single tokens in GPT-NeoX.")
        print("  No BPE merging across bracket boundaries detected.")
        print("  Bracket-matching experiments can proceed with character-level")
        print("  token alignment.")
    else:
        if not individual_passed:
            print("  FAILED: One or more bracket characters do not encode to a single token.")
        if not sequence_passed:
            print("  FAILED: One or more bracket sequences show BPE merging.")
        print("  See FALLBACK STRATEGY above before proceeding with experiments.")

    print()
    print("  Bracket token ID reference (add_special_tokens=False):")
    for bracket, tid in bracket_token_ids.items():
        print(f"    {bracket!r} -> token_id={tid}")
    print()


def main():
    print(f"Loading tokenizer for {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"Tokenizer class : {type(tokenizer).__name__}")
    print(f"Vocab size      : {tokenizer.vocab_size}")
    print()

    individual_passed, bracket_token_ids = check_individual_brackets(tokenizer)
    sequence_passed = check_bracket_sequences(tokenizer, bracket_token_ids)
    check_bos_behavior(tokenizer, bracket_token_ids)
    recommend_fallback(bracket_token_ids)
    summarize(individual_passed, sequence_passed, bracket_token_ids)


if __name__ == "__main__":
    main()
