"""
exp2_disambiguation.py — Experiment 2: Count-vs-Matching Disambiguation

Tests whether Pythia models perform true stack-sensitive bracket matching or
rely on shallower depth/balance-counting heuristics.

The core diagnostic: construct pairs of prefixes that share the same nesting
depth but have different stack tops. A depth-only heuristic predicts the same
closer for both; genuine matching requires distinguishing them.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np

from src.dyck import (
    generate_disambiguation_pairs,
    compute_parser_states,
    BRACKET_PAIRS,
)
from src.model_utils import (
    load_model,
    get_bracket_token_ids,
    run_inference,
    extract_bracket_logits,
    format_bracket_prefix,
)
from src.plotting import plot_disambiguation_comparison, plot_disambiguation_by_depth


# ---------------------------------------------------------------------------
# Baseline constants
# ---------------------------------------------------------------------------

# With 3 bracket types, 3 possible closers, random choice of closer for each
# prefix is correct with prob 1/3. Both prefixes in a pair correct: (1/3)^2.
RANDOM_BASELINE_SCORE = (1.0 / 3.0) ** 2

# A depth-only model predicts the same closer for both prefixes (same depth),
# so it can get at most one of the two right and never both → score 0.
DEPTH_ONLY_BASELINE_SCORE = 0.0


# ---------------------------------------------------------------------------
# Pair generation helpers
# ---------------------------------------------------------------------------

def _build_manual_pairs() -> list[tuple[str, str]]:
    """Return handcrafted disambiguation pairs covering key structural cases."""
    return [
        # --- Depth 2: minimal pairs ---
        ("([", "[("),   # different outer, same length, depth 2
        ("([", "{("),
        ("[(", "{["),
        ("([", "({"),
        ("[{", "{["),
        ("({", "{("),
        # --- Depth 3 ---
        ("(([", "(({"  ),
        ("(([", "([(" ),
        ("(([", "([("),
        ("(({", "([{"),
        ("([[", "([{"),
        ("{([", "{(("),
        ("{([", "({("),
        ("[((" , "[({"),
        # --- Depth 4 ---
        ("((([", "(([{"),
        ("((([", "(([(" ),
        ("((({", "(({(" ),
        ("(([{", "([({"),
        ("[(((" , "[({("),
        ("{(([", "{([(" ),
        ("(({[", "([{("),
        # --- Depth 5 ---
        ("(((([", "((([{"),
        ("(((([", "(([((" ),
        ("((([[", "((([{"),
        ("(((({", "((({("),
        ("(((([", "(([({"),
    ]


def _build_pairs(n_pairs: int, seed: int) -> list[tuple[str, str]]:
    """Combine manual and programmatically-generated pairs, deduplicating."""
    # Verify and filter manual pairs
    valid_manual: list[tuple[str, str]] = []
    for a, b in _build_manual_pairs():
        sa = compute_parser_states(a)[-1]
        sb = compute_parser_states(b)[-1]
        if (
            sa.valid
            and sb.valid
            and sa.depth == sb.depth
            and sa.top_of_stack != sb.top_of_stack
        ):
            valid_manual.append((a, b))

    # Generate programmatic pairs (ask for more than needed to account for
    # overlap with manual set after dedup)
    generated = generate_disambiguation_pairs(n_pairs=n_pairs * 2, seed=seed)

    # Merge, deduplicate (order-insensitive)
    seen: set[frozenset[str]] = set()
    pairs: list[tuple[str, str]] = []

    def _add(a: str, b: str) -> None:
        key = frozenset({a, b})
        if key not in seen:
            seen.add(key)
            pairs.append((a, b))

    for a, b in valid_manual:
        _add(a, b)
    for a, b in generated:
        _add(a, b)

    return pairs[:n_pairs]


# ---------------------------------------------------------------------------
# Per-prefix inference helpers
# ---------------------------------------------------------------------------

def _top_closer_prediction(
    bracket_logits_row: "np.ndarray",
    token_order: list[str],
) -> str:
    """Return the closing bracket with the highest logit among the 3 closers."""
    closers = list(BRACKET_PAIRS.values())  # [")", "]", "}"]
    closer_indices = [token_order.index(c) for c in closers]
    best_idx = int(np.argmax(bracket_logits_row[closer_indices]))
    return closers[best_idx]


def _logit_margin(
    bracket_logits_row: "np.ndarray",
    token_order: list[str],
    correct_closer: str,
) -> float:
    """Correct-closer logit minus max incorrect-closer logit."""
    closers = list(BRACKET_PAIRS.values())
    correct_logit = float(bracket_logits_row[token_order.index(correct_closer)])
    incorrect_logits = [
        float(bracket_logits_row[token_order.index(c)])
        for c in closers
        if c != correct_closer
    ]
    return correct_logit - max(incorrect_logits)


# ---------------------------------------------------------------------------
# Core per-model evaluation
# ---------------------------------------------------------------------------

def _evaluate_model_on_pairs(
    model_name: str,
    pairs: list[tuple[str, str]],
) -> list[dict]:
    """Load model and evaluate every disambiguation pair.

    Returns a list of per-pair result dicts.
    """
    print(f"\n[exp2] Loading model: {model_name}")
    model, tokenizer = load_model(model_name)
    bracket_ids = get_bracket_token_ids(tokenizer)

    # Flatten pairs to a list of prefixes and remember the mapping
    # Space-separate brackets to prevent BPE merging
    prefixes_a = [format_bracket_prefix(a) for a, _ in pairs]
    prefixes_b = [format_bracket_prefix(b) for _, b in pairs]
    all_prefixes = prefixes_a + prefixes_b
    n = len(pairs)

    print(f"[exp2] Running inference on {len(all_prefixes)} prefixes ({n} pairs) ...")
    outputs = run_inference(model, tokenizer, all_prefixes, batch_size=16)
    br = extract_bracket_logits(outputs["logits"], bracket_ids)

    logits_np = br["bracket_logits"].cpu().numpy()   # (2*n, 6)
    token_order: list[str] = br["token_order"]

    records: list[dict] = []
    for i, (prefix_a, prefix_b) in enumerate(pairs):
        state_a = compute_parser_states(prefix_a)[-1]
        state_b = compute_parser_states(prefix_b)[-1]

        correct_a = state_a.correct_next_closer  # the ground-truth closer
        correct_b = state_b.correct_next_closer

        logits_a = logits_np[i]          # first-half indices → prefix_a
        logits_b = logits_np[n + i]      # second-half indices → prefix_b

        pred_a = _top_closer_prediction(logits_a, token_order)
        pred_b = _top_closer_prediction(logits_b, token_order)

        margin_a = _logit_margin(logits_a, token_order, correct_a) if correct_a else float("nan")
        margin_b = _logit_margin(logits_b, token_order, correct_b) if correct_b else float("nan")

        is_correct_a = pred_a == correct_a
        is_correct_b = pred_b == correct_b
        pair_correct = is_correct_a and is_correct_b

        records.append(
            {
                "model": model_name,
                "pair_idx": i,
                "prefix_a": prefix_a,
                "prefix_b": prefix_b,
                "depth": state_a.depth,  # same for both
                "correct_closer_a": correct_a,
                "correct_closer_b": correct_b,
                "pred_a": pred_a,
                "pred_b": pred_b,
                "correct_a": is_correct_a,
                "correct_b": is_correct_b,
                "pair_correct": pair_correct,
                "logit_margin_a": margin_a,
                "logit_margin_b": margin_b,
            }
        )

    return records


# ---------------------------------------------------------------------------
# Summary builders
# ---------------------------------------------------------------------------

def _build_summary(detail_df: pd.DataFrame) -> pd.DataFrame:
    """Build a per-model summary and append baseline rows."""
    rows: list[dict] = []

    for model, group in detail_df.groupby("model"):
        n = len(group)
        score = group["pair_correct"].mean()
        rows.append(
            {
                "model": model,
                "disambiguation_score": score,
                "n_pairs": n,
                "n_correct": int(group["pair_correct"].sum()),
            }
        )

    # Baseline rows (n_pairs = same as first model for reference)
    n_ref = detail_df["pair_idx"].nunique()
    rows.append(
        {
            "model": "random_baseline",
            "disambiguation_score": RANDOM_BASELINE_SCORE,
            "n_pairs": n_ref,
            "n_correct": int(RANDOM_BASELINE_SCORE * n_ref),
        }
    )
    rows.append(
        {
            "model": "depth_only_baseline",
            "disambiguation_score": DEPTH_ONLY_BASELINE_SCORE,
            "n_pairs": n_ref,
            "n_correct": 0,
        }
    )

    return pd.DataFrame(rows)


def _build_depth_breakdown(detail_df: pd.DataFrame) -> pd.DataFrame:
    """Disambiguation score per (model, depth)."""
    rows: list[dict] = []
    for (model, depth), group in detail_df.groupby(["model", "depth"]):
        rows.append(
            {
                "model": model,
                "depth": depth,
                "disambiguation_score": group["pair_correct"].mean(),
                "n_pairs": len(group),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot-ready DataFrame builders
# ---------------------------------------------------------------------------

def _comparison_plot_df(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Reshape summary into the format expected by plot_disambiguation_comparison."""
    records = []
    for _, row in summary_df.iterrows():
        records.append(
            {
                "category": row["model"],
                "disambiguation_score": row["disambiguation_score"],
            }
        )
    return pd.DataFrame(records)


def _depth_plot_df(depth_df: pd.DataFrame) -> pd.DataFrame:
    """Return depth breakdown DF in the format expected by plot_disambiguation_by_depth."""
    return depth_df.rename(columns={"model": "model"})[
        ["model", "depth", "disambiguation_score"]
    ]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_exp2(
    models: list[str] = None,
    seed: int = 42,
    output_dir: str = "results",
    figures_dir: str = "figures",
) -> None:
    """Run Experiment 2: Count-vs-Matching Disambiguation.

    Parameters
    ----------
    models:
        List of HuggingFace model identifiers to evaluate.  Defaults to the
        two smallest Pythia models.
    seed:
        Random seed for reproducibility.
    output_dir:
        Directory for CSV outputs.
    figures_dir:
        Directory for PNG figure outputs.
    """
    if models is None:
        models = ["EleutherAI/pythia-14m", "EleutherAI/pythia-70m"]

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 3A: Generate disambiguation pairs
    # ------------------------------------------------------------------
    TARGET_PAIRS = 150
    print(f"\n[exp2] Generating up to {TARGET_PAIRS} disambiguation pairs (seed={seed}) ...")
    pairs = _build_pairs(n_pairs=TARGET_PAIRS, seed=seed)
    print(f"[exp2] Generated {len(pairs)} valid disambiguation pairs.")

    # Print a sample
    print("[exp2] Sample pairs (prefix_a | prefix_b | depth | correct closers):")
    for a, b in pairs[:8]:
        sa = compute_parser_states(a)[-1]
        sb = compute_parser_states(b)[-1]
        print(
            f"       {a!r:12s} | {b!r:12s} | depth={sa.depth}"
            f" | closers: {sa.correct_next_closer!r} vs {sb.correct_next_closer!r}"
        )

    # Sanity check: all pairs must have same depth & different stack top
    for a, b in pairs:
        sa = compute_parser_states(a)[-1]
        sb = compute_parser_states(b)[-1]
        assert sa.depth == sb.depth, f"Depth mismatch: {a!r} vs {b!r}"
        assert sa.top_of_stack != sb.top_of_stack, f"Same top: {a!r} vs {b!r}"

    # ------------------------------------------------------------------
    # Step 3B & 3C: Run inference on each model; build detail DataFrame
    # ------------------------------------------------------------------
    all_records: list[dict] = []
    for model_name in models:
        try:
            records = _evaluate_model_on_pairs(model_name, pairs)
            all_records.extend(records)
        except Exception as exc:
            print(f"[exp2] ERROR evaluating {model_name}: {exc}")
            raise

    detail_df = pd.DataFrame(all_records)

    # Print per-model summary
    print("\n[exp2] Per-model results:")
    for model, group in detail_df.groupby("model"):
        score = group["pair_correct"].mean()
        n = len(group)
        print(
            f"  {model}: disambiguation_score={score:.4f}"
            f"  ({int(group['pair_correct'].sum())}/{n} pairs fully correct)"
        )

    print(f"\n[exp2] Baselines:")
    print(f"  random_baseline    : {RANDOM_BASELINE_SCORE:.4f}  (each closer 1/3 chance, both correct → (1/3)^2)")
    print(f"  depth_only_baseline: {DEPTH_ONLY_BASELINE_SCORE:.4f}  (same prediction for both → can't get both right)")

    # ------------------------------------------------------------------
    # Build summary DataFrames
    # ------------------------------------------------------------------
    summary_df = _build_summary(detail_df)
    depth_df = _build_depth_breakdown(detail_df)

    # ------------------------------------------------------------------
    # Save CSVs
    # ------------------------------------------------------------------
    detail_path = os.path.join(output_dir, "exp2_results.csv")
    summary_path = os.path.join(output_dir, "exp2_summary.csv")

    detail_df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"\n[exp2] Saved detail results to  : {detail_path}")
    print(f"[exp2] Saved summary results to : {summary_path}")

    # ------------------------------------------------------------------
    # Step 3D: Plots
    # ------------------------------------------------------------------
    # Plot 1: Comparison bar chart (baselines vs models)
    comparison_df = _comparison_plot_df(summary_df)
    comp_path = os.path.join(figures_dir, "exp2_disambiguation_comparison.png")
    plot_disambiguation_comparison(comparison_df, save_path=comp_path)
    print(f"[exp2] Saved comparison plot to  : {comp_path}")

    # Plot 2: Disambiguation score by depth
    depth_plot_df = _depth_plot_df(depth_df)
    depth_path = os.path.join(figures_dir, "exp2_disambiguation_by_depth.png")
    plot_disambiguation_by_depth(depth_plot_df, save_path=depth_path)
    print(f"[exp2] Saved depth breakdown plot: {depth_path}")

    print("\n[exp2] Experiment 2 complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_exp2()
