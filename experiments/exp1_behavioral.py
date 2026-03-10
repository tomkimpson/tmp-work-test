"""
exp1_behavioral.py

Experiment 1: Behavioral evaluation on synthetic Dyck prefixes.

Evaluates whether Pythia language models correctly predict the next closing
bracket on synthetic Dyck-word prefixes, varying prefix length, nesting depth,
and number of bracket types.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dyck import generate_dataset, compute_parser_states, DyckDataset
from src.model_utils import load_model, get_bracket_token_ids, run_inference, extract_bracket_logits, format_bracket_prefix
from src.plotting import (
    plot_accuracy_vs_depth,
    plot_accuracy_vs_length,
    plot_logit_margin_vs_depth,
    plot_bracket_type_comparison,
)

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def _build_eval_dataset(seed: int = 42) -> list[dict]:
    """Generate ~2000 Dyck prefixes with controlled distributions.

    Sweeps over:
    - bracket_types: 1, 2, 3
    - lengths: 4, 8, 12, 16, 20
    - max_depths: 2, 4, 6, 8

    Returns a list of dicts, each with keys:
      prefix, prefix_length, depth, bracket_types, correct_closer
    Only prefixes where correct_closer is not None are included.
    """
    bracket_type_values = [1, 2, 3]
    length_values = [4, 8, 12, 16, 20]
    max_depth_values = [2, 4, 6, 8]

    n_combinations = len(bracket_type_values) * len(length_values) * len(max_depth_values)
    # Aim for ~2000 total; distribute roughly equally
    samples_per_combo = max(1, 2000 // n_combinations)

    rng = np.random.default_rng(seed)
    records = []

    for bt in bracket_type_values:
        for length in length_values:
            for max_depth in max_depth_values:
                combo_seed = int(rng.integers(0, 2**31))
                dataset = generate_dataset(
                    n_samples=samples_per_combo,
                    max_depth=max_depth,
                    length_range=(length, length),  # fixed length for controlled sweep
                    bracket_types=bt,
                    seed=combo_seed,
                )
                for prefix, final_state in zip(dataset.prefixes, dataset.final_states):
                    correct_closer = final_state.correct_next_closer
                    if correct_closer is None:
                        # Skip: empty stack, nothing to predict
                        continue
                    records.append({
                        "prefix": prefix,
                        "prefix_length": len(prefix),
                        "depth": final_state.depth,
                        "bracket_types": bt,
                        "correct_closer": correct_closer,
                    })

    print(f"  Generated {len(records)} valid prefixes (with non-None correct closer).")
    return records


# ---------------------------------------------------------------------------
# Per-prefix metric computation
# ---------------------------------------------------------------------------

def _compute_metrics(
    records: list[dict],
    model_name: str,
    model,
    tokenizer,
    bracket_token_ids: dict[str, int],
    batch_size: int = 8,
) -> list[dict]:
    """Run inference and compute per-prefix metrics for one model.

    For each prefix:
    - prob_correct: probability assigned to correct closer (from bracket softmax)
    - logit_margin: logit(correct closer) - max(logit of other closers)
    - rank: rank of correct closer among the 6 bracket tokens (1 = highest)
    - is_correct: True if correct closer has the highest bracket logit

    Returns a list of result dicts, one per prefix.
    """
    # Space-separate brackets to prevent BPE merging
    prefixes = [format_bracket_prefix(r["prefix"]) for r in records]

    print(f"  Running inference for {model_name} on {len(prefixes)} prefixes...")
    inference_out = run_inference(model, tokenizer, prefixes, batch_size=batch_size)

    bracket_out = extract_bracket_logits(inference_out["logits"], bracket_token_ids)
    bracket_logits = bracket_out["bracket_logits"]   # (N, 6)
    bracket_probs = bracket_out["bracket_probs"]     # (N, 6)
    token_order = bracket_out["token_order"]         # list of 6 bracket chars

    # Build a mapping: bracket char -> column index in token_order
    char_to_idx = {ch: i for i, ch in enumerate(token_order)}

    # Identify indices of closers only (for logit margin computation)
    closers = [")", "]", "}"]
    closer_indices = [char_to_idx[c] for c in closers]

    results = []
    for i, record in enumerate(records):
        correct_closer = record["correct_closer"]
        correct_idx = char_to_idx[correct_closer]

        logits_i = bracket_logits[i]   # (6,)
        probs_i = bracket_probs[i]     # (6,)

        prob_correct = float(probs_i[correct_idx].item())

        # Logit margin: logit(correct closer) - max logit among other closers
        logit_correct = float(logits_i[correct_idx].item())
        other_closer_indices = [idx for idx in closer_indices if idx != correct_idx]
        if other_closer_indices:
            max_other_logit = float(logits_i[other_closer_indices].max().item())
        else:
            # Only one bracket type — no other closers; margin is vs opener logits
            opener_indices = [char_to_idx[c] for c in ["(", "[", "{"] if c in char_to_idx]
            opener_indices = [idx for idx in opener_indices if idx != correct_idx]
            max_other_logit = float(logits_i[opener_indices].max().item()) if opener_indices else logit_correct
        logit_margin = logit_correct - max_other_logit

        # Rank among all 6 bracket tokens (1 = highest probability)
        sorted_probs = probs_i.argsort(descending=True)
        rank = int((sorted_probs == correct_idx).nonzero(as_tuple=True)[0].item()) + 1

        # is_correct: top predicted bracket token is the correct closer
        top_idx = int(probs_i.argmax().item())
        is_correct = (top_idx == correct_idx)

        results.append({
            "model": model_name,
            "prefix": record["prefix"],
            "prefix_length": record["prefix_length"],
            "depth": record["depth"],
            "bracket_types": record["bracket_types"],
            "correct_closer": correct_closer,
            "prob_correct": prob_correct,
            "logit_margin": logit_margin,
            "rank": rank,
            "is_correct": is_correct,
        })

    return results


# ---------------------------------------------------------------------------
# Main experiment function
# ---------------------------------------------------------------------------

def run_exp1(
    models: list[str] = None,
    seed: int = 42,
    output_dir: str = "results",
    figures_dir: str = "figures",
):
    """Run Experiment 1: Behavioral evaluation on synthetic Dyck prefixes.

    Parameters
    ----------
    models:
        List of HuggingFace model identifiers to evaluate.
        Defaults to ["EleutherAI/pythia-14m", "EleutherAI/pythia-70m"].
    seed:
        Random seed for dataset generation.
    output_dir:
        Directory to write results CSV.
    figures_dir:
        Directory to write figure PNG files.
    """
    if models is None:
        models = ["EleutherAI/pythia-14m", "EleutherAI/pythia-70m"]

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 2A: Generate evaluation dataset
    # ------------------------------------------------------------------
    print("=== Step 2A: Generating evaluation dataset ===")
    records = _build_eval_dataset(seed=seed)

    # ------------------------------------------------------------------
    # Step 2B: Run inference and compute metrics for each model
    # ------------------------------------------------------------------
    print("=== Step 2B: Running inference ===")
    all_results = []

    for model_name in models:
        print(f"\nLoading model: {model_name}")
        model, tokenizer = load_model(model_name)
        bracket_token_ids = get_bracket_token_ids(tokenizer)
        print(f"  Bracket token IDs: {bracket_token_ids}")

        model_results = _compute_metrics(
            records=records,
            model_name=model_name,
            model=model,
            tokenizer=tokenizer,
            bracket_token_ids=bracket_token_ids,
            batch_size=8,
        )
        all_results.extend(model_results)

        # Free memory before loading the next model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_results)

    # Summarise overall accuracy per model
    for model_name in models:
        subset = df[df["model"] == model_name]
        acc = subset["is_correct"].mean()
        print(f"\n{model_name}: accuracy = {acc:.3f} over {len(subset)} prefixes")

    # Save results
    results_path = os.path.join(output_dir, "exp1_results.csv")
    df.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")

    # ------------------------------------------------------------------
    # Step 2C: Generate plots
    # The existing plotting functions expect an 'accuracy' column (not 'is_correct')
    # and a 'bracket_type' column (not 'bracket_types'). We create a plotting-ready
    # view without modifying the canonical DataFrame.
    # ------------------------------------------------------------------
    print("\n=== Step 2C: Generating figures ===")

    plot_df = df.rename(columns={
        "is_correct": "accuracy",
        "bracket_types": "bracket_type",
    })

    plot_accuracy_vs_depth(
        plot_df,
        save_path=os.path.join(figures_dir, "exp1_accuracy_vs_depth.png"),
    )

    plot_accuracy_vs_length(
        plot_df,
        save_path=os.path.join(figures_dir, "exp1_accuracy_vs_length.png"),
    )

    plot_logit_margin_vs_depth(
        plot_df,
        save_path=os.path.join(figures_dir, "exp1_logit_margin_vs_depth.png"),
    )

    plot_bracket_type_comparison(
        plot_df,
        save_path=os.path.join(figures_dir, "exp1_bracket_type_comparison.png"),
    )

    print("\n=== Experiment 1 complete ===")
    print(f"Results: {results_path}")
    print(f"Figures: {figures_dir}/exp1_*.png")

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_exp1()
