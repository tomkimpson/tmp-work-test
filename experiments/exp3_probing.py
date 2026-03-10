"""
exp3_probing.py — Experiment 3: Hidden-State Probing

For each synthetic prefix, compute the exact parser state z_t, derive
labels (depth, validity, top-of-stack, correct closer), extract hidden
activations h_t from all layers, and fit simple linear/logistic probes
to test whether task-relevant functions of z_t are recoverable from h_t.

Key diagnostic:
- If depth probes well but top-of-stack does not → shallow heuristic
- If both probe well → model encodes stack
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.dyck import generate_dataset, DyckDataset
from src.model_utils import load_model, run_inference, format_bracket_prefix
from src.probing import run_all_probes, ProbeResult
from src.plotting import plot_probe_accuracy_by_layer, plot_probe_summary_heatmap

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Main experiment function
# ---------------------------------------------------------------------------

def run_exp3(
    models: list[str] = None,
    seed: int = 42,
    n_samples: int = 2000,
    output_dir: str = "results",
    figures_dir: str = "figures",
) -> pd.DataFrame:
    """Run Experiment 3: Hidden-State Probing across Pythia models.

    Parameters
    ----------
    models:
        List of HuggingFace model identifiers. Defaults to
        ["EleutherAI/pythia-14m", "EleutherAI/pythia-70m"].
    seed:
        Master random seed for reproducibility.
    n_samples:
        Number of probing prefixes to generate (2000–3000 recommended).
    output_dir:
        Directory for CSV results.
    figures_dir:
        Directory for saved figures.

    Returns
    -------
    pd.DataFrame
        Combined results DataFrame across all models and probes.
    """
    if models is None:
        models = ["EleutherAI/pythia-14m", "EleutherAI/pythia-70m"]

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Step 4A — Generate probing dataset
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("Step 4A: Generating probing dataset")
    print("=" * 60)
    print(f"  n_samples    = {n_samples}")
    print(f"  max_depth    = 8")
    print(f"  length_range = (4, 20)")
    print(f"  bracket_types= 3")
    print(f"  seed         = {seed}")

    # Generate mostly valid prefixes, plus ~20% invalid prefixes for the
    # validity probe to have both classes.
    n_valid = int(n_samples * 0.8)
    n_invalid = n_samples - n_valid

    valid_dataset: DyckDataset = generate_dataset(
        n_samples=n_valid,
        max_depth=8,
        length_range=(4, 20),
        bracket_types=3,
        seed=seed,
    )

    # Generate invalid prefixes using generate_dyck_prefix with allow_invalid=True
    from src.dyck import generate_dyck_prefix, compute_parser_states as _cps
    inv_rng = np.random.default_rng(seed + 1000)
    inv_prefixes: list[str] = []
    inv_parser_states = []
    inv_final_states = []
    attempts = 0
    while len(inv_prefixes) < n_invalid and attempts < n_invalid * 20:
        attempts += 1
        length = int(inv_rng.integers(4, 21))
        inv_seed = int(inv_rng.integers(0, 2**31))
        prefix = generate_dyck_prefix(
            max_depth=8, target_length=length, bracket_types=3,
            seed=inv_seed, allow_invalid=True,
        )
        states = _cps(prefix)
        if not states[-1].valid:
            inv_prefixes.append(prefix)
            inv_parser_states.append(states)
            inv_final_states.append(states[-1])

    # Combine valid + invalid into one dataset
    dataset = DyckDataset(
        prefixes=valid_dataset.prefixes + inv_prefixes,
        parser_states=valid_dataset.parser_states + inv_parser_states,
        final_states=valid_dataset.final_states + inv_final_states,
    )

    print(f"  Generated {len(dataset)} prefixes ({n_valid} valid target + {len(inv_prefixes)} invalid).")

    # Quick coverage report
    depths = dataset.depths
    unique_depths, depth_counts = np.unique(depths, return_counts=True)
    print("  Depth distribution:")
    for d, c in zip(unique_depths, depth_counts):
        print(f"    depth {d}: {c} samples")

    valid_count = sum(dataset.valid_flags)
    print(f"  Valid prefixes  : {valid_count} / {len(dataset)}")
    print(f"  Invalid prefixes: {len(dataset) - valid_count} / {len(dataset)}")

    # -----------------------------------------------------------------------
    # Step 4C — Prepare labels from parser states
    # -----------------------------------------------------------------------
    print()
    print("=" * 60)
    print("Step 4C: Preparing labels from parser states")
    print("=" * 60)

    depth_labels = dataset.depths                          # list[int]
    validity_labels = [int(v) for v in dataset.valid_flags]  # list[int]

    # top_of_stack: '(', '[', '{', or 'None'
    top_of_stack_labels = [
        str(tos) if tos is not None else 'None'
        for tos in dataset.top_of_stack_labels
    ]

    # correct_closer: ')', ']', '}', or 'None'
    correct_closer_labels = [
        str(cc) if cc is not None else 'None'
        for cc in dataset.correct_closer_labels
    ]

    labels = {
        'depth': np.array(depth_labels),
        'validity': np.array(validity_labels, dtype=int),
        'top_of_stack': np.array(top_of_stack_labels),
        'correct_closer': np.array(correct_closer_labels),
    }

    print(f"  depth          : {labels['depth'].shape}, "
          f"range [{labels['depth'].min()}, {labels['depth'].max()}]")
    print(f"  validity       : {labels['validity'].shape}, "
          f"classes {np.unique(labels['validity'])}")
    print(f"  top_of_stack   : {labels['top_of_stack'].shape}, "
          f"classes {np.unique(labels['top_of_stack'])}")
    print(f"  correct_closer : {labels['correct_closer'].shape}, "
          f"classes {np.unique(labels['correct_closer'])}")

    # -----------------------------------------------------------------------
    # Iterate over models
    # -----------------------------------------------------------------------
    all_results: list[ProbeResult] = []

    for model_name in models:
        print()
        print("=" * 60)
        print(f"Processing model: {model_name}")
        print("=" * 60)

        # -------------------------------------------------------------------
        # Step 4B — Extract hidden states
        # -------------------------------------------------------------------
        print(f"\nStep 4B: Loading model and extracting hidden states ...")
        model, tokenizer = load_model(model_name)

        # Space-separate brackets to prevent BPE merging
        spaced_prefixes = [format_bracket_prefix(p) for p in dataset.prefixes]
        outputs = run_inference(
            model=model,
            tokenizer=tokenizer,
            prefixes=spaced_prefixes,
            batch_size=8,
        )

        # hidden_states: dict[int, torch.Tensor], layer_idx -> (N, hidden_size)
        raw_hidden_states = outputs["hidden_states"]

        # Convert torch tensors to numpy arrays
        hidden_states_by_layer: dict[int, np.ndarray] = {
            layer_idx: hs.numpy()
            for layer_idx, hs in raw_hidden_states.items()
        }

        n_layers = len(hidden_states_by_layer)
        example_layer = sorted(hidden_states_by_layer.keys())[0]
        hidden_size = hidden_states_by_layer[example_layer].shape[1]

        print(f"  Model has {n_layers} layers (including embedding layer at index 0).")
        print(f"  Hidden size : {hidden_size}")
        print(f"  Shape per layer: ({n_samples}, {hidden_size})")

        # Architecture notes for expected models
        if "pythia-14m" in model_name:
            print("  [Expected: pythia-14m — hidden_size=128, 6 transformer layers]")
        elif "pythia-70m" in model_name:
            print("  [Expected: pythia-70m — hidden_size=512, 6 transformer layers]")

        # Free model memory before probing
        del model
        del outputs

        # -------------------------------------------------------------------
        # Step 4D — Fit probes
        # -------------------------------------------------------------------
        print(f"\nStep 4D: Fitting probes for {model_name} ...")
        print("  Handling rare label classes gracefully with try/except ...")

        # run_all_probes handles tqdm progress internally.
        # Wrap each individual probe call defensively to handle rare labels
        # (e.g. depth 8 might have too few samples for stratified split).
        probe_results: list[ProbeResult] = _run_probes_safe(
            hidden_states_by_layer=hidden_states_by_layer,
            labels=labels,
            model_name=model_name,
        )

        all_results.extend(probe_results)
        print(f"  Collected {len(probe_results)} probe results for {model_name}.")

        # -------------------------------------------------------------------
        # Step 4F — Analysis and plots (per model)
        # -------------------------------------------------------------------
        print(f"\nStep 4F: Generating plots for {model_name} ...")

        # Safe model short name for filenames
        model_short = model_name.replace("/", "_").replace("-", "_")

        # Per-model heatmap
        heatmap_path = os.path.join(figures_dir, f"exp3_probe_heatmap_{model_short}.png")
        try:
            plot_probe_summary_heatmap(
                probe_results=probe_results,
                model_name=model_name,
                save_path=heatmap_path,
            )
            print(f"  Saved heatmap: {heatmap_path}")
        except Exception as e:
            print(f"  WARNING: Could not save heatmap for {model_name}: {e}")

    # -----------------------------------------------------------------------
    # Step 4F — Cross-model layer plot (all models together)
    # -----------------------------------------------------------------------
    print()
    print("=" * 60)
    print("Step 4F: Generating cross-model probe accuracy by layer plot ...")
    print("=" * 60)

    layer_plot_path = os.path.join(figures_dir, "exp3_probe_accuracy_by_layer.png")
    try:
        plot_probe_accuracy_by_layer(
            probe_results=all_results,
            save_path=layer_plot_path,
        )
        print(f"  Saved layer plot: {layer_plot_path}")
    except Exception as e:
        print(f"  WARNING: Could not save layer accuracy plot: {e}")

    # -----------------------------------------------------------------------
    # Step 4E — Build results DataFrame
    # -----------------------------------------------------------------------
    print()
    print("=" * 60)
    print("Step 4E: Building results DataFrame ...")
    print("=" * 60)

    records = []
    for r in all_results:
        records.append({
            "model_name": r.model_name,
            "task": r.task,
            "layer": r.layer,
            "train_score": r.train_score,
            "test_score": r.test_score,
            "metric_name": r.metric_name,
            "n_train": r.n_train,
            "n_test": r.n_test,
        })

    results_df = pd.DataFrame(records, columns=[
        "model_name", "task", "layer", "train_score", "test_score",
        "metric_name", "n_train", "n_test",
    ])

    print(f"  DataFrame shape: {results_df.shape}")
    print(results_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # Step 4F — Diagnostic interpretation
    # -----------------------------------------------------------------------
    print()
    print("=" * 60)
    print("Step 4F: Diagnostic interpretation")
    print("=" * 60)
    _print_diagnostics(results_df)

    # -----------------------------------------------------------------------
    # Step 4G — Save results
    # -----------------------------------------------------------------------
    print()
    print("=" * 60)
    print("Step 4G: Saving results ...")
    print("=" * 60)

    csv_path = os.path.join(output_dir, "exp3_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"  Saved results CSV: {csv_path}")

    print()
    print("Experiment 3 complete.")
    return results_df


# ---------------------------------------------------------------------------
# Safe probe runner (handles rare label classes)
# ---------------------------------------------------------------------------

def _run_probes_safe(
    hidden_states_by_layer: dict[int, np.ndarray],
    labels: dict[str, np.ndarray],
    model_name: str,
) -> list[ProbeResult]:
    """Run all probes across all layers, skipping gracefully on rare-class errors.

    Delegates to run_all_probes but wraps the per-task/per-layer calls in
    try/except so that rare depth values (e.g. depth 8 with very few samples)
    that make stratified train/test splitting fail do not abort the whole run.

    For tasks that require stratification (validity, top_of_stack,
    correct_closer), rare classes are filtered out before splitting.
    For depth (regression), no filtering is needed.
    """
    from src.probing import (
        probe_depth,
        probe_validity,
        probe_top_of_stack,
        probe_correct_closer,
    )
    from tqdm import tqdm

    probe_fns = {
        "depth": probe_depth,
        "validity": probe_validity,
        "top_of_stack": probe_top_of_stack,
        "correct_closer": probe_correct_closer,
    }

    # Tasks that use stratify= in train_test_split — require >= 2 samples per class
    stratified_tasks = {"validity", "top_of_stack", "correct_closer"}

    results: list[ProbeResult] = []
    layers = sorted(hidden_states_by_layer.keys())

    total = len(layers) * len(probe_fns)
    with tqdm(total=total, desc=f"Probing {model_name}") as pbar:
        for layer in layers:
            h = hidden_states_by_layer[layer]

            for task, fn in probe_fns.items():
                label_arr = labels[task]

                try:
                    # Filter out NaN rows (can occur in embedding layer)
                    nan_mask = ~np.isnan(h).any(axis=1)
                    h_clean = h[nan_mask]
                    label_clean = label_arr[nan_mask]

                    if task in stratified_tasks:
                        # Filter out rare classes (fewer than 2 samples)
                        h_filtered, label_filtered = _filter_rare_classes(
                            h_clean, label_clean, min_count=2
                        )
                        if len(h_filtered) < 10:
                            print(
                                f"  Skipping {task} at layer {layer}: "
                                f"too few samples after filtering rare classes "
                                f"({len(h_filtered)} remaining)."
                            )
                            pbar.update(1)
                            continue
                        result = fn(h_filtered, label_filtered, layer, model_name)
                    else:
                        result = fn(h_clean, label_clean, layer, model_name)

                    results.append(result)

                except Exception as exc:
                    print(
                        f"  WARNING: Probe failed — task={task}, layer={layer}, "
                        f"model={model_name}: {exc}"
                    )

                finally:
                    pbar.set_postfix(layer=layer, task=task)
                    pbar.update(1)

    return results


def _filter_rare_classes(
    X: np.ndarray,
    y: np.ndarray,
    min_count: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove samples whose class label appears fewer than min_count times.

    Parameters
    ----------
    X:
        Feature array of shape (N, D).
    y:
        Label array of shape (N,).
    min_count:
        Minimum number of occurrences required for a class to be kept.

    Returns
    -------
    tuple
        Filtered (X, y) with rare-class rows removed.
    """
    unique, counts = np.unique(y, return_counts=True)
    keep_classes = set(unique[counts >= min_count])
    mask = np.array([label in keep_classes for label in y])
    return X[mask], y[mask]


# ---------------------------------------------------------------------------
# Diagnostic printing
# ---------------------------------------------------------------------------

def _print_diagnostics(results_df: pd.DataFrame) -> None:
    """Print per-model diagnostic interpretation of probe results."""
    print()
    print("Interpretation guide:")
    print("  'If depth probes well but top-of-stack does not → shallow heuristic'")
    print("  'If both probe well → model encodes stack'")
    print()

    # Find the best layer (highest test_score) per model and task
    if results_df.empty:
        print("  No results to interpret.")
        return

    best = (
        results_df
        .groupby(["model_name", "task"])["test_score"]
        .max()
        .reset_index()
        .rename(columns={"test_score": "best_test_score"})
    )

    for model_name, group in best.groupby("model_name"):
        print(f"Model: {model_name}")
        task_scores: dict[str, float] = dict(
            zip(group["task"], group["best_test_score"])
        )

        for task, score in sorted(task_scores.items()):
            metric = "R²" if task == "depth" else "acc"
            print(f"  {task:<20s} best test {metric} = {score:.4f}")

        # Interpret
        depth_score = task_scores.get("depth", float("nan"))
        tos_score = task_scores.get("top_of_stack", float("nan"))

        if not np.isnan(depth_score) and not np.isnan(tos_score):
            if depth_score >= 0.70 and tos_score < 0.50:
                verdict = (
                    "depth probes well but top-of-stack does not "
                    "→ SHALLOW HEURISTIC (balance/depth counting)"
                )
            elif depth_score >= 0.70 and tos_score >= 0.50:
                verdict = (
                    "both depth and top-of-stack probe well "
                    "→ MODEL ENCODES STACK"
                )
            elif depth_score < 0.50:
                verdict = (
                    "depth does not probe well "
                    "→ model may rely on other features"
                )
            else:
                verdict = "intermediate / ambiguous"
            print(f"  => {verdict}")
        print()

    # Cross-model comparison: which model has higher probe accuracy?
    if len(results_df["model_name"].unique()) > 1:
        print("Cross-model comparison (mean best-layer test score per task):")
        pivot = best.pivot(index="task", columns="model_name", values="best_test_score")
        print(pivot.to_string())
        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_exp3()
