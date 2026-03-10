"""
probing.py - Linear probing for hidden state analysis.

Fits simple linear/logistic probes on model hidden states to test whether
task-relevant functions of the true parser state z_t are recoverable from h_t.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from tqdm import tqdm


@dataclass
class ProbeResult:
    """Stores the outcome of a single probe experiment."""

    task: str
    layer: int
    model_name: str
    train_score: float
    test_score: float
    metric_name: str
    n_train: int
    n_test: int


def probe_depth(
    hidden_states: np.ndarray,
    labels: np.ndarray,
    layer: int,
    model_name: str,
) -> ProbeResult:
    """Probe for nesting depth using linear regression.

    Args:
        hidden_states: Array of shape (N, hidden_size) with one row per example.
        labels: Integer depth labels of shape (N,).
        layer: Layer index these hidden states were extracted from.
        model_name: Identifier for the model being probed.

    Returns:
        ProbeResult with R² scores on train and test splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        hidden_states, labels, test_size=0.2, random_state=42
    )

    clf = LinearRegression()
    clf.fit(X_train, y_train)

    train_score = float(clf.score(X_train, y_train))
    test_score = float(clf.score(X_test, y_test))

    return ProbeResult(
        task="depth",
        layer=layer,
        model_name=model_name,
        train_score=train_score,
        test_score=test_score,
        metric_name="r2",
        n_train=len(X_train),
        n_test=len(X_test),
    )


def probe_validity(
    hidden_states: np.ndarray,
    labels: np.ndarray,
    layer: int,
    model_name: str,
) -> ProbeResult:
    """Probe for sequence validity using binary logistic regression.

    Args:
        hidden_states: Array of shape (N, hidden_size) with one row per example.
        labels: Binary validity labels of shape (N,) (0 = invalid, 1 = valid).
        layer: Layer index these hidden states were extracted from.
        model_name: Identifier for the model being probed.

    Returns:
        ProbeResult with accuracy scores on train and test splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        hidden_states, labels, test_size=0.2, random_state=42, stratify=labels
    )

    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(X_train, y_train)

    train_score = float(clf.score(X_train, y_train))
    test_score = float(clf.score(X_test, y_test))

    return ProbeResult(
        task="validity",
        layer=layer,
        model_name=model_name,
        train_score=train_score,
        test_score=test_score,
        metric_name="accuracy",
        n_train=len(X_train),
        n_test=len(X_test),
    )


def probe_top_of_stack(
    hidden_states: np.ndarray,
    labels: np.ndarray,
    layer: int,
    model_name: str,
) -> ProbeResult:
    """Probe for the top-of-stack bracket using multiclass logistic regression.

    Args:
        hidden_states: Array of shape (N, hidden_size) with one row per example.
        labels: String labels of shape (N,); values are '(', '[', '{', or 'None'
            (for an empty stack).
        layer: Layer index these hidden states were extracted from.
        model_name: Identifier for the model being probed.

    Returns:
        ProbeResult with accuracy scores on train and test splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        hidden_states, labels, test_size=0.2, random_state=42, stratify=labels
    )

    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(X_train, y_train)

    train_score = float(clf.score(X_train, y_train))
    test_score = float(clf.score(X_test, y_test))

    return ProbeResult(
        task="top_of_stack",
        layer=layer,
        model_name=model_name,
        train_score=train_score,
        test_score=test_score,
        metric_name="accuracy",
        n_train=len(X_train),
        n_test=len(X_test),
    )


def probe_correct_closer(
    hidden_states: np.ndarray,
    labels: np.ndarray,
    layer: int,
    model_name: str,
) -> ProbeResult:
    """Probe for the correct closing bracket using multiclass logistic regression.

    Args:
        hidden_states: Array of shape (N, hidden_size) with one row per example.
        labels: String labels of shape (N,); values are ')', ']', '}', or 'None'
            (for an empty stack or invalid prefix).
        layer: Layer index these hidden states were extracted from.
        model_name: Identifier for the model being probed.

    Returns:
        ProbeResult with accuracy scores on train and test splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        hidden_states, labels, test_size=0.2, random_state=42, stratify=labels
    )

    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(X_train, y_train)

    train_score = float(clf.score(X_train, y_train))
    test_score = float(clf.score(X_test, y_test))

    return ProbeResult(
        task="correct_closer",
        layer=layer,
        model_name=model_name,
        train_score=train_score,
        test_score=test_score,
        metric_name="accuracy",
        n_train=len(X_train),
        n_test=len(X_test),
    )


def run_all_probes(
    hidden_states_by_layer: dict[int, np.ndarray],
    labels: dict[str, np.ndarray],
    model_name: str,
) -> list[ProbeResult]:
    """Run all four probe types across every layer and return all results.

    Args:
        hidden_states_by_layer: Mapping from layer index to an array of shape
            (N, hidden_size) containing the hidden states for all N examples at
            that layer.
        labels: Dictionary with keys 'depth', 'validity', 'top_of_stack', and
            'correct_closer', each mapping to an array or list of length N.
        model_name: Identifier for the model being probed.

    Returns:
        List of ProbeResult objects, one per (probe_type, layer) combination.
    """
    probe_fns = {
        "depth": probe_depth,
        "validity": probe_validity,
        "top_of_stack": probe_top_of_stack,
        "correct_closer": probe_correct_closer,
    }

    results: list[ProbeResult] = []

    layers = sorted(hidden_states_by_layer.keys())
    tasks = list(probe_fns.keys())

    total = len(layers) * len(tasks)
    with tqdm(total=total, desc=f"Probing {model_name}") as pbar:
        for layer in layers:
            h = hidden_states_by_layer[layer]
            for task, fn in probe_fns.items():
                label_arr = np.array(labels[task])
                result = fn(h, label_arr, layer, model_name)
                results.append(result)
                pbar.set_postfix(layer=layer, task=task)
                pbar.update(1)

    return results
