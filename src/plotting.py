"""
plotting.py

All plotting functions for the bracket matching investigation.
Covers behavioral evaluation results, disambiguation analysis, and probe results.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Union


def plot_accuracy_vs_depth(results_df: pd.DataFrame, save_path: str) -> None:
    """
    Plot P(correct next closer) vs nesting depth, one line per model.

    Args:
        results_df: DataFrame with columns 'depth', 'accuracy', 'model'.
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name, group in results_df.groupby('model'):
        agg = group.groupby('depth')['accuracy'].agg(['mean', 'std']).reset_index()
        ax.plot(agg['depth'], agg['mean'], marker='o', label=model_name)
        ax.fill_between(
            agg['depth'],
            agg['mean'] - agg['std'].fillna(0),
            agg['mean'] + agg['std'].fillna(0),
            alpha=0.15,
        )

    ax.set_xlabel('Nesting Depth', fontsize=12)
    ax.set_ylabel('Accuracy (P(correct next closer))', fontsize=12)
    ax.set_title('Accuracy vs Nesting Depth by Model', fontsize=14)
    ax.legend(title='Model', fontsize=10)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_accuracy_vs_length(results_df: pd.DataFrame, save_path: str) -> None:
    """
    Plot accuracy vs prefix length, one line per model.

    Args:
        results_df: DataFrame with columns 'prefix_length', 'accuracy', 'model'.
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name, group in results_df.groupby('model'):
        agg = group.groupby('prefix_length')['accuracy'].agg(['mean', 'std']).reset_index()
        ax.plot(agg['prefix_length'], agg['mean'], marker='o', label=model_name)
        ax.fill_between(
            agg['prefix_length'],
            agg['mean'] - agg['std'].fillna(0),
            agg['mean'] + agg['std'].fillna(0),
            alpha=0.15,
        )

    ax.set_xlabel('Prefix Length', fontsize=12)
    ax.set_ylabel('Accuracy (P(correct next closer))', fontsize=12)
    ax.set_title('Accuracy vs Prefix Length by Model', fontsize=14)
    ax.legend(title='Model', fontsize=10)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_logit_margin_vs_depth(results_df: pd.DataFrame, save_path: str) -> None:
    """
    Plot logit margin (correct closer logit minus max incorrect closer logit) vs depth.

    Args:
        results_df: DataFrame with columns 'depth', 'logit_margin', 'model'.
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name, group in results_df.groupby('model'):
        agg = group.groupby('depth')['logit_margin'].agg(['mean', 'std']).reset_index()
        ax.plot(agg['depth'], agg['mean'], marker='o', label=model_name)
        ax.fill_between(
            agg['depth'],
            agg['mean'] - agg['std'].fillna(0),
            agg['mean'] + agg['std'].fillna(0),
            alpha=0.15,
        )

    ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.set_xlabel('Nesting Depth', fontsize=12)
    ax.set_ylabel('Logit Margin (correct - max incorrect)', fontsize=12)
    ax.set_title('Logit Margin vs Nesting Depth by Model', fontsize=14)
    ax.legend(title='Model', fontsize=10)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_bracket_type_comparison(results_df: pd.DataFrame, save_path: str) -> None:
    """
    Grouped bar chart comparing accuracy across bracket types (1, 2, 3), grouped by model.

    Args:
        results_df: DataFrame with columns 'bracket_type', 'accuracy', 'model'.
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    agg = (
        results_df
        .groupby(['model', 'bracket_type'])['accuracy']
        .mean()
        .reset_index()
    )

    models = agg['model'].unique()
    bracket_types = sorted(agg['bracket_type'].unique())
    n_models = len(models)
    n_types = len(bracket_types)

    bar_width = 0.8 / n_models
    x = np.arange(n_types)

    for i, model_name in enumerate(models):
        model_data = agg[agg['model'] == model_name]
        # Align with bracket_types order, filling missing with NaN
        heights = [
            model_data.loc[model_data['bracket_type'] == bt, 'accuracy'].values[0]
            if bt in model_data['bracket_type'].values else np.nan
            for bt in bracket_types
        ]
        offset = (i - n_models / 2 + 0.5) * bar_width
        ax.bar(x + offset, heights, width=bar_width, label=model_name)

    ax.set_xticks(x)
    ax.set_xticklabels([f'Type {bt}' for bt in bracket_types], fontsize=11)
    ax.set_xlabel('Bracket Type', fontsize=12)
    ax.set_ylabel('Accuracy (mean)', fontsize=12)
    ax.set_title('Accuracy by Bracket Type and Model', fontsize=14)
    ax.legend(title='Model', fontsize=10)
    ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_disambiguation_comparison(results_df: pd.DataFrame, save_path: str) -> None:
    """
    Bar chart of disambiguation scores for baselines and models.

    Expects a DataFrame with columns 'category' and 'disambiguation_score', where
    'category' values include 'random_baseline', 'depth_only_baseline', and model names.
    A horizontal line is drawn at the random baseline level.

    Args:
        results_df: DataFrame with columns 'category', 'disambiguation_score'.
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    agg = results_df.groupby('category')['disambiguation_score'].mean().reset_index()

    # Put baselines first, then model names
    baseline_keys = ['random_baseline', 'depth_only_baseline']
    baselines = agg[agg['category'].isin(baseline_keys)].sort_values('category')
    models = agg[~agg['category'].isin(baseline_keys)].sort_values('category')
    ordered = pd.concat([baselines, models], ignore_index=True)

    colors = [
        'lightcoral' if cat in baseline_keys else 'steelblue'
        for cat in ordered['category']
    ]

    ax.bar(ordered['category'], ordered['disambiguation_score'], color=colors)

    # Draw horizontal line at random baseline level
    random_rows = ordered[ordered['category'] == 'random_baseline']
    if not random_rows.empty:
        random_level = random_rows['disambiguation_score'].values[0]
        ax.axhline(
            random_level,
            color='red',
            linestyle='--',
            linewidth=1.2,
            label=f'Random baseline ({random_level:.3f})',
        )
        ax.legend(fontsize=10)

    ax.set_xlabel('Category', fontsize=12)
    ax.set_ylabel('Disambiguation Score', fontsize=12)
    ax.set_title('Disambiguation Score: Baselines vs Models', fontsize=14)
    ax.tick_params(axis='x', rotation=30)
    ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_disambiguation_by_depth(results_df: pd.DataFrame, save_path: str) -> None:
    """
    Grouped bar chart of disambiguation score by nesting depth, one group per model.

    Args:
        results_df: DataFrame with columns 'depth', 'disambiguation_score', 'model'.
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    agg = (
        results_df
        .groupby(['model', 'depth'])['disambiguation_score']
        .mean()
        .reset_index()
    )

    models = agg['model'].unique()
    depths = sorted(agg['depth'].unique())
    n_models = len(models)
    n_depths = len(depths)

    bar_width = 0.8 / n_models
    x = np.arange(n_depths)

    for i, model_name in enumerate(models):
        model_data = agg[agg['model'] == model_name]
        heights = [
            model_data.loc[model_data['depth'] == d, 'disambiguation_score'].values[0]
            if d in model_data['depth'].values else np.nan
            for d in depths
        ]
        offset = (i - n_models / 2 + 0.5) * bar_width
        ax.bar(x + offset, heights, width=bar_width, label=model_name)

    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in depths], fontsize=11)
    ax.set_xlabel('Nesting Depth', fontsize=12)
    ax.set_ylabel('Disambiguation Score (mean)', fontsize=12)
    ax.set_title('Disambiguation Score by Depth and Model', fontsize=14)
    ax.legend(title='Model', fontsize=10)
    ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_probe_accuracy_by_layer(probe_results: list, save_path: str) -> None:
    """
    Line plots of probe test accuracy by layer, one subplot per probe task.

    Args:
        probe_results: List of dicts (or objects with attributes) containing:
            - task: str, one of 'depth', 'validity', 'top_of_stack', 'correct_closer'
            - layer: int
            - test_score: float
            - model_name: str
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')

    # Normalise to list of dicts
    records = []
    for r in probe_results:
        if isinstance(r, dict):
            records.append(r)
        else:
            records.append({
                'task': r.task,
                'layer': r.layer,
                'test_score': r.test_score,
                'model_name': r.model_name,
            })

    df = pd.DataFrame(records)
    tasks = ['depth', 'validity', 'top_of_stack', 'correct_closer']
    tasks_present = [t for t in tasks if t in df['task'].unique()]
    # Also include any unexpected tasks that may appear
    extra_tasks = [t for t in df['task'].unique() if t not in tasks]
    all_tasks = tasks_present + extra_tasks

    n_tasks = len(all_tasks)
    fig, axes = plt.subplots(1, n_tasks, figsize=(5 * n_tasks, 6), squeeze=False)

    for ax, task in zip(axes[0], all_tasks):
        task_df = df[df['task'] == task]
        for model_name, group in task_df.groupby('model_name'):
            agg = group.groupby('layer')['test_score'].mean().reset_index()
            ax.plot(agg['layer'], agg['test_score'], marker='o', label=model_name)
        ax.set_title(task.replace('_', ' ').title(), fontsize=12)
        ax.set_xlabel('Layer', fontsize=11)
        ax.set_ylabel('Test Score', fontsize=11)
        ax.legend(title='Model', fontsize=9)
        ax.grid(True)

    fig.suptitle('Probe Accuracy by Layer and Task', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_probe_summary_heatmap(
    probe_results: list,
    model_name: str,
    save_path: str,
) -> None:
    """
    Heatmap of probe test scores: rows=layers, cols=probe tasks, for a single model.

    Args:
        probe_results: List of dicts (or objects with attributes) containing:
            - task: str
            - layer: int
            - test_score: float
            - model_name: str
        model_name: The model to filter results for.
        save_path: File path to save the figure.
    """
    sns.set_style('whitegrid')

    records = []
    for r in probe_results:
        if isinstance(r, dict):
            records.append(r)
        else:
            records.append({
                'task': r.task,
                'layer': r.layer,
                'test_score': r.test_score,
                'model_name': r.model_name,
            })

    df = pd.DataFrame(records)
    df = df[df['model_name'] == model_name]

    if df.empty:
        raise ValueError(f"No probe results found for model '{model_name}'.")

    pivot = df.groupby(['layer', 'task'])['test_score'].mean().unstack(level='task')

    # Order columns by canonical task order where possible
    canonical_order = ['depth', 'validity', 'top_of_stack', 'correct_closer']
    col_order = [c for c in canonical_order if c in pivot.columns]
    col_order += [c for c in pivot.columns if c not in canonical_order]
    pivot = pivot[col_order]
    pivot = pivot.sort_index()

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        pivot,
        ax=ax,
        annot=True,
        fmt='.3f',
        cmap='viridis',
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        cbar_kws={'label': 'Test Score'},
    )
    ax.set_title(f'Probe Accuracy Heatmap — {model_name}', fontsize=14)
    ax.set_xlabel('Probe Task', fontsize=12)
    ax.set_ylabel('Layer', fontsize=12)
    ax.set_xticklabels(
        [c.replace('_', ' ').title() for c in pivot.columns],
        rotation=30,
        ha='right',
        fontsize=10,
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
