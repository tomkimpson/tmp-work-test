# Pythia Bracket Matching Investigation — Checklist

## Phase 0: Setup
- [x] Create project directory structure
- [x] Create requirements.txt
- [x] Create .gitignore
- [x] Create venv and install dependencies
- [x] Tokenizer validation (src/tokenizer_check.py)
  - Individual brackets: single tokens (OK)
  - Adjacent brackets: BPE merges detected → using space-separated fallback
  - Token IDs: `(` = 9, `)` = 10, `[` = 60, `]` = 62, `{` = 92, `}` = 94
  - Space-prefixed IDs: `(` = 313, `)` = 2387, `[` = 544, `]` = 5032, `{` = 551, `}` = 748

## Phase 1: Core Infrastructure
- [x] Dyck grammar generator & parser state tracker (src/dyck.py) — unit tested
- [x] Model utilities (src/model_utils.py) — includes space-separated bracket handling
- [x] Probing module (src/probing.py)
- [x] Plotting module (src/plotting.py)
- [x] Smoke test: inference verified with pythia-14m

## Phase 2: Experiment 1 — Behavioral Evaluation
- [x] Code written (experiments/exp1_behavioral.py)
- [x] Verified with pythia-14m (accuracy = 0.620 over 1344 prefixes)
- [x] Generate plots (accuracy vs depth, vs length, logit margins, bracket type comparison)
- [x] Save results to results/exp1_results.csv

## Phase 3: Experiment 2 — Count-vs-Matching Disambiguation
- [x] Code written (experiments/exp2_disambiguation.py)
- [x] Verified with pythia-14m (disambiguation_score = 0.489, 67/137 pairs correct)
- [x] Baselines: random = 0.111, depth-only = 0.000
- [x] Generate plots (comparison bar chart, by-depth breakdown)
- [x] Save results to results/exp2_results.csv, exp2_summary.csv

## Phase 4: Experiment 3 — Hidden-State Probing
- [x] Code written (experiments/exp3_probing.py)
- [x] Verified with pythia-14m (27 probe results across 7 layers, 4 tasks)
- [x] Key finding: depth R² = 0.72, top_of_stack acc = 0.77, correct_closer acc = 0.84 → MODEL ENCODES STACK
- [x] Generate plots (accuracy by layer, summary heatmap)
- [x] Save results to results/exp3_results.csv

## Phase 5: Orchestration & Deliverables
- [x] Orchestrator script (run_all.py)
- [x] End-to-end verification with pythia-14m (all 3 experiments, ~13s total)
- [x] Full run with pythia-14m + pythia-70m
  - pythia-14m: acc=0.620, disambig=0.489, depth R²=0.72, top_of_stack=0.77, correct_closer=0.84
  - pythia-70m: acc=0.654, disambig=0.613, depth R²=0.80, top_of_stack=0.87, correct_closer=0.92
  - Both models: MODEL ENCODES STACK (not just shallow heuristics)
  - pythia-70m shows consistent improvement across all metrics

## Stretch: Training Checkpoint Analysis
- [ ] Probe at different Pythia training checkpoints
- [ ] Plot probe accuracy vs training step
