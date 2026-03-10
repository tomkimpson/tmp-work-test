We want to investigate whether pretrained Pythia language models really learn nested bracket matching, or whether they rely on shallower heuristics such as local statistics, recency, or rough balance counting.

The central framing is:

- Let `y_t` be the observed token at time `t`.
- Let `y_{1:t}` be a prefix of a bracket sequence.
- Let `z_t` be the true parser state after reading `y_{1:t}`.
- Let `h_t` be the model hidden state after reading `y_{1:t}`.

For this project, the natural exact parser state is:

- `z_t =` the stack of unmatched opening brackets after reading the prefix,
- plus a special invalid state if the prefix is malformed.

The parser evolves deterministically by:
`z_{t+1} = f(z_t, y_{t+1})`

where:
- open brackets are pushed onto the stack,
- matching close brackets pop the stack,
- mismatched close brackets transition to invalid.

`z_t` is the canonical exact sufficient statistic for the synthetic bracket-matching task. The empirical question is whether the model hidden state `h_t` preserves task-relevant information from `z_t`, or whether performance is explained by simpler heuristics.

## Main project goal

Implement a compact but rigorous investigation with two main components:

1. Behavioral evaluation:
   Does the model predict correct next brackets on synthetic Dyck-style prefixes?

2. Representation analysis:
   Does the model hidden state encode task-relevant functions of the true parser state `z_t`

Additional details on these goals can be found below. Experiments 1/2 correspond to behaviour eval. Experiment 3 to representation analysis

## Model family and scope

Restrict attention to the Pythia model suite (EleutherAI), a family of language models ranging from 14M to 12B parameters, all trained on the same data (The Pile) with publicly available training checkpoints.

Start with smaller models first, especially:
- `EleutherAI/pythia-14m`
- `EleutherAI/pythia-70m`
- optionally `EleutherAI/pythia-160m`


Prefer depth over breadth: it is better to do a careful study on 14m and 70m than to spread too thinly across many models.

Example starter code:

```python
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model — start with Pythia-70m, but the full Pythia suite is available:
# "EleutherAI/pythia-14m", "EleutherAI/pythia-70m", "EleutherAI/pythia-160m",
# "EleutherAI/pythia-410m", etc.
# Training checkpoints are also available, e.g.:
#   AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m", revision="step1000")
model_name = "EleutherAI/pythia-70m"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()
print(f"Loaded {model_name}")
````

note that we do not have a GPU available locally. If GPU access is required, note it

## Deliverables

Please create and maintain the following files as you work:

1. `checklist.md`
   A living checklist of tasks and milestones that we can tick off as we progress.
   Keep it practical and updated.
   Include sections such as:

   * setup
   * data generation
   * behavioral experiments
   * representation experiments
   * plots
   * interpretation
   * writeup


## Required experimental design

The project should include at least the following experiments.

### Experiment 1: Behavioral evaluation on synthetic Dyck prefixes

Generate synthetic bracket prefixes with controlled properties:

* single bracket type and multiple bracket types
* varying prefix length
* varying nesting depth
* valid and invalid prefixes where useful

For each prefix, run the model and evaluate next-token behavior.

Important metrics:

* probability of correct next token
* logit margin: correct closer vs incorrect closer
* accuracy as a function of depth
* accuracy as a function of model size / checkpoint

### Experiment 2: Count-versus-matching disambiguation

Construct examples where simple balance/depth tracking is insufficient and only top-of-stack determines the correct closer.

Examples of the distinction:

* prefixes with same depth but different stack top
* e.g. `([` vs `[(`

The goal is to distinguish:

* shallow balance-like heuristics
  from
* type-sensitive nested matching


### Experiment 3: Hidden-state probing

For each synthetic prefix, compute the exact parser state `z_t`.
Then derive labels such as:

* depth ()
* validity
* top-of-stack
* correct next closer

Extract hidden activations `h_t` from selected layers and fit simple probes:

* linear regression for depth
* logistic / linear classification for validity
* multiclass linear probe for top-of-stack
* multiclass probe for correct next closer

The key question is whether simple readouts from `h_t` recover task-relevant functions of `z_t`.



