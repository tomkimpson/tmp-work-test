"""
dyck.py — Core Dyck grammar generator and parser state tracker.

This module is the foundation for all three experiments. It provides:
- A deterministic parser state tracker for bracket sequences
- Random prefix generators with controllable depth and bracket types
- A dataset class for probing experiments
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BRACKET_PAIRS: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
CLOSE_TO_OPEN: dict[str, str] = {v: k for k, v in BRACKET_PAIRS.items()}

_OPENERS_BY_TYPES: dict[int, list[str]] = {
    1: ["("],
    2: ["(", "["],
    3: ["(", "[", "{"],
}


# ---------------------------------------------------------------------------
# ParserState
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParserState:
    """Immutable snapshot of a Dyck-word parser after reading some prefix.

    Attributes
    ----------
    stack:
        Tuple of opening bracket characters representing unmatched openers,
        ordered from bottom (oldest) to top (most recent).
    valid:
        False once the prefix has violated Dyck constraints (e.g. mismatched
        or surplus closing bracket).
    """

    stack: tuple[str, ...] = ()
    valid: bool = True

    @property
    def depth(self) -> int:
        """Current nesting depth, i.e. number of unmatched openers."""
        return len(self.stack)

    @property
    def top_of_stack(self) -> Optional[str]:
        """The most recently pushed (innermost) opener, or None if stack is empty."""
        if self.stack:
            return self.stack[-1]
        return None

    @property
    def correct_next_closer(self) -> Optional[str]:
        """The closing bracket that would correctly close the top-of-stack opener.

        Returns None if the stack is empty or the state is invalid.
        """
        if not self.valid or self.top_of_stack is None:
            return None
        return BRACKET_PAIRS[self.top_of_stack]


# ---------------------------------------------------------------------------
# Parser step
# ---------------------------------------------------------------------------

def step_parser(state: ParserState, token: str) -> ParserState:
    """Apply one token to a parser state and return the resulting state.

    Parameters
    ----------
    state:
        The current parser state before consuming ``token``.
    token:
        A single bracket character (opener or closer).

    Returns
    -------
    ParserState
        The new state after processing ``token``. Once a state is invalid it
        remains invalid regardless of subsequent tokens.
    """
    if not state.valid:
        return state  # absorbing invalid state

    if token in BRACKET_PAIRS:
        # Opener: push onto stack
        return ParserState(stack=state.stack + (token,), valid=True)

    if token in CLOSE_TO_OPEN:
        # Closer: check against top of stack
        if not state.stack:
            # Closing bracket with empty stack → invalid
            return ParserState(stack=(), valid=False)
        if state.top_of_stack == CLOSE_TO_OPEN[token]:
            # Matching closer: pop
            return ParserState(stack=state.stack[:-1], valid=True)
        else:
            # Mismatched closer → invalid
            return ParserState(stack=state.stack, valid=False)

    raise ValueError(f"Unrecognised bracket token: {token!r}")


# ---------------------------------------------------------------------------
# Prefix state trace
# ---------------------------------------------------------------------------

def compute_parser_states(prefix: str) -> list[ParserState]:
    """Compute the full sequence of parser states for a bracket prefix.

    Parameters
    ----------
    prefix:
        A string of bracket characters.

    Returns
    -------
    list[ParserState]
        A list of length ``len(prefix) + 1``. The first element is the initial
        (empty, valid) state; element ``i+1`` is the state after reading
        ``prefix[i]``.
    """
    states: list[ParserState] = [ParserState()]
    for char in prefix:
        states.append(step_parser(states[-1], char))
    return states


# ---------------------------------------------------------------------------
# Random prefix generator
# ---------------------------------------------------------------------------

def generate_dyck_prefix(
    max_depth: int,
    target_length: int,
    bracket_types: int = 3,
    seed: int | None = None,
    allow_invalid: bool = False,
) -> str:
    """Generate a random Dyck-word prefix via a constrained random walk.

    At each step the walk either:
    - pushes a random opening bracket (if depth < max_depth), or
    - pops the top opener by emitting the matching closer (if stack non-empty).

    When both moves are available, the choice is made uniformly at random.
    If only one move is legal it is taken deterministically. This guarantees
    the prefix is always valid unless ``allow_invalid`` overrides the
    depth/empty-stack guards.

    Parameters
    ----------
    max_depth:
        Maximum allowed nesting depth. The walk will not push when already at
        this depth (ensuring at least one closer is always available).
    target_length:
        Exact length of the returned prefix string.
    bracket_types:
        Number of distinct bracket pair types to use.
        1 → ``()``, 2 → ``()[]``, 3 → ``()[]{}``
    seed:
        Optional integer seed for numpy's random number generator.
    allow_invalid:
        If True, the walk may also emit an unmatched closer when the stack is
        empty, potentially producing invalid prefixes.

    Returns
    -------
    str
        A bracket prefix of length ``target_length``.
    """
    if bracket_types not in _OPENERS_BY_TYPES:
        raise ValueError(f"bracket_types must be 1, 2, or 3; got {bracket_types}")

    rng = np.random.default_rng(seed)
    openers = _OPENERS_BY_TYPES[bracket_types]

    state = ParserState()
    chars: list[str] = []

    for _ in range(target_length):
        can_push = state.depth < max_depth
        can_pop = state.depth > 0

        if allow_invalid:
            # Three possible moves: push, pop (if non-empty), invalid-close
            moves = []
            if can_push:
                moves.append("push")
            if can_pop:
                moves.append("pop")
            moves.append("invalid_close")
            move = rng.choice(moves)
        else:
            if can_push and can_pop:
                move = rng.choice(["push", "pop"])
            elif can_push:
                move = "push"
            elif can_pop:
                move = "pop"
            else:
                # max_depth == 0 edge case: nothing valid; emit opener anyway
                move = "push"

        if move == "push":
            token = str(rng.choice(openers))
        elif move == "pop":
            token = BRACKET_PAIRS[state.top_of_stack]  # type: ignore[index]
        else:  # invalid_close
            # Emit a random closer (may or may not match top)
            all_closers = [BRACKET_PAIRS[o] for o in openers]
            token = str(rng.choice(all_closers))

        chars.append(token)
        state = step_parser(state, token)

    return "".join(chars)


# ---------------------------------------------------------------------------
# Disambiguation pair generator
# ---------------------------------------------------------------------------

def generate_disambiguation_pairs(
    n_pairs: int,
    seed: int | None = None,
) -> list[tuple[str, str]]:
    """Generate pairs of prefixes with the same depth but different stack-top.

    Each pair ``(a, b)`` satisfies:
    - ``len(a) == len(b)`` (same surface length)
    - The final parser states of ``a`` and ``b`` have the same depth
    - The ``top_of_stack`` of ``a`` and ``b`` differ (so ``correct_next_closer``
      also differs)

    The pairs range from minimal (length 2, depth 1) to longer and deeper
    sequences, covering a variety of structural contexts.

    Parameters
    ----------
    n_pairs:
        Number of pairs to return.
    seed:
        Optional seed for numpy RNG used in generating longer pairs.

    Returns
    -------
    list[tuple[str, str]]
        List of ``(prefix_a, prefix_b)`` string pairs.
    """
    rng = np.random.default_rng(seed)

    # Hardcoded minimal / illustrative pairs (depth 1 and 2)
    canonical: list[tuple[str, str]] = [
        # depth 1, different top
        ("(", "["),
        ("(", "{"),
        ("[", "{"),
        # depth 2, same outer, different inner
        ("((", "(["),
        ("((", "({"),
        ("([", "({"),
        ("[(" , "[["),
        ("[(", "[{"),
        # depth 2, different outer, same inner → different tops still
        ("([(", "([["),
        ("([(", "([{"),
        # depth 3
        ("(([", "(((" ),
        ("(([", "(({"),
        ("{([", "{(("),
    ]

    pairs: list[tuple[str, str]] = []

    # First use canonical pairs (up to n_pairs)
    for pair in canonical:
        if len(pairs) >= n_pairs:
            break
        a, b = pair
        sa = compute_parser_states(a)[-1]
        sb = compute_parser_states(b)[-1]
        if (sa.valid and sb.valid
                and sa.depth == sb.depth
                and sa.top_of_stack != sb.top_of_stack):
            pairs.append(pair)

    # If more pairs needed, generate them programmatically
    openers = list(BRACKET_PAIRS.keys())
    attempts = 0
    while len(pairs) < n_pairs and attempts < 10_000:
        attempts += 1
        depth = int(rng.integers(1, 5))
        # Build two stacks of the same depth but different top
        # Choose a common base (possibly empty)
        base_depth = int(rng.integers(0, depth))
        base = [str(rng.choice(openers)) for _ in range(base_depth)]
        top_choices = rng.choice(openers, size=2, replace=False)
        stack_a = base + [str(top_choices[0])]
        stack_b = base + [str(top_choices[1])]

        # Construct prefix strings: just concatenate openers
        # (all-opener prefixes are always valid, depth == len(stack))
        prefix_a = "".join(stack_a)
        prefix_b = "".join(stack_b)

        sa = compute_parser_states(prefix_a)[-1]
        sb = compute_parser_states(prefix_b)[-1]

        if (sa.valid and sb.valid
                and sa.depth == sb.depth
                and sa.top_of_stack != sb.top_of_stack
                and (prefix_a, prefix_b) not in pairs
                and (prefix_b, prefix_a) not in pairs):
            pairs.append((prefix_a, prefix_b))

    return pairs[:n_pairs]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class DyckDataset:
    """Container for a collection of Dyck prefixes and their parser state traces.

    Attributes
    ----------
    prefixes:
        Raw bracket strings.
    parser_states:
        For each prefix, the full state trace (length ``len(prefix) + 1``).
    final_states:
        The parser state after consuming the entire prefix (last element of
        each trace). Convenience alias to avoid repeated indexing.
    """

    prefixes: list[str]
    parser_states: list[list[ParserState]]
    final_states: list[ParserState]

    # ------------------------------------------------------------------
    # Label extraction helpers
    # ------------------------------------------------------------------

    @property
    def depths(self) -> list[int]:
        """Final nesting depth for each prefix."""
        return [s.depth for s in self.final_states]

    @property
    def valid_flags(self) -> list[bool]:
        """Whether each prefix is a valid Dyck prefix."""
        return [s.valid for s in self.final_states]

    @property
    def top_of_stack_labels(self) -> list[Optional[str]]:
        """Top-of-stack opener character for each prefix (None if empty or invalid)."""
        return [s.top_of_stack for s in self.final_states]

    @property
    def correct_closer_labels(self) -> list[Optional[str]]:
        """Correct next closing bracket for each prefix (None if empty or invalid)."""
        return [s.correct_next_closer for s in self.final_states]

    def __len__(self) -> int:
        return len(self.prefixes)


# ---------------------------------------------------------------------------
# Dataset factory
# ---------------------------------------------------------------------------

def generate_dataset(
    n_samples: int,
    max_depth: int = 8,
    length_range: tuple[int, int] = (4, 20),
    bracket_types: int = 3,
    seed: int = 42,
) -> DyckDataset:
    """Generate a dataset of random Dyck prefixes with their parser state traces.

    Prefix lengths are drawn uniformly from ``[length_range[0], length_range[1]]``
    (inclusive). All prefixes are valid (no allow_invalid).

    Parameters
    ----------
    n_samples:
        Number of prefixes to generate.
    max_depth:
        Maximum nesting depth passed to :func:`generate_dyck_prefix`.
    length_range:
        ``(min_length, max_length)`` inclusive range for prefix lengths.
    bracket_types:
        Number of bracket pair types (1, 2, or 3).
    seed:
        Master seed. Each individual prefix is generated with a derived seed
        for full reproducibility.

    Returns
    -------
    DyckDataset
        Dataset containing prefixes, full state traces, and final states.
    """
    rng = np.random.default_rng(seed)
    min_len, max_len = length_range

    prefixes: list[str] = []
    all_states: list[list[ParserState]] = []
    final_states: list[ParserState] = []

    for i in range(n_samples):
        length = int(rng.integers(min_len, max_len + 1))
        # Derive a per-sample seed from the master rng so results are stable
        # regardless of execution order
        sample_seed = int(rng.integers(0, 2**31))

        prefix = generate_dyck_prefix(
            max_depth=max_depth,
            target_length=length,
            bracket_types=bracket_types,
            seed=sample_seed,
        )
        states = compute_parser_states(prefix)

        prefixes.append(prefix)
        all_states.append(states)
        final_states.append(states[-1])

    return DyckDataset(
        prefixes=prefixes,
        parser_states=all_states,
        final_states=final_states,
    )
