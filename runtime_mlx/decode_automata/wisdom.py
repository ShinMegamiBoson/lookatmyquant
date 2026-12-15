"""Optional recovery text selected by the decoder's existing failure signals."""

from collections.abc import Iterator
from dataclasses import dataclass

_STALL_CUES = (
    (
        "\n\nMy reasoning is circling without new information. Abandon this line of attack and solve "
        "from a different angle: simplify the problem to a small concrete example, check symmetry "
        "or constraints, or invert the goal.\n"
    ),
    (
        "\n\nThe second attempt also stalled. Keep only the verified constraints, eliminate impossible "
        "candidates cleanly, verify units and edge cases once, and finalize the answer.\n"
    ),
)


@dataclass(frozen=True)
class WisdomConfig:
    enabled: bool = False
    exact_loop_cues: tuple[str, ...] = (
        (
            "\n\nRepeating the same step is not converging. Switch representation: look for a direct "
            "invariant or closed form, test a tiny boundary case (0, 1, or 2), or work backwards "
            "from the target.\n"
        ),
        (
            "\n\nThat derivation path stalled twice. Drop brute-force unrolling, list only the 2-3 "
            "verified facts so far, check bounds or parity, and commit directly to the simplest "
            "consistent result.\n"
        ),
    )
    gdn_stall_cues: tuple[str, ...] = _STALL_CUES
    router_stall_cues: tuple[str, ...] = _STALL_CUES
    param_spiral_cues: tuple[str, ...] = (
        (
            "\n\nEnumerating cases one by one is spiraling. Extract the general recurrence or invariant "
            "from the first two or three cases and apply it directly instead of continuing the list.\n"
        ),
        (
            "\n\nStop enumerating. Use the pattern already established, check one small case to confirm "
            "the formula, and conclude directly.\n"
        ),
    )
    macro_cycle_cues: tuple[str, ...] = (
        (
            "\n\nI am revisiting an approach I already tried. Summarize what that attempt ruled out in "
            "one sentence, then test a genuinely distinct hypothesis or check the core assumption I "
            "took for granted.\n"
        ),
        (
            "\n\nDo not restart the derivation again. Compare the concrete evidence already gathered, "
            "verify the decisive constraint once, and commit to the answer.\n"
        ),
    )
    pivot_storm_cues: tuple[str, ...] = (
        (
            "\n\nStop second-guessing from scratch. Isolate the single concrete assumption or calculation "
            "where the competing answers disagree, check that one point directly against the original "
            "constraints, and lock in whichever survives.\n"
        ),
        (
            "\n\nEnough back-and-forth. Pick the candidate best supported by direct verification, check "
            "its format and edge cases once, and output it cleanly.\n"
        ),
    )
    timed_warn_cue: str = (
        "\n\nBudget is tight: do not start a new derivation. Take the best-verified result so far, "
        "run one quick sanity check on its sign, units, and requested format, and finish cleanly.\n"
    )


_DETECTOR_MODES = {
    "exact_periodic": "exact_loop",
    "windowed_ngram": "exact_loop",
    "gdn_state_stall": "gdn_stall",
    "router_state_stall": "router_stall",
    "parametric_spiral": "param_spiral",
    "macro_cycle": "macro_cycle",
    "pivot_storm": "pivot_storm",
    "timed_budget_warn": "timed_warn",
}
_MODES = tuple(dict.fromkeys(_DETECTOR_MODES.values()))


def wisdom_mode(mode: str) -> str | None:
    return mode if mode in _MODES else _DETECTOR_MODES.get(mode)


def wisdom_cue_key(mode: str, strike_index: int) -> str:
    """Alphabet entry for a canonical wisdom mode."""
    if mode == "timed_warn":
        return "wisdom_timed_warn"
    return f"wisdom_{mode}_{int(strike_index >= 1)}"


def select_wisdom_cue(cfg: WisdomConfig, mode: str, strike_index: int) -> str | None:
    """Return the first cue on strike zero and the final cue on subsequent strikes."""
    canonical = wisdom_mode(mode)
    if not cfg.enabled or canonical is None:
        return None
    if canonical == "timed_warn":
        return cfg.timed_warn_cue or None
    cues = getattr(cfg, f"{canonical}_cues")
    if not cues:
        return None
    return cues[-1 if strike_index >= 1 else 0] or None


def wisdom_cues(cfg: WisdomConfig) -> Iterator[tuple[str, str]]:
    """Yield the nonempty tokenization inputs in stable mode and strike order."""
    for mode in _MODES:
        for strike in (0,) if mode == "timed_warn" else (0, 1):
            cue = select_wisdom_cue(cfg, mode, strike)
            if cue:
                yield wisdom_cue_key(mode, strike), cue
