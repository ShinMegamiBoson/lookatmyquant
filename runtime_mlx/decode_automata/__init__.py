"""Hardware-independent model-profiled decoding automata."""

from .adaptive_sampler import (
    AdaptiveDryTracker,
    AdaptiveSamplingConfig,
    SamplingDirective,
    compute_drift_stagnation,
    compute_edt_temperature,
)
from .alphabet import CompiledAlphabet, compile_alphabet
from .belief_monitor import BeliefMonitor, BeliefMonitorConfig
from .profiles import (
    AUTOMATON_PROFILE_CHOICES,
    LoopDetectorConfig,
    ModelAutomatonProfile,
    PivotGuardConfig,
    StackMachineConfig,
    TimedBudgetConfig,
    get_profile,
    list_profiles,
    resolve_automaton_profile,
)
from .router import RouterDriftTap
from .state_graph import CycleHit, ReasoningStateGraph, StateGraphConfig
from .transducer import (
    AutomatonAction,
    CacheOp,
    CacheOpKind,
    RowAutomaton,
)
from .wisdom import WisdomConfig, select_wisdom_cue

__all__ = [
    "AUTOMATON_PROFILE_CHOICES",
    "AdaptiveDryTracker",
    "AdaptiveSamplingConfig",
    "AutomatonAction",
    "BeliefMonitor",
    "BeliefMonitorConfig",
    "CacheOp",
    "CacheOpKind",
    "CompiledAlphabet",
    "CycleHit",
    "LoopDetectorConfig",
    "ModelAutomatonProfile",
    "PivotGuardConfig",
    "ReasoningStateGraph",
    "RouterDriftTap",
    "RowAutomaton",
    "SamplingDirective",
    "StackMachineConfig",
    "StateGraphConfig",
    "TimedBudgetConfig",
    "WisdomConfig",
    "compile_alphabet",
    "compute_drift_stagnation",
    "compute_edt_temperature",
    "get_profile",
    "list_profiles",
    "resolve_automaton_profile",
    "select_wisdom_cue",
]
