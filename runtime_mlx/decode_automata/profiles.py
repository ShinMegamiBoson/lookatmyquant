"""Model-native control tokens and decoding policy shared by all runtimes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .adaptive_sampler import AdaptiveSamplingConfig
from .belief_monitor import BeliefMonitorConfig
from .state_graph import StateGraphConfig
from .wisdom import WisdomConfig

_QWEN_EXIT = "\n\nI will stop thinking here and give the final answer concisely.\n</think>\n\n"
CYCLE_CONTRASTIVE_STRENGTH = -1.5
THINK_CUE_BOUNDARY_WINDOW = 64


@dataclass(frozen=True)
class LoopDetectorConfig:
    exact_periodic_enabled: bool = True
    periodic_min_period: int = 4
    periodic_max_period: int = 384
    periodic_min_reps: int = 3
    periodic_min_span: int = 48
    ngram_24_hits: int = 4
    ngram_24_window: int = 2048
    ngram_32_hits: int = 3
    ngram_32_window: int = 2048
    macro_32_hits: int = 4
    macro_32_window: int = 8192
    param_line_hits: int = 10
    param_line_window: int = 16
    param_min_line_chars: int = 24
    param_min_think_toks: int = 4096
    max_entropy_for_soft_loop: float | None = 1.25
    ngram_non_overlapping: bool = False
    novelty_window: int = 256
    novelty_history: int = 2048
    max_novelty_for_soft_loop: float | None = None
    entropy_ema_ratio: float | None = None
    entropy_ema_alpha: float = 0.02
    entropy_floor: float = 0.28
    gdn_tap_stride: int = 32
    gdn_drift_threshold: float | None = None
    gdn_drift_consec_taps: int = 4
    gdn_drift_min_think_toks: int = 2048
    router_tap_stride: int = 0
    router_drift_threshold: float | None = None
    router_drift_consec_taps: int = 4
    router_drift_min_think_toks: int = 2048


@dataclass(frozen=True)
class PivotGuardConfig:
    enabled: bool = True
    window_tokens: int = 180
    cooldown_trigger_hits: int = 4
    cooldown_bias: float = -4.0
    cooldown_steps: int = 48
    storm_trigger_hits: int = 8
    storm_min_think_toks: int = 4096


@dataclass(frozen=True)
class TimedBudgetConfig:
    enabled: bool = False
    warn_margin_toks: int = 640
    warn_boundary_window: int = THINK_CUE_BOUNDARY_WINDOW
    warn_cue_text: str = "\nWrap up now and state the concise final answer.\n"
    hard_margin_toks: int = 256
    concise_exit_bridge_text: str = "\nState the concise final answer next."
    final_runway_margin_toks: int = 64
    final_boundary_window: int = 16
    final_cue_text: str = "\n\nTherefore, the final answer is: "
    # Keep v5's checkpoint at the reasoning close, even if a text header follows.
    checkpoint_at_think_close: bool = False


@dataclass(frozen=True)
class StackMachineConfig:
    enabled: bool = True
    max_depth: int = 3
    checkpoint_interval_toks: int = 1024
    max_rewinds: int = 2
    min_rewind_backtrack_toks: int = 96
    post_rewind_temp_delta: float = 0.15
    post_rewind_temp_steps: int = 32
    ban_aborted_first_token: bool = True
    append_only_fallback: bool = False
    first_checkpoint_toks: int = 384
    max_rewind_span_toks: int = 2048
    max_exit_rewind_span_toks: int = 1024
    min_exit_frame_toks: int = 512
    strike_decay_clean_toks: int = 0
    max_total_rewinds: int = 0
    multiscale_retention: bool = False
    staircase_backoff: bool = False
    deep_rewind_max_span_toks: int = 2048
    max_frame_retries: int = 999
    contrastive_bias_enabled: bool = False
    contrastive_bias_strength: float = -2.0
    contrastive_bias_steps: int = 64
    contrastive_bias_top_k: int = 24
    compressed_failure_breadcrumb: bool = False
    failure_breadcrumb_max_tokens: int = 14
    fork_checkpointing: bool = False
    min_fork_interval_toks: int = 512
    fork_entropy_ratio: float = 1.25
    fork_entropy_min_abs: float = 0.65
    fork_score_threshold: float | None = None
    progress_gated_rewinds: bool = False
    min_forward_progress_toks: int = 512
    max_zero_progress_rewinds: int = 2


@dataclass(frozen=True)
class ModelAutomatonProfile:
    name: str
    model_family: str
    has_recurrent_state: bool = True
    think_open: str = "<think>"
    think_close: str = "</think>"
    forced_think_exit_text: str = _QWEN_EXIT
    forbidden_in_think_tags: tuple[str, ...] = ("</tool_response>", "<tool_call>")
    indent_cap_spaces: int | None = 12
    tag_lockdown: bool = True
    post_think_guard: bool = True
    post_think_pivot_bias: float = -4.0
    post_think_soft_cap: int | None = 3072
    phase_scoped_code_penalty: bool = True
    pivot_guard: PivotGuardConfig = PivotGuardConfig()
    loop_detector: LoopDetectorConfig = LoopDetectorConfig()
    soft_exit_margin_toks: int = 1024
    stack: StackMachineConfig = StackMachineConfig()
    inject_on_exact_loop: str = "\n\nI'll return to the last result and try a different step.\n"
    inject_on_param_spiral: str = "\n\nThe pattern is clear. I'll use its general form.\n"
    inject_on_macro_cycle: str = "\n\nI have already considered that approach. From the last result,\n"
    inject_on_pivot_storm: str = "\n\nI'll use the evidence so far and finish the derivation.\n"
    inject_on_force_exit: str = _QWEN_EXIT
    exit_on_post_solution_pivot: bool = False
    prose_repeat_bias: float = 0.0
    soft_nudge_first_when_penalized: bool = False
    soft_nudge_penalty_delta: float = 0.4
    soft_nudge_temp_delta: float = 0.10
    soft_nudge_steps: int = 96
    post_think_max_recoveries: int = 0
    post_think_recovery_penalty: float = 1.2
    post_think_checkpoint_interval_toks: int = 256
    post_think_recovery_cue: str = "\n\nTo summarize concisely, the final answer is:\n"
    inject_on_gdn_stall: str = (
        "\n\nI'm circling without making progress. I'll try a genuinely different angle.\n"
    )
    soft_budget_rewind_on_repeat: bool = False
    inject_on_router_stall: str = (
        "\n\nI'm circling without making progress. I'll try a genuinely different angle.\n"
    )
    timed_budget: TimedBudgetConfig = TimedBudgetConfig()
    state_graph: StateGraphConfig = field(default_factory=StateGraphConfig)
    tree_search_enabled: bool = False
    inject_on_state_graph_cycle: str = (
        "\n\nThat line of reasoning is circling back; I will try a different approach from here.\n"
    )
    belief_monitor: BeliefMonitorConfig = field(default_factory=BeliefMonitorConfig)
    state_graph_observe_only: bool = False
    adaptive_sampling: AdaptiveSamplingConfig = field(default_factory=AdaptiveSamplingConfig)
    wisdom: WisdomConfig = field(default_factory=WisdomConfig)

    @property
    def final_loop_detector(self):
        """Guard the visible answer with contiguous periods and five confirmed prose copies."""
        return replace(
            self.loop_detector,
            exact_periodic_enabled=True,
            ngram_24_hits=5,
            ngram_24_window=1024,
            ngram_32_hits=0,
            macro_32_hits=0,
            param_line_hits=0,
            max_entropy_for_soft_loop=None,
            max_novelty_for_soft_loop=0.40 if self.loop_detector.ngram_non_overlapping else None,
        )


_QWEN = ModelAutomatonProfile("qwen35_4b_stack", "qwen35")
_Q35 = replace(
    _QWEN,
    indent_cap_spaces=24,
    soft_exit_margin_toks=2048,
    loop_detector=replace(_QWEN.loop_detector, ngram_32_hits=0, macro_32_hits=6),
    stack=replace(_QWEN.stack, max_depth=4, max_rewinds=3),
)
_V4 = replace(
    _Q35,
    name="qwen35_4b_v4",
    loop_detector=replace(
        _Q35.loop_detector,
        ngram_non_overlapping=True,
        max_novelty_for_soft_loop=0.38,
        max_entropy_for_soft_loop=0.85,
        entropy_ema_ratio=0.90,
        gdn_drift_threshold=0.0005,
    ),
    stack=replace(
        _Q35.stack,
        max_total_rewinds=8,
        strike_decay_clean_toks=2048,
        multiscale_retention=True,
        staircase_backoff=True,
        deep_rewind_max_span_toks=8192,
        max_frame_retries=1,
        contrastive_bias_enabled=True,
    ),
    soft_nudge_first_when_penalized=True,
    post_think_max_recoveries=1,
    soft_budget_rewind_on_repeat=True,
)
_OFF = LoopDetectorConfig(
    exact_periodic_enabled=False,
    ngram_24_hits=0,
    ngram_32_hits=0,
    macro_32_hits=0,
    param_line_hits=0,
)
_STOCK = replace(
    _QWEN,
    name="stock",
    indent_cap_spaces=None,
    tag_lockdown=False,
    post_think_guard=False,
    post_think_soft_cap=None,
    phase_scoped_code_penalty=False,
    pivot_guard=PivotGuardConfig(enabled=False),
    loop_detector=_OFF,
    stack=StackMachineConfig(enabled=False),
    soft_exit_margin_toks=0,
)
_FSM = replace(
    _Q35, name="qwen35_4b_fsm", stack=replace(_Q35.stack, enabled=False, append_only_fallback=True)
)
_Q4 = replace(
    _QWEN,
    name="qwen4_35b_a3b",
    model_family="qwen4",
    indent_cap_spaces=None,
    loop_detector=replace(_QWEN.loop_detector, ngram_24_hits=3, param_line_hits=0),
    prose_repeat_bias=-0.5,
)
_INKLING_EXIT = "<|end_message|><|message_model|><|content_text|>"
_INKLING = replace(
    _QWEN,
    name="inkling_2_mini",
    model_family="inkling2",
    soft_exit_margin_toks=512,
    indent_cap_spaces=None,
    think_open="<|content_thinking|>",
    think_close="<|end_message|>",
    forced_think_exit_text=_INKLING_EXIT,
    inject_on_force_exit=_INKLING_EXIT,
    forbidden_in_think_tags=(),
    pivot_guard=PivotGuardConfig(enabled=False),
    loop_detector=replace(
        _QWEN.loop_detector, ngram_24_hits=3, ngram_32_hits=0, macro_32_hits=0, param_line_hits=0
    ),
)
_Q3 = replace(
    _QWEN,
    name="qwen3_8b",
    model_family="qwen3",
    has_recurrent_state=False,
    indent_cap_spaces=None,
    exit_on_post_solution_pivot=True,
    pivot_guard=replace(_QWEN.pivot_guard, cooldown_trigger_hits=3, storm_trigger_hits=6),
)
_LEGACY_PROFILES = (_STOCK, _FSM, _Q35, _Q4, _INKLING, _Q3)


def _upgrade_v5(base, *, router_stride=0):
    return replace(
        base,
        name=base.name + "_v5",
        loop_detector=replace(
            base.loop_detector,
            ngram_non_overlapping=True,
            max_novelty_for_soft_loop=_V4.loop_detector.max_novelty_for_soft_loop,
            max_entropy_for_soft_loop=_V4.loop_detector.max_entropy_for_soft_loop,
            entropy_ema_ratio=_V4.loop_detector.entropy_ema_ratio,
            router_tap_stride=router_stride,
        ),
        stack=replace(
            base.stack,
            max_total_rewinds=10,
            strike_decay_clean_toks=_V4.stack.strike_decay_clean_toks,
            multiscale_retention=True,
            staircase_backoff=True,
            deep_rewind_max_span_toks=_V4.stack.deep_rewind_max_span_toks,
            max_frame_retries=_V4.stack.max_frame_retries,
            contrastive_bias_enabled=True,
            compressed_failure_breadcrumb=True,
            fork_checkpointing=True,
            progress_gated_rewinds=True,
        ),
        soft_nudge_first_when_penalized=True,
        post_think_max_recoveries=1,
        soft_budget_rewind_on_repeat=True,
    )


_V5 = replace(_upgrade_v5(_V4), name="qwen35_4b_v5")
_Q4_V5 = _upgrade_v5(_Q4, router_stride=32)
_INKLING_V5 = _upgrade_v5(_INKLING, router_stride=32)
_V5_PROFILES = (_V5, _Q4_V5, _INKLING_V5, _upgrade_v5(_Q3))
_TIMED = TimedBudgetConfig(enabled=True)
_GRAPH = StateGraphConfig(enabled=True)
_INKLING_GRAPH = replace(
    _INKLING_V5,
    name="inkling_2_mini_graph_rewind",
    state_graph=_GRAPH,
    stack=replace(_INKLING_V5.stack, contrastive_bias_strength=CYCLE_CONTRASTIVE_STRENGTH),
)
_Q4_TIMED = replace(
    _Q4_V5,
    pivot_guard=PivotGuardConfig(enabled=False),
    timed_budget=TimedBudgetConfig(
        enabled=True, warn_margin_toks=8192, hard_margin_toks=4096, final_runway_margin_toks=256
    ),
)
_MONITOR_PROFILES = (
    replace(_INKLING_V5, name="inkling_2_mini_timed", timed_budget=_TIMED),
    _INKLING_GRAPH,
    replace(_INKLING_GRAPH, name="inkling_2_mini_graph_timed", timed_budget=_TIMED),
    replace(
        _Q4_TIMED,
        name="qwen4_35b_a3b_graph_timed",
        state_graph=StateGraphConfig(
            enabled=True, block_size=256, horizon_blocks=32, min_blocks_before_check=96,
            overlap_threshold=0.45, trigger_revisits=10, trigger_streak=5,
        ),
        stack=replace(
            _Q4_V5.stack, max_rewinds=3, max_rewind_span_toks=8192, deep_rewind_max_span_toks=16384
        ),
    ),
    replace(
        _Q4_TIMED,
        name="qwen4_35b_a3b_belief_monitor",
        state_graph=StateGraphConfig(
            enabled=True, block_size=128, horizon_blocks=32, min_blocks_before_check=24,
            overlap_threshold=0.45, trigger_revisits=999, trigger_streak=999,
        ),
        state_graph_observe_only=True,
        belief_monitor=BeliefMonitorConfig(enabled=True),
    ),
)
_Q35_08B_V5 = replace(
    _V5,
    name="qwen35_08b_v5",
)
_Q35_08B_MIN_P = AdaptiveSamplingConfig(enabled=True, min_p=0.06)
_Q35_08B_EDT = replace(_Q35_08B_MIN_P, edt_enabled=True, answer_temp_scale=0.5)
_Q35_08B_DRY_DRIFT = {
    "dry_multiplier": 0.8, "drift_warn_threshold": 0.0012, "drift_hard_threshold": 0.0003,
    "drift_temp_gain": 0.35, "drift_dry_boost": 1.0,
}
_SMALL_PROFILES = (
    _Q35_08B_V5,
    replace(_Q35_08B_V5, name="qwen35_08b_v5_edt_minp", adaptive_sampling=_Q35_08B_EDT),
    replace(
        _Q35_08B_V5, name="qwen35_08b_v5_minp_cool",
        adaptive_sampling=AdaptiveSamplingConfig(enabled=True, answer_temp_scale=0.5, min_p=0.08),
    ),
    replace(
        _Q35_08B_V5, name="qwen35_08b_v5_minp_drift",
        adaptive_sampling=AdaptiveSamplingConfig(
            enabled=True, answer_temp_scale=0.5, min_p=0.08,
            drift_warn_threshold=0.0008, drift_hard_threshold=0.0003, drift_temp_gain=0.30,
        ),
    ),
    replace(
        _Q35_08B_V5, name="qwen35_08b_v5_dry_drift",
        adaptive_sampling=replace(_Q35_08B_MIN_P, **_Q35_08B_DRY_DRIFT),
    ),
    replace(
        _Q35_08B_V5, name="qwen35_08b_v5_adaptive_full",
        adaptive_sampling=replace(_Q35_08B_EDT, **_Q35_08B_DRY_DRIFT),
    ),
)
_Q35_4B_ADAPTIVE_CFG = AdaptiveSamplingConfig(
    enabled=True,
    edt_enabled=True,
    edt_t_min=0.25,
    edt_h_low=0.15,
    edt_h_high=1.50,
    edt_gamma=0.8,
    answer_temp_scale=0.8,
    min_p=0.05,
    drift_warn_threshold=0.0020,
    drift_hard_threshold=0.0005,
    drift_temp_gain=0.25,
)

_PROFILES = {p.name: p for p in (
    *_LEGACY_PROFILES, _V4, *_V5_PROFILES, *_MONITOR_PROFILES, *_SMALL_PROFILES,
    replace(_V5, name="qwen35_4b_v5_adaptive", adaptive_sampling=_Q35_4B_ADAPTIVE_CFG),
    replace(_V5, name="qwen35_4b_v5_wisdom", wisdom=WisdomConfig(enabled=True)),
    replace(_Q35_08B_V5, name="qwen35_08b_v5_wisdom", wisdom=WisdomConfig(enabled=True)),
)}
AUTOMATON_PROFILE_CHOICES = ("off", "auto", *_PROFILES)


def list_profiles() -> tuple[str, ...]:
    """Return all available single-stream policies."""
    return tuple(_PROFILES)


def get_profile(name: str) -> ModelAutomatonProfile:
    if name == "qwen35_4b":
        return _Q35
    try:
        return _PROFILES[name]
    except KeyError:
        raise ValueError(
            f"Unknown automaton profile {name!r}. Available: {', '.join(_PROFILES)}"
        ) from None


_AUTO_PROFILES = {
    "qwen35": "qwen35_4b_v5",
    "qwen4": "qwen4_35b_a3b_v5",
    "inkling2": "inkling_2_mini_v5",
    "qwen3": "qwen3_8b_v5",
}


def resolve_automaton_profile(
    name: str | ModelAutomatonProfile | None, *, model_family: str = ""
) -> ModelAutomatonProfile | None:
    """Resolve a release profile against the loaded model's family."""
    if name is None or name == "off":
        return None
    family = "inkling2" if model_family == "inkling" else model_family
    if name == "auto":
        if family not in _AUTO_PROFILES:
            raise ValueError(f"No automatic automaton profile for model family {model_family!r}")
        name = _AUTO_PROFILES[family]
    profile = name if isinstance(name, ModelAutomatonProfile) else get_profile(name)
    if family and profile.name != "stock" and profile.model_family != family:
        raise ValueError(f"Automaton profile {profile.name!r} requires {profile.model_family}, got {family!r}")
    return profile
