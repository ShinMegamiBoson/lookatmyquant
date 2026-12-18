"""Mistral 5 Nano bundle metadata. Importing this module needs neither GPU runtime."""

from .cache import PromptCache
from .tokenizer import M5Tokenizer, Tekken

FORMAT = "mistral5-nano-lamq-v1"
MIXED_FORMAT = "mistral5-nano-lamq-mixed-v1"
FORMATS = (FORMAT, MIXED_FORMAT)
MAC_PRESET = "24gb_mac"
MAC_CACHE_BYTES = 11_500_000_000
PRESETS = ("all", "32gb_5090", "24gb", MAC_PRESET, "16gb", "12gb")
VARIANTS = ("mtp_rtr2", "mtp_stock")
TIER1, TIER2 = "tier1_rtr3", "tier2_rtr2p5"
MENUS = {
    TIER1: ("rtr2p5", "rtr2p75", "rtr3", "rtr3p5"),
    TIER2: ("rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3"),
}

# Number of bits emitted at successive columns. The last symbol is in bit 0.
PERIODS = {
    "rtr1": (1,),
    "rtr1p25": (1, 1, 1, 2),
    "rtr1p5": (1, 2),
    "rtr1p75": (1, 2, 2, 2),
    "rtr2": (2,),
    "rtr2p25": (2, 2, 2, 3),
    "rtr2p5": (2, 3),
    "rtr2p75": (2, 3, 3, 3),
    "rtr3": (3,),
    "rtr3p5": (3, 4),
    "rtr4": (4,),
}

# The on-disk IDs are also the quarter-bit increments used by both kernels.
MIXED_RATES = ("rtr1", "rtr1p25", "rtr1p5", "rtr1p75", "rtr2", "rtr2p25", "rtr2p5")

__all__ = [
    "FORMAT",
    "FORMATS",
    "MIXED_FORMAT",
    "MIXED_RATES",
    "M5RuntimeMLX",
    "M5Tokenizer",
    "ModelState",
    "PromptCache",
    "Tekken",
    "load_tier",
]


def __getattr__(name):
    if name in ("M5RuntimeMLX", "ModelState", "load_tier"):
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
