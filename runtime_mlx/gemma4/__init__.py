"""Device-independent metadata for the Gemma 4 26B-A4B pack."""

FORMAT = "gemma4-26b-lamq-mixed-v1"
TARGET = "google/gemma-4-26B-A4B-it"
ASSISTANT = TARGET + "-assistant"
SLIDING = "sliding_attention"
FULL = "full_attention"
GLOBAL_LAYERS = (5, 11, 17, 23, 29)
SMOKE_LAYERS = (0, 5)
BOS = 2
EOS = (1, 106, 50)
VERIFY_K = 4
PERIODS = {
    "rtr1p75": (1, 2, 2, 2),
    "rtr2": (2,),
    "rtr2p25": (2, 2, 2, 3),
    "rtr2p5": (2, 3),
    "rtr2p75": (2, 3, 3, 3),
    "rtr3": (3,),
    "rtr3p5": (3, 4),
}
TRELLIS_RATES = tuple(PERIODS)
PRESETS = ("all", "8gb_mac", "6gb", "4gb")
DRAFTER_VARIANTS = ("assistant_q4", "assistant_bf16")
VISION_VARIANTS = ("bf16", "5.5bpw", "4.0bpw", "2.5bpw")


def __getattr__(name):
    if name == "G4RuntimeMLX":
        from .model import G4RuntimeMLX

        return G4RuntimeMLX
    if name == "G4Session":
        from .session import G4Session

        return G4Session
    raise AttributeError(name)
