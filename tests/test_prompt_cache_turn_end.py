from runtime_mlx.runtime import match_prompt, prefill_checkpoints, store_prompt


class _Cache:
    """Exact-prefix cache keyed by model_key, like the server's prompt cache."""

    def __init__(self):
        self.entries = {}

    def store(self, ids, state, model_key):
        self.entries[model_key] = (list(ids), state)

    def match(self, ids, model_key):
        hit = self.entries.get(model_key)
        return hit if hit is not None and list(ids[:len(hit[0])]) == hit[0] else None


EOS = 9
HISTORY = [1, 2, 3, 4, EOS]          # system + user turns, each closed by <|im_end|>
GEN_HEADER = [5, 6, 7]               # "<|im_start|>assistant\n"


def test_turn_end_snapshot_is_a_conversation_entry_not_a_header():
    prompt = HISTORY + GEN_HEADER
    turn_end = len(HISTORY)
    assert list(prefill_checkpoints(0, len(prompt), None, turn_end=turn_end)) == [turn_end]
    cache = _Cache()
    store_prompt(cache, prompt, "m", turn_end, "state", header=False)
    assert set(cache.entries) == {"m"}


def test_stopped_reply_then_new_user_message_reuses_the_history():
    cache = _Cache()
    first = HISTORY + GEN_HEADER
    store_prompt(cache, first, "m", len(HISTORY), "state", header=False)
    # The reply was stopped, so the client sends the history plus a new user turn and no assistant turn.
    second = HISTORY + [8, 8, EOS] + GEN_HEADER
    hit = match_prompt(cache, second, "m", None)
    assert hit is not None and len(hit[0]) == len(HISTORY)


def test_default_header_rule_is_unchanged():
    cache = _Cache()
    prompt = HISTORY + GEN_HEADER
    store_prompt(cache, prompt, "m", 3, "header")
    store_prompt(cache, prompt, "m", len(prompt) - 1, "last")
    assert cache.entries["m|header"][1] == "header" and cache.entries["m"][1] == "last"
