"""Host-side row decoding and pinned expert storage for CUDA."""

import os
from time import perf_counter

import numpy as np
import torch

from deepseek_v41 import disk_stores as base
from deepseek_v41.disk_stores import EngramLayout, _read_shard, _rows


class NgramHashState(torch.nn.Module):
    """Use the official forward (including dead image spans) with a cached vocabulary."""

    def __init__(self, args, layout=None, tokenizer=None, token_map=None):
        torch.nn.Module.__init__(self)
        self.layout = layout = layout or EngramLayout.from_args(args)
        ids = torch.as_tensor(base.compressed_token_map(tokenizer, token_map))
        n = int(ids.max()) + 1
        if (
            ids.ndim != 1
            or int(ids.min()) < 0
            or n != args.engram_compressed_vocab_size
        ):
            raise ValueError(
                f"compressed vocabulary has {n} ids, expected {args.engram_compressed_vocab_size}"
            )
        self.pad_id = int(ids[args.engram_pad_id])
        primes = torch.tensor(layout.primes, dtype=torch.long)
        flat = primes.flatten(1)
        self.register_buffer("primes", primes, persistent=False)
        self.register_buffer("offsets", flat.cumsum(1) - flat, persistent=False)
        self.register_buffer(
            "multipliers",
            torch.from_numpy(
                base.compute_hash_multipliers(
                    layout.layer_ids, layout.max_ngram_size, n
                )
            ),
            persistent=False,
        )
        self.register_buffer("token_map", ids, persistent=False)
        self.register_buffer(
            "cache",
            torch.empty(args.max_batch_size, args.max_seq_len, dtype=torch.long),
            persistent=False,
        )

    DEAD = -1

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """token_mask: [B, L], False for tokens that take no part in an n-gram (image spans).
        Returns the hash ids, shaped [B, L, n_engram_layers, n_hash_cols]."""
        batch, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, self.DEAD)
        self.cache[:batch, start_pos : start_pos + seqlen] = compressed

        positions = torch.arange(
            start_pos, start_pos + seqlen, device=input_ids.device
        ).expand(batch, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = self.cache[:batch].gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)  # [B, L, max_ngram_size]

        # XOR the multiplied ids together one lookback at a time, so the running value after step i
        # is the hash of the (i+1)-gram; each lands in its own prime-sized bucket range
        products = (
            tokens.unsqueeze(2) * self.multipliers
        )  # [B, L, n_engram_layers, max_ngram_size]
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class DiskEmbedStore(base.DiskEmbedStore):
    def lookup(self, input_ids):
        ids = torch.as_tensor(input_ids).long().cpu()
        keys, inverse = torch.unique(ids, return_inverse=True)
        if not keys.numel():
            return torch.empty((*ids.shape, self.dim), dtype=torch.bfloat16)
        if keys[0] < 0 or keys[-1] >= self.vocab:
            raise IndexError("embedding id out of range")
        start = perf_counter()
        data = _rows(self.fd, self.dim * 2, keys.tolist())
        self._account(start, len(data))
        return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).view(
            -1, self.dim
        )[inverse]

    __call__ = lookup


class DiskEngramStore(base.DiskEngramStore):
    def lookup(self, hash_ids):
        ids = torch.as_tensor(hash_ids).long().cpu()
        keys, inverse = torch.unique(ids, return_inverse=True)
        if not keys.numel():
            return torch.empty((*ids.shape, self.dim), dtype=torch.bfloat16)
        if keys[0] < 0 or keys[-1] >= self.count:
            raise IndexError("Engram row out of range")
        keys = keys.tolist()
        raw, scales = self._read_batch(keys, ids.size(1) if ids.ndim >= 3 else 1)
        s = torch.frombuffer(bytearray(scales), dtype=torch.float8_e8m0fnu).view(
            -1, self.s_bytes
        )
        w = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, self.w_bytes)
        if self.fmt == "fp4":
            from .arch import dequant_mxfp4

            rows = dequant_mxfp4(w, s)
        else:
            rows = (
                w.view(torch.float8_e4m3fn).float().view(len(keys), -1, 32)
                * s.float()[..., None]
            ).flatten(1)
        return rows.bfloat16()[inverse]

    __call__ = lookup


class UnifiedExpertLRU(base.UnifiedExpertLRU):
    def _backing(self, source):
        if isinstance(source, torch.Tensor):
            if source.device.type != "cpu" or not source.is_contiguous():
                raise ValueError("backing tensor must be contiguous host memory")
            data = source.view(torch.uint8).flatten()
            size = data.numel()
            if (
                self.host_ram_cache
                and torch.cuda.is_available()
                and not data.is_pinned()
            ):
                data = data.pin_memory()
        else:
            size = os.stat(source).st_size
            if self.host_ram_cache:
                try:
                    data = torch.empty(
                        size, dtype=torch.uint8, pin_memory=torch.cuda.is_available()
                    )
                except RuntimeError:
                    data = torch.empty(size, dtype=torch.uint8)
                view = memoryview(data.numpy()).cast("B")
                with open(source, "rb", buffering=0) as f:
                    _read_shard(f, view)
                    try:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except (AttributeError, OSError):
                        pass
            else:
                data = None
        return data, size

    def _buffer(self, raw):
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)

    def get_many(self, layer_id, wanted):
        """Retain all routed records for one launch, even if the batch exceeds capacity."""
        active = np.unique(wanted.detach().cpu().numpy())
        active = active[active != -1]
        if not len(active):
            return None, ()
        count = self.sources[layer_id][2]
        if active[0] < 0 or active[-1] >= count:
            raise IndexError(layer_id)
        ix = active + self.starts[layer_id]
        records = self.entries[ix]
        pointers = np.zeros(count, dtype=np.int64)
        pointers[active] = self.addresses[ix]
        hot = pointers[active] != 0
        hits = int(hot.sum())
        self.hits += hits
        self.recency[ix[hot]] = self.clock + np.arange(hits)
        self.clock += hits
        # Only genuinely cold records require individual disk reads/uploads.
        for j in np.flatnonzero(~hot):
            e = int(active[j])
            records[j] = self.get(layer_id, e)
            pointers[e] = records[j].data_ptr()
        return torch.from_numpy(pointers).to(wanted.device), tuple(records)
