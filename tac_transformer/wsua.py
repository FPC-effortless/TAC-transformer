from __future__ import annotations

from math import exp, log
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


WSUA_DEFAULT_HALF_LIVES = (13.35, 128.0, 2048.0, 32768.0)


class WSUASequenceMixer(nn.Module):
    """Causal synaptic relational mixer with bounded, multi-rate fast weights.

    The state is one bounded feature-association matrix per head and retention
    timescale. A token reads the prior state, optionally performs one bounded
    relational re-read, then applies independent erase and write updates.

    This is a WSUA-derived research candidate, not a recovered WD-1 port or a
    claim that the original WUA associative matrix has been reused.
    """

    def __init__(self, config) -> None:
        super().__init__()
        if not config.causal:
            raise ValueError("WSUA requires causal=True")
        if config.n_heads < 1 or config.d_model % config.n_heads != 0:
            raise ValueError("WSUA requires d_model divisible by positive n_heads")

        half_lives = tuple(float(value) for value in config.wsua_timescales)
        if not half_lives or any(value <= 0.0 for value in half_lives):
            raise ValueError("wsua_timescales must contain positive half-life values")
        if any(right <= left for left, right in zip(half_lives, half_lives[1:])):
            raise ValueError("wsua_timescales must be strictly increasing")

        self.d_model = int(config.d_model)
        self.n_heads = int(config.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_timescales = len(half_lives)
        self.detach_carried_state = bool(config.detach_identity_state)

        # The query projection is also the write-address projection. Erasure
        # has its own address projection and its own gate.
        self.query_write_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.value_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.erase_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.relation_proj = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.gate_proj = nn.Linear(
            self.d_model,
            self.n_heads * self.n_timescales * 2,
            bias=True,
        )
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dropout = nn.Dropout(float(config.dropout))

        decay_values = [exp(log(0.5) / half_life) for half_life in half_lives]
        decay_logits = [log(value / (1.0 - value)) for value in decay_values]
        self.retention_logits = nn.Parameter(torch.tensor(decay_logits, dtype=torch.float32))
        self.timescale_logits = nn.Parameter(
            torch.zeros(self.n_heads, self.n_timescales, dtype=torch.float32)
        )
        self.hop_gamma_logits = nn.Parameter(
            torch.full((self.n_heads,), log(0.15 / 0.85), dtype=torch.float32)
        )
        self.hop2_gate_logits = nn.Parameter(
            torch.full((self.n_heads,), -2.0, dtype=torch.float32)
        )

        with torch.no_grad():
            gate_bias = self.gate_proj.bias.view(
                self.n_heads, self.n_timescales, 2
            )
            gate_bias[..., 0].fill_(-2.0)  # erase gate
            gate_bias[..., 1].fill_(-1.0)  # write gate

    def _empty_state(self, hidden: Tensor, state_dtype: torch.dtype) -> Tensor:
        batch_size = hidden.shape[0]
        return torch.zeros(
            batch_size,
            self.n_heads,
            self.n_timescales,
            self.head_dim,
            self.head_dim,
            device=hidden.device,
            dtype=state_dtype,
        )

    def forward(
        self,
        hidden: Tensor,
        previous_synapses: Optional[Tensor] = None,
        *,
        update_state: bool = True,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        if hidden.ndim != 3 or hidden.shape[-1] != self.d_model:
            raise ValueError(
                f"hidden must have shape (batch, sequence, {self.d_model})"
            )
        if hidden.shape[1] < 1:
            raise ValueError("WSUA requires a non-empty sequence")

        batch_size, seq_len, _ = hidden.shape
        # Keep persistent fast weights in FP32 under mixed-precision execution.
        state_dtype = (
            torch.float32
            if hidden.dtype in (torch.float16, torch.bfloat16)
            else hidden.dtype
        )
        expected_shape = (
            batch_size,
            self.n_heads,
            self.n_timescales,
            self.head_dim,
            self.head_dim,
        )
        if previous_synapses is None:
            synapses = self._empty_state(hidden, state_dtype)
        else:
            if tuple(previous_synapses.shape) != expected_shape:
                raise ValueError(
                    f"previous_synapses must have shape {expected_shape}, "
                    f"got {tuple(previous_synapses.shape)}"
                )
            synapses = previous_synapses.to(
                device=hidden.device,
                dtype=state_dtype,
            )
            if self.detach_carried_state:
                synapses = synapses.detach()

        query_write = self.query_write_proj(hidden)
        values = self.value_proj(hidden)
        erase_keys = self.erase_proj(hidden)
        gates = torch.sigmoid(self.gate_proj(hidden)).view(
            batch_size,
            seq_len,
            self.n_heads,
            self.n_timescales,
            2,
        )

        query_write = F.normalize(
            query_write.view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2),
            dim=-1,
            eps=1e-6,
        ).to(state_dtype)
        values = (
            values.view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
            .to(state_dtype)
        )
        erase_keys = F.normalize(
            erase_keys.view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2),
            dim=-1,
            eps=1e-6,
        ).to(state_dtype)
        gates = gates.permute(0, 2, 1, 3, 4).to(state_dtype)

        retention = torch.sigmoid(self.retention_logits).to(state_dtype)
        retention_view = retention.view(1, 1, self.n_timescales, 1, 1)
        scale_weights = F.softmax(self.timescale_logits, dim=-1).to(state_dtype)
        hop_gamma = torch.sigmoid(self.hop_gamma_logits).to(state_dtype)
        hop2_gate = torch.sigmoid(self.hop2_gate_logits).to(state_dtype)

        outputs: list[Tensor] = []
        read_norms: list[Tensor] = []
        write_gate_means: list[Tensor] = []
        erase_gate_means: list[Tensor] = []

        for token_index in range(seq_len):
            query = query_write[:, :, token_index, :]
            erase_key = erase_keys[:, :, token_index, :]

            # Read the state as it existed before this token is committed.
            first_by_scale = torch.einsum(
                "bhd,bhtdv->bhtv",
                query,
                synapses,
            )
            first_read = torch.einsum(
                "bhtv,ht->bhv",
                first_by_scale,
                scale_weights,
            )

            # One explicitly bounded relational hop. There is no loop over
            # hops and no graph traversal.
            relational_key = self.relation_proj(first_read)
            second_query = F.normalize(
                query + hop_gamma[None, :, None] * relational_key,
                dim=-1,
                eps=1e-6,
            )
            second_by_scale = torch.einsum(
                "bhd,bhtdv->bhtv",
                second_query,
                synapses,
            )
            second_read = torch.einsum(
                "bhtv,ht->bhv",
                second_by_scale,
                scale_weights,
            )
            relational_read = first_read + hop2_gate[None, :, None] * second_read
            read_norms.append(relational_read.norm(dim=-1).mean())

            merged = relational_read.transpose(1, 2).reshape(batch_size, self.d_model)
            outputs.append(self.out_proj(merged.to(hidden.dtype)))

            erase_gate = gates[:, :, token_index, :, 0]
            write_gate = gates[:, :, token_index, :, 1]
            erase_gate_means.append(erase_gate.mean())
            write_gate_means.append(write_gate.mean())

            if update_state:
                # Independent erase/write rule:
                # Sbar = D*S
                # S' = Sbar - e_gate * e (e^T Sbar) + w_gate * k v^T
                synapses = synapses * retention_view
                erase_prediction = torch.einsum(
                    "bhd,bhtdv->bhtv",
                    erase_key,
                    synapses,
                )
                erase_update = (
                    erase_key[:, :, None, :, None]
                    * erase_prediction[:, :, :, None, :]
                )
                write_update = (
                    query[:, :, None, :, None]
                    * values[:, :, token_index, None, None, :]
                )
                synapses = (
                    synapses
                    - erase_gate[..., None, None] * erase_update
                    + write_gate[..., None, None] * write_update
                )

        output = self.dropout(torch.stack(outputs, dim=1))
        metrics = {
            "state_norm": synapses.norm().detach(),
            "read_norm": torch.stack(read_norms).mean().detach(),
            "write_gate_mean": torch.stack(write_gate_means).mean().detach(),
            "erase_gate_mean": torch.stack(erase_gate_means).mean().detach(),
            "retention_mean": retention.mean().detach(),
            "hop2_gate_mean": hop2_gate.mean().detach(),
        }
        return output, synapses, metrics
