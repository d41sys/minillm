"""Core Transformer block and LLMModel assembly.

Sub-components live in dedicated modules for easy reading:
- `minillm.models.config`: LLMConfig & validation
- `minillm.models.attention`: RMSNorm, RoPE, CausalSelfAttention (MHA/GQA), CSA
- `minillm.models.moe`: FeedForward, MoEFeedForward, HyperConnection, sinkhorn
- `minillm.models.linear_attention` / `qsa` / `differential` / `residual` / `ngram`
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.models.attention import (
    CausalSelfAttention,
    CompressedSparseAttention,
    Compressor,
    apply_rope,
    make_attention,
    make_norm,
)
from minillm.models.config import CONTINUE_FIELDS, LayerCache, LLMConfig
from minillm.models.moe import (
    FeedForward,
    HyperConnection,
    MoEFeedForward,
    make_residual,
    sinkhorn,
)
from minillm.models.ngram import NgramEmbedding
from minillm.models.qsa import qsa_modules
from minillm.models.residual import AttentionResidual, GatedResidual
from minillm.train.quantization import quantize_linears


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block; `moe` swaps the FFN, `hc` the residual for mHC/gated."""

    def __init__(
        self,
        config: LLMConfig,
        moe: bool = False,
        hc: bool = False,
        layer: int = 0,
        value_embed: bool = False,
        has_v_residual: bool = False,
    ) -> None:
        super().__init__()
        self.ln_1 = make_norm(config)
        self.attn = make_attention(config, layer, value_embed, has_v_residual=has_v_residual)
        self.ln_2 = make_norm(config)
        self.mlp = MoEFeedForward(config) if moe else FeedForward(config)
        self.hc_attn: nn.Module | None = None
        self.hc_mlp: nn.Module | None = None
        if hc:  # one multi-stream residual per sublayer (attention, FFN)
            self.hc_attn = make_residual(config)
            self.hc_mlp = make_residual(config)
        self.resid_lambda: nn.Parameter | None = None
        self.x0_lambda: nn.Parameter | None = None
        if config.x0_residual:
            self.resid_lambda = nn.Parameter(torch.ones(()))
            self.x0_lambda = nn.Parameter(torch.full((), 0.1))

    def _mix_x0(self, x: torch.Tensor, x0: torch.Tensor | None) -> torch.Tensor:
        if self.resid_lambda is not None and self.x0_lambda is not None and x0 is not None:
            return self.resid_lambda * x + self.x0_lambda * x0
        return x

    def _attend(
        self,
        h: torch.Tensor,
        cache: LayerCache | None,
        ve: torch.Tensor | None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None and position_ids is None and v0 is None:
            out: torch.Tensor = self.attn(h, cache) if ve is None else self.attn(h, cache, ve)
            return out
        if type(self.attn) is not CausalSelfAttention:  # csa, gdn, differential: not implemented
            raise ValueError(
                "attention_mask, position_ids and value_residual need dense attention, "
                f"got {type(self.attn).__name__}"
            )
        padded: torch.Tensor = self.attn(h, cache, ve, attention_mask, position_ids, v0)
        return padded

    def forward_with_v(
        self,
        x: torch.Tensor,
        cache: LayerCache | None = None,
        ve: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(self.attn, CausalSelfAttention)
        x = self._mix_x0(x, x0)
        attn_out, raw_v = self.attn._forward_with_v(
            self.ln_1(x), cache, ve, attention_mask, position_ids, v0
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, raw_v

    def forward(
        self,
        x: torch.Tensor,
        cache: LayerCache | None = None,
        ve: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.hc_attn is not None and self.hc_mlp is not None:
            x = self.hc_attn(
                x,
                lambda h: self._attend(self.ln_1(h), cache, ve, attention_mask, position_ids, v0),
            )
            out: torch.Tensor = self.hc_mlp(x, lambda h: self.mlp(self.ln_2(h)))
            return out
        x = self._mix_x0(x, x0)
        x = x + self._attend(self.ln_1(x), cache, ve, attention_mask, position_ids, v0)
        x = x + self.mlp(self.ln_2(x))
        return x


class MTPModule(nn.Module):
    """One multi-token-prediction step (DeepSeek-V4 report section 2.1, as in DeepSeek-V3).

    Merges the previous depth's hidden state at position t with the embedding of the token at
    t+d, runs one dense block, and returns the hidden state used (with the shared final norm
    and LM head) to predict token t+d+1.
    """

    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        self.ln_h = make_norm(config)
        self.ln_e = make_norm(config)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        block_cfg = (
            replace(config, attn_type="dense", kv_cache_quant="none", qsa_kl_weight=0.0)
            if config.attn_type in ("qsa", "gdn_qsa")
            else config
        )
        self.block = TransformerBlock(block_cfg)

    def forward(
        self, h: torch.Tensor, emb: torch.Tensor, cache: LayerCache | None = None
    ) -> torch.Tensor:
        """`cache` is the block's dense K/V of the earlier positions (decode); extended in place."""
        out: torch.Tensor = self.block(
            self.proj(torch.cat((self.ln_h(h), self.ln_e(emb)), -1)), cache
        )
        return out


class LLMModel(nn.Module):
    """Full GPT Language Model."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos_encoding == "learned":
            self.wpe = nn.Embedding(config.context_length, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.schedule = execution_schedule(config)
        self.ve_table = value_embed_layers(config)  # physical layer -> value-embedding table
        self.blocks = nn.ModuleList(
            TransformerBlock(
                config,
                moe=config.n_experts > 0 and not (config.moe_dense_first and i == 0),
                hc=config.hc_streams > 1,
                layer=i,
                value_embed=i in self.ve_table,
                has_v_residual=config.value_residual and i > 0,
            )
            for i in range(config.num_layers)
        )
        kv_dim = (config.num_kv_heads or config.num_heads) * (config.d_model // config.num_heads)
        self.value_embeds = nn.ModuleList(
            nn.Embedding(config.vocab_size, kv_dim) for _ in set(self.ve_table.values())
        )
        n_gates = config.loop_count if config.loop_count > 1 else 0
        self.loop_gates = nn.ModuleList(nn.Linear(config.d_model, 1) for _ in range(n_gates))
        n_steps = len(self.schedule)
        self.resid_lambdas = nn.Parameter(torch.ones(n_steps)) if config.residual_scalars else None
        self.x0_lambdas = (
            nn.Parameter(torch.full((n_steps,), 0.1)) if config.residual_scalars else None
        )
        n_attn_res = config.num_layers + 1 if config.residual_type == "attnres" else 0
        self.attn_res = nn.ModuleList(AttentionResidual(config.d_model) for _ in range(n_attn_res))
        self.ngram = (
            NgramEmbedding(
                config.vocab_size,
                config.d_model,
                config.ngram_buckets,
                gated=config.ngram_gated,
                conv_kernel=config.ngram_conv_kernel,
            )
            if config.ngram_buckets
            else None
        )
        self.ln_f = make_norm(config)

        # Output LM Head (without bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share weights between input token embeddings and output projection
        self.lm_head.weight = self.wte.weight

        # Multi-token-prediction modules share wte / ln_f / lm_head; training-only.
        self.mtp = nn.ModuleList(MTPModule(config) for _ in range(config.mtp_depth))
        self.aux_losses: dict[str, torch.Tensor] = {}  # weighted extra losses of the last step

        # Parameter initialization
        self.apply(self._init_weights)

        # Special scaled init for residual projections (GPT-2 paper section 2.3)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.num_layers))

        # Fresh-start state of the zoo modules (the generic init above overwrote their Linears).
        for module in self.modules():
            if isinstance(module, GatedResidual):  # every gate exactly 1: a plain residual
                nn.init.zeros_(module.up.weight)
                nn.init.zeros_(module.up.bias)
        for k, gate in enumerate(self.loop_gates):  # pass 0 writes (almost) all, later ones none
            assert isinstance(gate, nn.Linear)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, LOOP_GATE_LOGIT if k == 0 else -LOOP_GATE_LOGIT)
        if config.weight_quant != "none" or config.activation_bits:
            quantize_linears(self, config.weight_quant, config.activation_bits)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def new_cache(self) -> list[LayerCache]:
        """One empty cache per executed layer: a looped layer gets a cache for every pass."""
        return [{} for _ in self.schedule]

    def output_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Tied LM head (with the optional tanh softcap) on final hidden states."""
        logits: torch.Tensor = self.lm_head(h)
        cap = self.config.logit_softcap or self.config.logit_cap
        return cap * torch.tanh(logits / cap) if cap > 0 else logits

    def hidden_states(
        self,
        idx: torch.Tensor,
        cache: list[LayerCache] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embeddings, blocks and final LayerNorm: (B, T) token IDs -> (B, T, d_model).

        Layers run in `self.schedule` order (physical layer, loop pass); `cache` has one entry per
        scheduled step. After the last layer of a loop pass the state is h + g (u - h), with u
        the pass output, h its input and g = sigmoid(Linear_pass(h)) per token.

        `attention_mask` (B, cached + T) bool (True = real key) and `position_ids` (B, T) serve
        left-padded batches: padded keys are never attended and every row uses its own positions.
        They need dense attention and no n-gram embedding; `position_ids` must be < context_length.
        """
        cfg = self.config
        device = idx.device
        _b, t = idx.size()
        if cache is not None and len(cache) != len(self.schedule):
            raise ValueError(f"cache needs {len(self.schedule)} entries, got {len(cache)}")
        start = cache_start(cache)
        padded = attention_mask is not None or position_ids is not None
        if padded and self.ngram is not None:
            raise ValueError("n-gram embeddings hash neighbouring ids: padding changes them")
        if position_ids is not None and position_ids.shape != idx.shape:
            raise ValueError(
                f"position_ids must be {tuple(idx.shape)}, got {tuple(position_ids.shape)}"
            )
        # Padded keys are masked by position, so the cache may hold more columns than positions.
        if start + t > cfg.context_length and (attention_mask is None or position_ids is None):
            raise ValueError(
                f"Cannot forward sequence of length {start + t}, block size is {cfg.context_length}"
            )

        x = self.wte(idx)
        if cfg.pos_encoding == "learned":
            pos = position_ids
            if pos is None:
                pos = torch.arange(start, start + t, dtype=torch.long, device=device)
            x = x + self.wpe(pos)
        x = self.drop(x)
        x0 = x
        x0_v2 = x if cfg.x0_residual else None
        history = [x]  # AttnRes reads: the embedding, then each layer's update
        if cfg.hc_streams > 1:
            x = x.unsqueeze(2).expand(-1, -1, cfg.hc_streams, -1)
        tables = [table(idx) for table in self.value_embeds]
        last_in_loop = (cfg.loop_end or cfg.num_layers) - 1
        gate_in = x
        ngram_pending = self.ngram is not None
        v0: torch.Tensor | None = None

        for step, (phys, loop_pass) in enumerate(self.schedule):
            layer_cache = cache[step] if cache is not None else None
            if loop_pass >= 0 and phys == cfg.loop_start:
                gate_in = x
            if self.resid_lambdas is not None and self.x0_lambdas is not None:
                x = self.resid_lambdas[step] * x + self.x0_lambdas[step] * x0
            prefix: torch.Tensor | None = None
            use_ngram = ngram_pending and phys == cfg.ngram_layer
            if use_ngram and self.ngram is not None:
                ngram_pending = False
                prefix = layer_cache.get("ngram_prefix") if layer_cache is not None else None
                if self.ngram.gated:
                    conv_state = (
                        layer_cache.get("ngram_conv_state") if layer_cache is not None else None
                    )
                    h_ref = self.attn_res[step](history) if self.attn_res else x
                    emb, next_conv = self.ngram.forward_gated(idx, h_ref, prefix, conv_state)
                    if layer_cache is not None and next_conv is not None:
                        layer_cache["ngram_conv_state"] = next_conv
                else:
                    emb = self.ngram(idx, prefix)
                if self.attn_res:
                    history.append(emb)
                else:
                    x = x + (emb.unsqueeze(2) if x.dim() == 4 else emb)
            ve = tables[self.ve_table[phys]] if phys in self.ve_table else None
            block = self.blocks[phys]
            if self.attn_res:
                h = self.attn_res[step](history)
                if cfg.value_residual and step == 0 and isinstance(block, TransformerBlock):
                    update, v0 = block.forward_with_v(
                        h, layer_cache, ve, attention_mask, position_ids, x0=x0_v2
                    )
                else:
                    update = block(
                        h, layer_cache, ve, attention_mask, position_ids, x0=x0_v2, v0=v0
                    )
                history.append(update - h)
            elif cfg.value_residual and step == 0 and isinstance(block, TransformerBlock):
                x, v0 = block.forward_with_v(
                    x, layer_cache, ve, attention_mask, position_ids, x0=x0_v2
                )
            else:
                x = block(x, layer_cache, ve, attention_mask, position_ids, x0=x0_v2, v0=v0)
            if use_ngram and layer_cache is not None:  # the last two ids, for the next call
                seen = idx if prefix is None else torch.cat((prefix, idx), dim=1)
                layer_cache["ngram_prefix"] = seen[:, -2:]
            if loop_pass >= 0 and phys == last_in_loop:
                gate = torch.sigmoid(self.loop_gates[loop_pass](gate_in))
                x = gate_in + gate * (x - gate_in)

        if self.attn_res:
            x = self.attn_res[-1](history)
        if cfg.hc_streams > 1:
            x = x.mean(dim=2)
        out: torch.Tensor = self.ln_f(x)
        return out

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: list[LayerCache] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            idx: Tensor of token IDs with shape (B, T)
            targets: Optional ground-truth token IDs with shape (B, T)
            cache: Optional per-layer KV cache (see `generate`). `idx` then holds only the
                new tokens, positioned right after the cached ones; the cache is extended in place.
            attention_mask: Optional (B, cached + T) bool mask, True = real key (padding).
            position_ids: Optional (B, T) long position of each new token (see `hidden_states`).

        Returns:
            Tuple of (logits, loss). If targets is None, loss is None.
        """
        x = self.hidden_states(idx, cache, attention_mask, position_ids)
        logits = self.output_logits(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
            if self.training and (
                self.mtp or self.config.n_experts or self.config.qsa_kl_weight > 0.0
            ):
                aux = self._aux_losses(idx, x, targets)
                self.aux_losses = {name: v.detach() for name, v in aux.items()}
                for v in aux.values():
                    loss = loss + v

        return logits, loss

    def _aux_losses(
        self, idx: torch.Tensor, h: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Training-only terms already weighted: MTP cross-entropy, MoE balance, and QSA KL.

        MTP module d (1-based) sees the hidden state at t and the token at t+d, so its targets
        are `targets[:, d:]`, the token at t+d+1; positions without a target are dropped.
        """
        aux: dict[str, torch.Tensor] = {}
        ces = []
        for d, module in enumerate(self.mtp, start=1):
            if idx.size(1) <= d:
                break
            h = module(h[:, :-1], self.wte(idx[:, d:]))
            logits = self.output_logits(self.ln_f(h))
            target = targets[:, d:].reshape(-1)
            ces.append(
                F.cross_entropy(logits.reshape(-1, logits.size(-1)), target, ignore_index=-100)
            )
        if ces:
            aux["mtp"] = self.config.mtp_weight * torch.stack(ces).mean()
        balance = [b.mlp.balance_loss for b in self.blocks if isinstance(b.mlp, MoEFeedForward)]
        if balance:
            aux["balance"] = torch.stack(balance).sum()
        if self.config.qsa_kl_weight > 0.0:
            qsa_kls = [m.last_kl_loss for m in qsa_modules(self) if m.last_kl_loss is not None]
            if qsa_kls:
                aux["qsa_kl"] = self.config.qsa_kl_weight * torch.stack(qsa_kls).mean()
        return aux

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate next tokens given a conditioning prompt.

        With `use_cache` (default) each layer keeps the keys and values of every token seen so
        far. The prompt is processed once; each later step feeds only the newest token and its
        single query attends over the cached keys, so a step costs O(T) instead of the O(T^2)
        of re-running the whole prefix. Compressed sparse attention also caches its finished
        compressed/indexer blocks and the unfinished block's inputs, so it too extends the
        prefix incrementally. Once the sequence outgrows `context_length` the window slides,
        every token's position (and every CSA block boundary) changes, and the cache is stale:
        those steps crop to the last context_length tokens and recompute, exactly like
        `use_cache=False`. MoE, mHC, QK-Norm, value residual and x0 residual act per token and
        cache identically to uncached forward; MTP is training-only.
        """
        self.eval()
        if not self.config.causal:
            raise ValueError("generate needs causal attention; use diffusion sampling instead")
        cache = self.new_cache()
        for _ in range(max_new_tokens):
            if idx.size(1) > self.config.context_length:
                # Crop to context length if sequence length exceeds capacity
                logits, _ = self(idx[:, -self.config.context_length :])
            elif use_cache:
                # Empty cache: whole prompt; otherwise just the newest token.
                logits, _ = self(idx[:, -1:] if cache[0] else idx, cache=cache)
            else:
                logits, _ = self(idx)
            # Pick logits at the last position
            logits = logits[:, -1, :]

            if repetition_penalty != 1.0:
                # CTRL repetition penalty (Keskar et al. 2019): shrink positive, amplify negative
                logits = logits.clone()
                for b_i in range(idx.size(0)):
                    seen = torch.tensor(
                        list(set(idx[b_i].tolist())), device=idx.device, dtype=torch.long
                    )
                    scores = logits[b_i, seen]
                    logits[b_i, seen] = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )

            if temperature <= 0.0:
                # Greedy decoding
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-5)
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    drop = (sorted_probs.cumsum(dim=-1) - sorted_probs) > top_p
                    drop[:, 0] = False  # always keep the top token
                    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                    logits = torch.empty_like(logits).scatter(-1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                if generator is not None:
                    probs = probs.to(generator.device)
                next_token = torch.multinomial(probs, num_samples=1, generator=generator).to(
                    idx.device
                )

            idx = torch.cat((idx, next_token), dim=1)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return idx


def count_parameters(model: nn.Module, tied: bool = True, active: bool = False) -> int:
    """Count the total number of trainable parameters.

    If tied=True, parameters that share memory storage (e.g. wte and lm_head)
    are counted only once. With active=True, count what one token uses: every routed
    expert of a MoE layer beyond its top-k is left out (MTP modules still count).
    """
    total = (
        sum(p.numel() for p in set(model.parameters()))
        if tied
        else sum(p.numel() for p in model.parameters())
    )
    if not active:
        return total
    idle = 0
    for m in model.modules():
        if isinstance(m, MoEFeedForward):
            routed = sum(p.numel() for p in m.experts.parameters())
            idle += routed * (len(m.experts) - m.top_k) // len(m.experts)
    return total - idle


LOOP_GATE_LOGIT = 6.0  # initial gate logit: sigmoid(6) = 0.9975 on pass 0, 0.0025 on later ones


def cache_start(cache: list[LayerCache] | None) -> int:
    """Tokens already cached: dense layers keep keys, linear-attention layers a position."""
    if not cache or not cache[0]:
        return 0
    first = cache[0]
    if "k" in first:
        return int(first["k"].size(2))
    return int(first["position"]) if "position" in first else 0


def execution_schedule(config: LLMConfig) -> list[tuple[int, int]]:
    """(physical layer, loop pass) per executed layer; the pass is -1 outside the loop.

    Layers [loop_start, loop_end) run `loop_count` times, so the loop costs
    (loop_count - 1) * (loop_end - loop_start) extra layer-passes per token and no parameters
    except one (d_model + 1)-parameter gate per pass.
    """
    layers = config.num_layers
    if config.loop_count == 1:
        return [(i, -1) for i in range(layers)]
    start, end = config.loop_start, config.loop_end or layers
    return (
        [(i, -1) for i in range(start)]
        + [(i, k) for k in range(config.loop_count) for i in range(start, end)]
        + [(i, -1) for i in range(end, layers)]
    )


def value_embed_layers(config: LLMConfig) -> dict[int, int]:
    """Physical layer -> value-embedding table, as in modded-nanogpt: up to 3 tables, table j
    serves layer j and layer num_layers - 1 - j. Each table is (vocab, kv_heads * head_dim)."""
    if not config.value_embeddings:
        return {}
    layers = config.num_layers
    tables = min(3, (layers + 1) // 2)
    return {**{j: j for j in range(tables)}, **{layers - 1 - j: j for j in range(tables)}}


# Parameters a continued-init model may add to an older checkpoint's state.
NEW_STATE_PREFIXES = (
    "loop_gates.",
    "value_embeds.",
    "ngram.",
    "resid_lambdas",
    "x0_lambdas",
    "mtp.",
)
_VALID_ATTN_UPGRADES = {("dense", "qsa"), ("gdn", "gdn_qsa")}


def migrate_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> list[str]:
    """Load an older checkpoint's `state` into `model`, which may add new-feature parameters.

    Every key of `state` must exist in the model with the same shape, and every model key
    missing from `state` must be a new-feature parameter (loop gates, value embeddings and mixes,
    n-gram tables, residual scalars, MTP heads, or QSA indexers); anything else raises. Returns
    the keys left at their fresh initialisation, so the caller can log or test them.
    """
    own = model.state_dict()
    unexpected = sorted(set(state) - set(own))
    wrong = sorted(k for k in state if k in own and state[k].shape != own[k].shape)
    missing = sorted(set(own) - set(state))
    foreign = [
        k
        for k in missing
        if not k.startswith(NEW_STATE_PREFIXES)
        and not k.endswith(".v_mix")
        and ".qsa_indexer_" not in k
    ]
    if unexpected or wrong or foreign:
        raise ValueError(
            f"checkpoint does not fit the model: unexpected={unexpected} "
            f"shape_mismatch={wrong} missing_non_new={foreign}"
        )
    model.load_state_dict(state, strict=False)
    return missing


def load_continued(
    path: str | Path, device: torch.device | None = None, **overrides: Any
) -> tuple[LLMModel, list[str]]:
    """Rebuild a checkpoint's model with `overrides` (only `CONTINUE_FIELDS`) and migrate weights.

    Unlike `train.load_model` this is not a strict load: the new-feature parameters keep their
    fresh initialisation (returned as the second value) and nothing else may differ. Supports
    Qwen4 QSA upgrades (`dense -> qsa` and `gdn -> gdn_qsa`). Optimizer state is not carried over;
    continued training starts a new optimizer.
    """
    bad = sorted(set(overrides) - CONTINUE_FIELDS)
    if bad:
        raise ValueError(f"continued init may not change {bad}; allowed: {sorted(CONTINUE_FIELDS)}")
    payload: dict[str, Any] = torch.load(
        path, map_location=device or torch.device("cpu"), weights_only=True
    )
    base_cfg = LLMConfig(**payload["config"])
    new_attn = overrides.get("attn_type", base_cfg.attn_type)
    if (
        new_attn != base_cfg.attn_type
        and (base_cfg.attn_type, new_attn) not in _VALID_ATTN_UPGRADES
    ):
        raise ValueError(
            f"continued init cannot change attn_type from {base_cfg.attn_type!r} to {new_attn!r}; "
            f"supported upgrades: {sorted(_VALID_ATTN_UPGRADES)}"
        )
    model = LLMModel(replace(base_cfg, **overrides))
    return model, migrate_state_dict(model, payload["model_state_dict"])


__all__ = [
    "CONTINUE_FIELDS",
    "CausalSelfAttention",
    "CompressedSparseAttention",
    "Compressor",
    "FeedForward",
    "HyperConnection",
    "LLMConfig",
    "LLMModel",
    "LayerCache",
    "MTPModule",
    "MoEFeedForward",
    "TransformerBlock",
    "apply_rope",
    "cache_start",
    "count_parameters",
    "execution_schedule",
    "load_continued",
    "make_attention",
    "make_norm",
    "make_residual",
    "migrate_state_dict",
    "sinkhorn",
    "value_embed_layers",
]
