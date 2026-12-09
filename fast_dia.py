"""Dia speed-up: replay the decoder's one-token-at-a-time step as a CUDA Graph.

Background: Dia runs its 18-layer decoder one token at a time, about 86 times per second of audio. Each step takes ~29 ms,
mostly not GPU compute but the CPU launching hundreds of small kernels (measured: 84% of total).

Approach
- The prefill (first step that feeds the reference audio and transcript at once) runs on the original path.
- The following one-token steps run in pre-captured CUDA Graphs with a static KV cache (up to 3088 slots) and cross-attention
  (text up to 1024 bytes, padded with a mask). The cache built by the prefill is copied into the static buffers.
- Logit processing (CFG, temperature, top-k/top-p, EOS delay pattern) and sampling stay as in HF's original loop.
  → same generation rules, same weights and math (the original layer modules are called).

- generate() uses our own loop with the same rules (fast_generate): no GPU sync per step, so CPU work
  overlaps graph replay. Verified: greedy and sampling give 100% identical tokens to HF at the same seed
  (torch.multinomial with one sample uses the same exponential method internally, so even the random stream matches).
  Measured on RTX 4060 Laptop: RTF 2.64 → 1.60 (about 1.65x).

Usage: import fast_dia; fast_dia.enable(dia_model)
Disable: environment variable DIA_FAST=0 (everything) / DIA_FAST_LOOP=0 (graphs only, HF generation loop)
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import Seq2SeqLMOutput
from transformers.models.dia.modeling_dia import apply_rotary_pos_emb


def _rep(x, n):
    return x if n == 1 else x.repeat_interleave(n, dim=1)


class FastDiaDecoder:
    def __init__(self, model, batch: int = 2, max_len: int | None = None, enc_max: int | None = None):
        self.model = model
        cfg = model.config
        dc = cfg.decoder_config
        self.B = batch                                   # CFG: conditional + unconditional = 2
        self.C, self.V = dc.num_channels, dc.vocab_size
        self.L = dc.num_hidden_layers
        self.kvh, self.hd = dc.num_key_value_heads, dc.head_dim
        self.ckvh, self.chd = dc.cross_num_key_value_heads, dc.cross_head_dim
        self.MAX = max_len or (dc.max_position_embeddings + max(cfg.delay_pattern) + 1)
        self.ENC = enc_max or cfg.encoder_config.max_position_embeddings
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        dev, dt = self.device, self.dtype
        self.K = [torch.zeros(self.B, self.kvh, self.MAX, self.hd, device=dev, dtype=dt) for _ in range(self.L)]
        self.Vv = [torch.zeros_like(self.K[0]) for _ in range(self.L)]
        self.CK = [torch.zeros(self.B, self.ckvh, self.ENC, self.chd, device=dev, dtype=dt) for _ in range(self.L)]
        self.CV = [torch.zeros_like(self.CK[0]) for _ in range(self.L)]
        self.cross_mask = torch.zeros(self.B, 1, 1, self.ENC, dtype=torch.bool, device=dev)
        self.ids = torch.zeros(self.B, 1, self.C, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.arange = torch.arange(self.MAX, device=dev)
        self.S_BUCKETS = sorted({x for x in (512, 1024, 2048) if x < self.MAX} | {self.MAX})
        self.E_BUCKETS = sorted({x for x in (256,) if x < self.ENC} | {self.ENC})
        self.graphs: dict = {}
        self.cur = None          # (graph, output) used by the current generation
        self.plan_len = self.MAX  # expected total length from generate(), used to pick a bucket
        self.active = None       # generation currently continued by the graph (cache object id)
        self.next_pos = None
        self.steps = 0
        self.fallbacks = 0

    @torch.no_grad()
    def _step(self, S, E):
        """Decode one token. S: self-cache length bucket, E: text (cross) length bucket."""
        dec = self.model.model.decoder
        B = self.B
        h = dec.embeddings(self.ids)                                    # [B,1,H]
        cos, sin = dec.rotary_embeddings(h, self.pos[None])             # position_ids [1,1]
        self_mask = (self.arange[:S] <= self.pos)[None, None, None, :]  # only up to the current position
        cmask = self.cross_mask[..., :E]
        for i, layer in enumerate(dec.layers):
            sa = layer.self_attention
            rep = sa.num_key_value_groups
            x = layer.pre_sa_norm(h)
            q = sa.q_proj(x).view(B, 1, -1, self.hd).transpose(1, 2)
            k = sa.k_proj(x).view(B, 1, -1, self.hd).transpose(1, 2)
            v = sa.v_proj(x).view(B, 1, -1, self.hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.K[i].index_copy_(2, self.pos, k)
            self.Vv[i].index_copy_(2, self.pos, v)
            # GQA: group the rep q-heads sharing a KV head as rep queries (no K/V copy, same math)
            qg = q.reshape(B, self.kvh, rep, self.hd)
            o = F.scaled_dot_product_attention(qg, self.K[i][:, :, :S], self.Vv[i][:, :, :S],
                                               attn_mask=self_mask, scale=sa.scaling)
            h = h + sa.o_proj(o.reshape(B, -1, 1, self.hd).transpose(1, 2).reshape(B, 1, -1))
            ca = layer.cross_attention
            x = layer.pre_ca_norm(h)
            q = ca.q_proj(x).view(B, 1, -1, self.chd).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, _rep(self.CK[i][:, :, :E], ca.num_key_value_groups),
                                               _rep(self.CV[i][:, :, :E], ca.num_key_value_groups),
                                               attn_mask=cmask, scale=ca.scaling)
            h = h + ca.o_proj(o.transpose(1, 2).reshape(B, 1, -1))
            h = h + layer.mlp(layer.pre_mlp_norm(h))
        h = dec.norm(h)
        logits = self.model.logits_dense(h).view(B, -1, self.C, self.V).transpose(1, 2).contiguous()
        return logits.view(B * self.C, -1, self.V)

    def capture(self):
        """Pre-capture one graph per length bucket (buffers are shared; each graph uses the leading part)."""
        self.cross_mask.fill_(True)
        pool = torch.cuda.graph_pool_handle()
        for S in self.S_BUCKETS:
            for E in self.E_BUCKETS:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._step(S, E)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    out = self._step(S, E)
                self.graphs[(S, E)] = (g, out)
        torch.cuda.synchronize()

    def _load_from_prefill(self, cache, enc_mask, prefill_len):
        """Copy the HF cache filled by the prefill into the static buffers."""
        sc, cc = cache.self_attention_cache, cache.cross_attention_cache
        enc_len = cc.layers[0].keys.shape[2]
        if enc_len > self.ENC or prefill_len >= self.MAX:
            return False
        for i in range(self.L):
            self.K[i][:, :, :prefill_len].copy_(sc.layers[i].keys)
            self.Vv[i][:, :, :prefill_len].copy_(sc.layers[i].values)
            self.CK[i][:, :, :enc_len].copy_(cc.layers[i].keys)
            self.CV[i][:, :, :enc_len].copy_(cc.layers[i].values)
        need = max(self.plan_len, prefill_len + 1)
        S = next((x for x in self.S_BUCKETS if x >= need), self.MAX)
        E = next(x for x in self.E_BUCKETS if x >= enc_len)
        self.cur = self.graphs[(S, E)]
        self.cur_S = S
        self.cross_mask.zero_()
        if enc_mask is None:
            self.cross_mask[..., :enc_len] = True
        else:
            self.cross_mask[:, 0, 0, :enc_len] = enc_mask.bool()
        return True

    def forward(self, orig_forward, *args, **kw):
        cache = kw.get("past_key_values")
        cpos = kw.get("cache_position")
        dids = kw.get("decoder_input_ids")
        dmask = kw.get("decoder_attention_mask")
        is_step = (cache is not None and cpos is not None and dids is not None and cpos.numel() == 1
                   and dids.dim() == 3 and dids.shape[0] == self.B and dids.shape[1] == 1 and not args
                   and not kw.get("output_attentions") and not kw.get("output_hidden_states")
                   and kw.get("labels") is None)
        if not is_step:
            out = orig_forward(*args, **kw)      # prefill and the like take the original path
            self.active = None
            if cache is not None and cpos is not None and dids is not None and dids.shape[0] == self.B:
                self._pending = (id(cache), int(cpos[-1]) + 1)  # candidate to continue with the graph from the next step
            return out
        p = int(cpos[0])
        if self.active != id(cache) or self.next_pos != p:
            ok = (getattr(self, "_pending", None) == (id(cache), p)
                  and (dmask is None or bool(dmask.all()))       # batch padding present → original path
                  and self._load_from_prefill(cache, kw.get("attention_mask"), p))
            if not ok:
                # this step takes the original path (the first step without a reference, a length-1 prefill, also lands here)
                self.fallbacks += 1
                self.active = None
                out = orig_forward(*args, **kw)
                self._pending = (id(cache), p + 1)
                return out
            self.active = id(cache)
        if p >= self.cur_S:  # longer than expected → move to a bigger bucket (buffers are shared, so it just continues)
            bigger = [x for x in self.S_BUCKETS if x > p]
            if not bigger:
                raise RuntimeError("Dia generation is longer than the static cache")
            E = next(k[1] for k, v in self.graphs.items() if v is self.cur)
            self.cur_S = bigger[0]
            self.cur = self.graphs[(self.cur_S, E)]
        g, out = self.cur
        self.ids.copy_(dids)
        self.pos.fill_(p)
        g.replay()
        self.next_pos = p + 1
        self.steps += 1
        return Seq2SeqLMOutput(logits=out.clone(), past_key_values=cache)


# ── full generation loop (same rules as HF _sample, but no GPU sync per step) ──────────────────
@torch.no_grad()
def fast_generate(model, fast: FastDiaDecoder, input_ids, attention_mask=None, decoder_input_ids=None,
                  decoder_attention_mask=None, max_new_tokens=None, guidance_scale=3.0, temperature=1.0,
                  top_p=None, top_k=None, do_sample=True, check_every=16):
    """Same result rules as HF DiaGenerationMixin.generate:
    CFG(top-k) → temperature → EOS channel filter → top-k → top-p → EOS delay pattern → sampling,
    finished channels get pad, stops when all channels end or max length is reached, forced tokens from the prompt delay mask."""
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    gc = model.generation_config  # same defaults as HF (model config is used when a value is not passed)
    top_k = gc.top_k if top_k is None else top_k
    top_p = gc.top_p if top_p is None else top_p
    temperature = gc.temperature if temperature is None else temperature
    cfg = model.config
    C, V = fast.C, fast.V
    pad, eos, bos = cfg.pad_token_id, cfg.eos_token_id, cfg.bos_token_id
    delays = torch.tensor(cfg.delay_pattern, device=fast.device, dtype=torch.int)
    dev = fast.device

    # 1) CFG inputs (unconditional = text 0), prompt delay mask, effective prefill length
    enc_ids = torch.cat([input_ids, torch.zeros_like(input_ids)], 0)
    enc_mask = attention_mask.repeat(2, 1) if attention_mask is not None else None
    if decoder_input_ids is None:
        delay_mask = None
        dec_in = torch.full((1, 1, C), bos, dtype=torch.long, device=dev)
    else:
        delay_mask = decoder_input_ids.long()
        valid = decoder_input_ids.shape[1] - int((decoder_input_ids[:, :, 0] == pad).sum(-1).max())
        dec_in = delay_mask[:, :valid]
    T0 = dec_in.shape[1]
    max_length = T0 + (max_new_tokens or (fast.MAX - T0 - 1))
    max_gen_len = max_length - int(delays.max()) - 1        # as in DiaEOSDelayPatternLogitsProcessor
    if max_length > fast.MAX:
        raise ValueError("Requested length is longer than the static cache")

    # 2) encoder + prefill (original path)
    cache = EncoderDecoderCache(DynamicCache(config=cfg), DynamicCache(config=cfg))
    dam = decoder_attention_mask[:, :T0] if decoder_attention_mask is not None else torch.ones(1, T0, dtype=torch.long, device=dev)
    out = model._orig_forward(input_ids=enc_ids, attention_mask=enc_mask, decoder_input_ids=dec_in.repeat(2, 1, 1),
                              decoder_attention_mask=dam.repeat(2, 1), past_key_values=cache, use_cache=True,
                              cache_position=torch.arange(T0, device=dev))
    fast.plan_len = max_length + 1
    if not fast._load_from_prefill(cache, enc_mask, T0):
        raise ValueError("Text is too long")
    logits = out.logits[:, -1, :].float()                    # [2C, V]
    del out, cache

    # 3) state
    seq = torch.full((1, max_length, C), pad, dtype=torch.long, device=dev)
    seq[:, :T0] = dec_in
    unfinished = torch.ones(C, dtype=torch.bool, device=dev)
    active = torch.zeros(1, dtype=torch.bool, device=dev)
    delay_left = delays.clone()
    done_at = torch.zeros(max_length + 1, dtype=torch.bool, device=dev)
    ar = torch.arange(V, device=dev)
    ninf = float("-inf")
    mask_len = delay_mask.shape[1] if delay_mask is not None else 0
    fast.ids_buf = fast.ids
    T = T0
    final_len = None
    while True:
        # ── logit processing (same order as HF) ──
        cond, unc = logits[:C], logits[C:]
        sc = cond + (cond - unc) * guidance_scale
        if top_k is not None:
            idx = torch.topk(sc, k=top_k, dim=-1).indices
            keep = torch.zeros_like(sc, dtype=torch.bool).scatter(-1, idx, True)
            sc = cond.masked_fill(~keep, ninf)
        if temperature is not None and temperature != 1.0:
            sc = sc / temperature
        sc = sc.clone()
        sc[1:, eos:] = ninf
        sc[0, eos + 1:] = ninf
        top = sc.argmax(-1)
        eos_top = top == eos
        sc = sc.masked_fill(eos_top[:, None] & (ar < eos)[None], ninf)
        sc = sc.masked_fill((~eos_top)[:, None] & (ar == eos)[None], ninf)
        if do_sample:
            if top_k is not None and top_k > 0:
                kth = torch.topk(sc, min(top_k, V)).values[..., -1:]
                sc = sc.masked_fill(sc < kth, ninf)
            if top_p is not None and top_p < 1.0:
                srt, sidx = torch.sort(sc, descending=False)
                cum = srt.softmax(-1).cumsum(-1)
                rem = cum <= (1 - top_p)
                rem[..., -1:] = False
                sc = sc.masked_fill(rem.scatter(-1, sidx, rem), ninf)
        ch_eos = sc.argmax(-1)[0:1] == eos
        active = active | ch_eos | (T == max_gen_len)
        forced = active & (delay_left == 0)                                  # [C]
        eos_row = torch.where(ar == eos, 0.0, ninf)[None]
        sc = torch.where(forced[:, None], eos_row, sc)
        delay_left = delay_left - active.int()
        if do_sample:
            probs = sc.softmax(-1)
            nxt = (probs / torch.empty_like(probs).exponential_()).argmax(-1)  # same distribution as categorical sampling
        else:
            nxt = sc.argmax(-1)
        nxt = torch.where(unfinished, nxt, torch.full_like(nxt, pad))
        seq[0, T] = nxt
        unfinished = unfinished & (nxt != eos)
        done_at[T] = ~unfinished.any()
        T += 1
        if T >= max_length:
            final_len = T
            break
        if (T - T0) % check_every == 0 and bool(done_at[T0:T].any()):
            break
        # ── next input: overwrite forced tokens with the prompt delay mask (same as HF apply_delay_mask) ──
        inp = seq[0, T - 1]
        if T - 1 < mask_len:
            fm = delay_mask[0, T - 1]
            inp = torch.where(fm != pad, fm, inp)
            seq[0, T - 1] = inp
        fast.ids.copy_(inp.view(1, 1, C).expand(fast.B, 1, C))
        fast.pos.fill_(T - 1)
        if T - 1 >= fast.cur_S:
            bigger = [x for x in fast.S_BUCKETS if x > T - 1]
            E = next(k[1] for k, v in fast.graphs.items() if v is fast.cur)
            fast.cur_S = bigger[0]
            fast.cur = fast.graphs[(fast.cur_S, E)]
        g, gout = fast.cur
        g.replay()
        logits = gout[:, -1, :].float()
        fast.steps += 1
    if final_len is None:
        hit = done_at[T0:T].nonzero()
        final_len = T0 + int(hit[0]) + 1 if len(hit) else T
    fast.plan_len = fast.MAX
    res = seq[:, :final_len]
    if delay_mask is not None:  # the apply_delay_mask at the end of HF generate
        ml = min(final_len, mask_len)
        res[:, :ml] = torch.where(delay_mask[:, :ml] == pad, res[:, :ml], delay_mask[:, :ml])
    return res


def enable(model) -> FastDiaDecoder | None:
    if os.environ.get("DIA_FAST", "1") == "0":
        return None
    if getattr(model, "_fast", None) is not None:
        return model._fast
    fast = FastDiaDecoder(model)
    fast.capture()
    orig = model.forward
    model._orig_forward = orig
    model._fast = fast
    model.forward = lambda *a, **k: fast.forward(orig, *a, **k)
    orig_gen = model.generate

    simple = {"input_ids", "attention_mask", "decoder_input_ids", "decoder_attention_mask", "max_new_tokens",
              "guidance_scale", "temperature", "top_p", "top_k", "do_sample"}

    def generate(*a, **k):
        ok = (not a and set(k) <= simple and k.get("input_ids") is not None and k["input_ids"].shape[0] == 1
              and (k.get("guidance_scale") or 1) > 1 and os.environ.get("DIA_FAST_LOOP", "1") == "1")
        if ok:
            try:
                return fast_generate(model, fast, **k)
            except ValueError:
                pass
        d = k.get("decoder_input_ids")
        mnt = k.get("max_new_tokens")
        fast.plan_len = (d.shape[1] if d is not None else 1) + mnt + 16 if mnt else fast.MAX
        try:
            return orig_gen(*a, **k)
        finally:
            fast.plan_len = fast.MAX
    model._orig_generate = orig_gen
    model.generate = generate
    return fast


def disable(model):
    if getattr(model, "_fast", None) is not None:
        model.forward = model._orig_forward
        model.generate = model._orig_generate
        model._fast = None
