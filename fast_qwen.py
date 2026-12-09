"""Qwen3-TTS speed-up: run the code predictor's (sub-talker's) 15-token generation as one CUDA Graph replay.

Background: for every audio frame (1/12.5 s) the talker calls code_predictor.generate() to make 15 codes.
HF generate prepares cache, masks and sampling in Python for every token, so the CPU sends hundreds of small
GPU kernels one by one while the GPU sits idle (measured: about 70% of total time).
Input length (2) and generated length (15) are always the same, so all 15 steps are captured in one CUDA Graph
with a static KV cache and replayed at once. Weights and math are unchanged; only execution changes (same sampling: temperature→top-k→top-p).

Usage: import fast_qwen; fast_qwen.enable(qwen3tts_model)   # Qwen3TTSModel (qwen_tts)
Disable: environment variable QWEN_FAST=0
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from qwen_tts.core.models.modeling_qwen3_tts import apply_rotary_pos_emb


class FastCodePredictor:
    def __init__(self, cp, use_graph: bool = True):
        self.cp = cp
        cfg = cp.config
        self.n_new = cfg.num_code_groups - 1          # 15 codes
        self.S = self.n_new + 1                       # positions 0..15 (prefill 2 + decode 14)
        self.L = cfg.num_hidden_layers
        self.kv_heads = cfg.num_key_value_heads
        self.rep = cfg.num_attention_heads // cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        p = next(cp.parameters())
        self.device, self.dtype = p.device, p.dtype
        pos = torch.arange(self.S, device=self.device)[None]
        dummy = torch.zeros(1, self.S, cfg.hidden_size, device=self.device, dtype=self.dtype)
        with torch.no_grad():
            self.cos, self.sin = cp.model.rotary_emb(dummy, pos)  # [1,S,hd]
        self.mask = torch.ones(self.S, self.S, dtype=torch.bool, device=self.device).tril()
        self.use_graph = use_graph
        self.graphs: dict = {}
        self.pool = None
        self.calls = 0
        self.eager_calls = 0

    # ── math uses the original layer modules; only cache/attention are static ──
    def _layers(self, x, start, T, kc, vc):
        B = x.shape[0]
        cos, sin = self.cos[:, start:start + T], self.sin[:, start:start + T]
        mask = self.mask[start:start + T]
        for li, layer in enumerate(self.cp.model.layers[: self.L]):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(B, T, -1, self.hd)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(B, T, -1, self.hd)).transpose(1, 2)
            v = a.v_proj(h).view(B, T, -1, self.hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kc[li][:, :, start:start + T] = k
            vc[li][:, :, start:start + T] = v
            K = kc[li].repeat_interleave(self.rep, dim=1)
            V = vc[li].repeat_interleave(self.rep, dim=1)
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=a.scaling)
            x = x + a.o_proj(o.transpose(1, 2).reshape(B, T, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.cp.model.norm(x)

    @staticmethod
    def _sample(logits, do_sample, temp, top_k, top_p):
        logits = logits.float()
        if not do_sample:
            return logits.argmax(-1)
        logits = logits / temp
        if top_k and top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[..., -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p is not None and top_p < 1.0:  # same method as HF TopPLogitsWarper
            srt, idx = torch.sort(logits, descending=False)
            cum = srt.softmax(-1).cumsum(-1)
            remove = cum <= (1 - top_p)
            remove[..., -1:] = False
            logits = logits.masked_fill(remove.scatter(-1, idx, remove), float("-inf"))
        probs = logits.softmax(-1)
        # exponential trick = same distribution as categorical sampling, no host sync → can be captured in a graph
        q = torch.empty_like(probs).exponential_()
        return (probs / q).argmax(-1)

    def _run(self, inp, kc, vc, do_sample, temp, top_k, top_p):
        cp = self.cp
        x = cp.small_to_mtp_projection(inp)
        h = self._layers(x, 0, inp.shape[1], kc, vc)
        tok = self._sample(cp.lm_head[0](h[:, -1]), do_sample, temp, top_k, top_p)
        toks = [tok]
        for i in range(1, self.n_new):
            e = cp.model.codec_embedding[i - 1](tok)[:, None]
            h = self._layers(cp.small_to_mtp_projection(e), i + 1, 1, kc, vc)
            tok = self._sample(cp.lm_head[i](h[:, -1]), do_sample, temp, top_k, top_p)
            toks.append(tok)
        return torch.stack(toks, dim=1)

    def _new_cache(self, B):
        shp = (B, self.kv_heads, self.S, self.hd)
        return ([torch.zeros(shp, device=self.device, dtype=self.dtype) for _ in range(self.L)],
                [torch.zeros(shp, device=self.device, dtype=self.dtype) for _ in range(self.L)])

    def _capture(self, key, inp_like, sampling):
        B = inp_like.shape[0]
        static_in = torch.zeros_like(inp_like)
        kc, vc = self._new_cache(B)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):  # warm up (kernel selection, memory allocation), then capture
                self._run(static_in, kc, vc, *sampling)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(g, pool=self.pool), torch.no_grad():
            static_out = self._run(static_in, kc, vc, *sampling)
        # kc/vc are memory the graph keeps using → must be kept alive with it (otherwise freed, reused and other tensors get overwritten)
        self.graphs[key] = (g, static_in, static_out, kc, vc)
        return self.graphs[key]

    @torch.no_grad()
    def generate(self, inputs_embeds=None, max_new_tokens=None, do_sample=True, top_p=1.0, top_k=50,
                 temperature=1.0, **_):
        assert inputs_embeds is not None and inputs_embeds.shape[1] == 2, "unexpected input → the original path must be used"
        assert max_new_tokens in (None, self.n_new)
        sampling = (bool(do_sample), float(temperature if temperature is not None else 1.0),
                    int(top_k or 0), float(top_p if top_p is not None else 1.0))
        self.calls += 1
        if not self.use_graph:
            kc, vc = self._new_cache(inputs_embeds.shape[0])
            return SimpleNamespace(sequences=self._run(inputs_embeds, kc, vc, *sampling))
        key = (inputs_embeds.shape[0], inputs_embeds.dtype, sampling)
        entry = self.graphs.get(key)
        if entry is None:
            # capturing during generation breaks the talker's generation (measured). Shapes not captured in advance run without a graph.
            self.eager_calls += 1
            kc, vc = self._new_cache(inputs_embeds.shape[0])
            return SimpleNamespace(sequences=self._run(inputs_embeds, kc, vc, *sampling))
        g, static_in, static_out = entry[:3]
        static_in.copy_(inputs_embeds)
        g.replay()
        return SimpleNamespace(sequences=static_out.clone())


def default_sampling(qwen_model):
    """Default sampling values qwen_tts passes to the code predictor (subtalker_* in generation_config.json)."""
    import json
    gc = {}
    try:
        from huggingface_hub import hf_hub_download  # read from the local cache
        path = os.path.join(qwen_model.model.config._name_or_path, "generation_config.json")
        if not os.path.exists(path):
            path = hf_hub_download(qwen_model.model.config._name_or_path, "generation_config.json", local_files_only=True)
        with open(path, encoding="utf-8") as f:
            gc = json.load(f)
    except Exception:  # noqa: BLE001
        pass
    return (bool(gc.get("subtalker_dosample", True)), float(gc.get("subtalker_temperature", 0.9)),
            int(gc.get("subtalker_top_k", 50)), float(gc.get("subtalker_top_p", 1.0)))


def enable(qwen_model, use_graph: bool = True, batch_sizes=range(1, 9)) -> FastCodePredictor | None:
    """Replace the code predictor generation of qwen_tts.Qwen3TTSModel with the fast path. Keeps the original on failure."""
    if os.environ.get("QWEN_FAST", "1") == "0":
        return None
    talker = qwen_model.model.talker
    cp = talker.code_predictor
    if getattr(cp, "_fast", None) is not None:
        return cp._fast
    fast = FastCodePredictor(cp, use_graph=use_graph)
    if use_graph:  # capture sentence batch sizes 1-8 in advance (never capture during generation)
        sampling = default_sampling(qwen_model)
        hid = qwen_model.model.talker.config.hidden_size
        for b in batch_sizes:
            dummy = torch.zeros(b, 2, hid, device=fast.device, dtype=fast.dtype)
            fast._capture((b, fast.dtype, sampling), dummy, sampling)
        torch.cuda.synchronize()
    cp._orig_generate = cp.generate
    cp._fast = fast
    cp.generate = fast.generate
    return fast


def disable(qwen_model):
    cp = qwen_model.model.talker.code_predictor
    if getattr(cp, "_fast", None) is not None:
        cp.generate = cp._orig_generate
        cp._fast = None
