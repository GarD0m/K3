import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from smollm3 import SmolLM3Backbone, SmolLM3Config


class LLMModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16384,
        d_io: int = 1024,
        d_inner: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        d_ff: int = 1280,
        max_seq_len: int = 1024,
        no_rope_layer_interval: int = 4,
        rope_theta: float = 5_000_000.0,
        init_E: torch.Tensor | None = None,
        init_W_head: torch.Tensor | None = None,
        unigram_logp: torch.Tensor | None = None,
        freeze_emb: bool = False,
        freeze_head: bool = False,
        tied: bool = False,
        learn_logit_scale: bool = False,
        logit_scale_init: float = 1.0,
    ):
        super().__init__()
        if tied and freeze_emb != freeze_head:
            raise ValueError("tied=True requires freeze_emb == freeze_head")

        self.tied = tied
        self.freeze_emb = freeze_emb
        self.freeze_head = freeze_head

        # 1. Initialize embedding and LM head
        self.emb = nn.Embedding(vocab_size, d_io)
        if init_E is not None:
            self.emb.weight.data.copy_(init_E)
        else:
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

        cfg = SmolLM3Config(
            hidden_size=d_inner,
            intermediate_size=d_ff,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            no_rope_layer_interval=no_rope_layer_interval,
            rope_theta=rope_theta,
            max_position_embeddings=max_seq_len,
        )
        self.backbone = SmolLM3Backbone(d_io=d_io, config=cfg)

        if tied:
            self.head = None
        else:
            self.head = nn.Linear(d_io, vocab_size, bias=False)
            if init_W_head is not None:
                self.head.weight.data.copy_(init_W_head)
            else:
                nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init), dtype=torch.float32)) if learn_logit_scale else None

        if unigram_logp is not None:
            self.register_buffer("unigram_logp", unigram_logp.float())
        else:
            self.unigram_logp = None

        # 2. Apply freezing policy independently of initialization
        self.apply_freeze(freeze_emb=freeze_emb, freeze_head=freeze_head)

    def apply_freeze(self, freeze_emb: bool = False, freeze_head: bool = False):
        self.freeze_emb = freeze_emb
        self.freeze_head = freeze_head
        if freeze_emb:
            self.emb.weight.data = self.emb.weight.data.to(torch.bfloat16)
            self.emb.weight.requires_grad_(False)
        if self.head is not None and freeze_head:
            self.head.weight.data = self.head.weight.data.to(torch.bfloat16)
            self.head.weight.requires_grad_(False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.emb(idx)
        if not torch.is_autocast_enabled() and x.dtype != self.backbone.in_proj.weight.dtype:
            x = x.to(self.backbone.in_proj.weight.dtype)
        h = self.backbone(x)
        if self.logit_scale is not None:
            h = h * self.logit_scale.to(h.dtype)
        if self.tied:
            logits = F.linear(h.to(self.emb.weight.dtype), self.emb.weight)
        else:
            logits = F.linear(h.to(self.head.weight.dtype), self.head.weight)

        if self.unigram_logp is not None:
            logits = logits + self.unigram_logp.to(logits.dtype)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


class JEPAPredictorModel(nn.Module):
    def __init__(
        self,
        init_E: torch.Tensor,
        d_inner: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        d_ff: int = 1280,
        max_seq_len: int = 1024,
        no_rope_layer_interval: int = 4,
        rope_theta: float = 5_000_000.0,
    ):
        super().__init__()
        vocab_size, d_io = init_E.shape
        self.emb = nn.Embedding(vocab_size, d_io)
        self.emb.weight.data.copy_(init_E)
        self.emb.weight.data = self.emb.weight.data.to(torch.bfloat16)
        self.emb.weight.requires_grad_(False)

        cfg = SmolLM3Config(
            hidden_size=d_inner,
            intermediate_size=d_ff,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            no_rope_layer_interval=no_rope_layer_interval,
            rope_theta=rope_theta,
            max_position_embeddings=max_seq_len,
        )
        self.backbone = SmolLM3Backbone(d_io=d_io, config=cfg)

    def forward(self, idx: torch.Tensor, target_idx: torch.Tensor | None = None):
        with torch.no_grad():
            x = self.emb(idx)
            if not torch.is_autocast_enabled() and x.dtype != self.backbone.in_proj.weight.dtype:
                x = x.to(self.backbone.in_proj.weight.dtype)
        pred_h = self.backbone(x)

        loss = None
        cos_sim = None
        if target_idx is not None:
            with torch.no_grad():
                target_h = F.normalize(self.emb(target_idx), dim=-1)
            pred_norm = F.normalize(pred_h, dim=-1)
            cos_sim = (pred_norm * target_h).sum(dim=-1).mean()
            # L2 loss on unit-normalized vectors: ||pred_norm - target_h||^2 = 2 - 2*cos_sim
            loss = (pred_norm - target_h).pow(2).sum(dim=-1).mean()
        return pred_h, loss, cos_sim
