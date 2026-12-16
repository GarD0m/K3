import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:
    SDPBackend = None
    sdpa_kernel = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_freqs_cis(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim)
    T = x.shape[2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim//2)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if q.is_cuda and sdpa_kernel is not None:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class CausalTransformerBackbone(nn.Module):
    def __init__(
        self,
        d_io: int = 1024,
        d_inner: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1536,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d_io, d_inner, bias=False)
        self.layers = nn.ModuleList([TransformerBlock(d_inner, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_out = RMSNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, d_io, bias=False)

        cos, sin = precompute_freqs_cis(d_inner // n_heads, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for layer in self.layers:
            h = layer(h, self.rope_cos, self.rope_sin)
        h = self.norm_out(h)
        return self.out_proj(h)


class LLMModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 8192,
        d_io: int = 1024,
        d_inner: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1536,
        max_seq_len: int = 1024,
        init_E: torch.Tensor | None = None,
        init_W_head: torch.Tensor | None = None,
        unigram_logp: torch.Tensor | None = None,
        freeze_emb: bool = False,
        freeze_head: bool = False,
        tied: bool = False,
    ):
        super().__init__()
        self.freeze_emb = freeze_emb
        self.freeze_head = freeze_head
        self.tied = tied

        self.emb = nn.Embedding(vocab_size, d_io)
        if init_E is not None:
            self.emb.weight.data.copy_(init_E)
        else:
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        if freeze_emb:
            self.emb.weight.data = self.emb.weight.data.to(torch.bfloat16)
            self.emb.weight.requires_grad_(False)

        self.backbone = CausalTransformerBackbone(
            d_io=d_io, d_inner=d_inner, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_seq_len=max_seq_len
        )

        if tied:
            self.head = None
        else:
            self.head = nn.Linear(d_io, vocab_size, bias=False)
            if init_W_head is not None:
                self.head.weight.data.copy_(init_W_head)
            else:
                nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
            if freeze_head:
                self.head.weight.data = self.head.weight.data.to(torch.bfloat16)
                self.head.weight.requires_grad_(False)

        if freeze_head:
            self.logit_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_io)))
        else:
            self.logit_scale = None

        if unigram_logp is not None and freeze_head:
            self.register_buffer("unigram_logp", unigram_logp.float())
        else:
            self.unigram_logp = None

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.emb(idx)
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
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1536,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        vocab_size, d_io = init_E.shape
        self.emb = nn.Embedding(vocab_size, d_io)
        self.emb.weight.data.copy_(init_E)
        self.emb.weight.data = self.emb.weight.data.to(torch.bfloat16)
        self.emb.weight.requires_grad_(False)

        self.backbone = CausalTransformerBackbone(
            d_io=d_io, d_inner=d_inner, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, max_seq_len=max_seq_len
        )

    def forward(self, idx: torch.Tensor, target_idx: torch.Tensor | None = None):
        with torch.no_grad():
            x = self.emb(idx)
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
