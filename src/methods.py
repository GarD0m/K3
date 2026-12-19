"""Single-source-of-truth registry for statistical methods and orthogonal LLM run naming."""

from __future__ import annotations

STAT_METHODS: dict[str, dict[str, object]] = {
    "fwd": {
        "category": "paradigmatic_gram_tied",
        "directionality": "1-step Forward Gram (M_1 M_1^T)",
        "tied": True,
        "formula": "Left singular vectors U, S of M_1 = SPMI(C_1, beta=0.75, shift=1.0), V = U",
        "encode_decode": "Encode=Decode=U S^0.5 (tied)",
        "description": "1-step Forward Paradigmatic Gram eigenspace",
    },
    "bwd": {
        "category": "paradigmatic_gram_tied",
        "directionality": "1-step Backward Gram (M_1^T M_1)",
        "tied": True,
        "formula": "Right singular vectors V, S of M_1 = SPMI(C_1, beta=0.75, shift=1.0), stored as U = V",
        "encode_decode": "Encode=Decode=V S^0.5 (tied)",
        "description": "1-step Backward Paradigmatic Gram eigenspace (LM-Head-aligned)",
    },
    "bi": {
        "category": "paradigmatic_gram_tied",
        "directionality": "1-step Bidirectional Gram ([M_1, M_1_bwd])",
        "tied": True,
        "formula": "Left singular vectors U, S of hstack([SPMI(C_1), SPMI(C_1^T)]), V = U",
        "encode_decode": "Encode=Decode=U S^0.5 (tied)",
        "description": "1-step Bidirectional Gram eigenspace (Encode- & LM-Head-aligned)",
    },
    "bi_multi": {
        "category": "paradigmatic_gram_tied",
        "directionality": "Multi-Horizon Bidirectional Gram (delta=1,2,4,8)",
        "tied": True,
        "formula": "Left singular vectors U, S of hstack([SPMI(C_multi), SPMI(C_multi^T)]), V = U",
        "encode_decode": "Encode=Decode=U S^0.5 (tied)",
        "description": "Multi-Horizon Bidirectional Paradigmatic Gram eigenspace",
    },
}

STAT_METHOD_NAMES: list[str] = list(STAT_METHODS.keys())
INIT_MODES: tuple[str, ...] = ("random", *STAT_METHOD_NAMES)
FREEZE_MODES: tuple[str, ...] = ("none", "both", "both_ls", "emb", "head", "head_ls")
ROW_NORM_MODES: tuple[str, ...] = ("none", "p0.5", "full")


def make_run_name(
    init: str,
    freeze: str,
    tied: bool = True,
    alpha: float = 0.5,
    row_norm: str = "none",
    logit_scale: float | None = None,
) -> str:
    """Build a concise, unambiguous run name from orthogonal init/freeze/tied/alpha/row_norm."""
    if init not in INIT_MODES:
        raise ValueError(f"Unknown init={init!r}, expected one of {INIT_MODES}")
    if freeze not in FREEZE_MODES:
        raise ValueError(f"Unknown freeze={freeze!r}, expected one of {FREEZE_MODES}")
    if row_norm not in ROW_NORM_MODES:
        raise ValueError(f"Unknown row_norm={row_norm!r}, expected one of {ROW_NORM_MODES}")

    freeze_suffix = {
        "none": "_init",
        "both": "_frz",
        "both_ls": "_frz_ls",
        "emb": "_frz_emb",
        "head": "_frz_head",
        "head_ls": "_frz_head_ls",
    }

    if init == "random":
        base = "e2e" if freeze == "none" else f"rand{freeze_suffix[freeze]}"
    else:
        base = f"{init}{freeze_suffix[freeze]}"

    parts = [base]
    if not tied and freeze in ("none", "both", "both_ls"):
        parts.append("untied")
    if init != "random":
        if abs(alpha - 0.5) > 1e-9:
            parts.append(f"a{alpha:g}")
        if row_norm != "none":
            parts.append(f"rn{row_norm}")
        if logit_scale is not None:
            parts.append(f"s{logit_scale:g}")

    return "_".join(parts)


CORE_RUNS: list[dict[str, object]] = [
    {"init": "random", "freeze": "none", "tied": True, "alpha": 0.5, "row_norm": "none"},
    {"init": "fwd", "freeze": "both", "tied": True, "alpha": 0.5, "row_norm": "none"},
    {"init": "bwd", "freeze": "both", "tied": True, "alpha": 0.5, "row_norm": "none"},
    {"init": "bi", "freeze": "both", "tied": True, "alpha": 0.5, "row_norm": "none"},
    {"init": "bi_multi", "freeze": "both", "tied": True, "alpha": 0.5, "row_norm": "none"},
    {"init": "bi_multi", "freeze": "none", "tied": True, "alpha": 0.5, "row_norm": "none"},
]
