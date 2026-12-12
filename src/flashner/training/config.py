"""Configuration for FlashNER (`FlashDeltaSemiCRF`) — v1 & Multilingual U2-Stem v2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class FlashConfig:
    """Engine and training configuration for FlashDeltaSemiCRF (supports 6L/8L, v1/u2, W<=32)."""

    d_model: int = 256
    n_layers: int = 6
    d_ff: int = 512
    n_heads: int = 4
    d_head: int = 64
    window_radius: int = 12
    rope_theta: float = 10000.0

    # Bi-Gated-DeltaNet (active on odd layers 1, 3, 5, [7])
    delta_layers: tuple[int, ...] = (1, 3, 5)
    n_delta_heads: int = 4
    d_delta_k: int = 32
    d_delta_v: int = 32

    # ShiftConv schedule across layers: (kernel_size, dilation)
    layer_kernels: tuple[int, ...] = (3, 3, 5, 3, 5, 3)
    layer_dilations: tuple[int, ...] = (1, 1, 1, 2, 1, 1)

    # Stem, collision-free PtrHash MPHF, and morph router
    stem_mode: str = "v1"  # "v1" (S0 + raw UTF-8) or "u2" (S3_universal_grapheme + U2-Stem v2)
    lex_bits: int = 8      # 8 (u8 zp=128) or 4 (u4 zp=8)
    v_lex: int = 81920
    mphf_buckets: int = 16384
    mphf_slots: int = 82944
    d_lex: int = 64
    ngram_vocab_size: int = 32768
    num_ngrams: int = 12
    d_ngram: int = 64
    ortho_vocab_size: int = 4096
    d_ortho: int = 64
    d_scout: int = 64

    # Exact Semi-Markov CRF (supports dynamic max_span <= 32, e.g. W=20 or W=28)
    labels: tuple[str, ...] = ("PER", "LOC", "ORG")
    num_labels: int = 3
    max_span: int = 20
    d_span: int = 48

    # Streaming chunk parameters & dual-mode scout gate
    max_chunk_tokens: int = 192
    stride_tokens: int = 160
    gate_threshold: float = -4.5
    ner_gate_threshold: float = -100.0

    # Training regularization & QAT/export mode
    dropout: float = 0.08
    lex_dropout: float = 0.12
    quant_mode: str = "int8_vnni"  # "fp32", "int8_vnni", or "int4_tmac"
    keep_heads_int8: bool = True

    def __post_init__(self) -> None:
        if not (1 <= self.max_span <= 32):
            raise ValueError(f"max_span must be in 1..=32, got {self.max_span}")
        if self.stem_mode not in ("v1", "u2"):
            raise ValueError(f"stem_mode must be 'v1' or 'u2', got {self.stem_mode!r}")
        if self.lex_bits not in (4, 8):
            raise ValueError(f"lex_bits must be 4 or 8, got {self.lex_bits}")

    @property
    def crf_logical_dim(self) -> int:
        """Unpadded logical channel count for factorized Semi-CRF head."""
        return (
            2 * self.num_labels
            + 1
            + self.max_span * self.num_labels
            + 2 * self.num_labels * self.d_span
        )

    @property
    def crf_out_padded(self) -> int:
        """16-column VNNI-aligned output channel count (368 at W=20, 384 at W=28, 400 at W=32)."""
        return (self.crf_logical_dim + 15) & ~15

    @classmethod
    def multi_6l(cls, **overrides: Any) -> FlashConfig:
        """Multilingual 6-Layer U2-Stem v2 configuration (W=28, 163,840 u4 PtrHash, 65,536 ngrams)."""
        params: dict[str, Any] = {
            "n_layers": 6,
            "delta_layers": (1, 3, 5),
            "layer_kernels": (3, 3, 5, 3, 5, 3),
            "layer_dilations": (1, 1, 1, 2, 1, 1),
            "stem_mode": "u2",
            "lex_bits": 4,
            "v_lex": 160000,
            "mphf_buckets": 32768,
            "mphf_slots": 163840,
            "ngram_vocab_size": 65536,
            "max_span": 28,
            "lex_dropout": 0.25,
        }
        params.update(overrides)
        return cls(**params)

    @classmethod
    def multi_8l(cls, **overrides: Any) -> FlashConfig:
        """Multilingual 8-Layer U2-Stem v2 configuration (W=28, 163,840 u4 PtrHash, 65,536 ngrams)."""
        params: dict[str, Any] = {
            "n_layers": 8,
            "delta_layers": (1, 3, 5, 7),
            "layer_kernels": (3, 3, 5, 3, 5, 3, 5, 3),
            "layer_dilations": (1, 1, 1, 2, 1, 1, 2, 1),
            "stem_mode": "u2",
            "lex_bits": 4,
            "v_lex": 160000,
            "mphf_buckets": 32768,
            "mphf_slots": 163840,
            "ngram_vocab_size": 65536,
            "max_span": 28,
            "lex_dropout": 0.25,
        }
        params.update(overrides)
        return cls(**params)

    universal_6l = multi_6l
    universal_8l = multi_8l

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        d = asdict(self)
        d["delta_layers"] = list(self.delta_layers)
        d["layer_kernels"] = list(self.layer_kernels)
        d["layer_dilations"] = list(self.layer_dilations)
        d["labels"] = list(self.labels)
        d["table_cap"] = self.mphf_slots
        d["supported_modes"] = ["pii", "ner"]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlashConfig:
        """Deserialize configuration from a dictionary, ignoring extra keys and defaulting v0.1.0 to v1."""
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        if "stem_mode" not in filtered and data.get("u2_stem_version") is not None:
            filtered["stem_mode"] = "u2"
        if "lex_bits" not in filtered and data.get("lex_quant") == "u4_zp8":
            filtered["lex_bits"] = 4
        for tup_key in ("delta_layers", "layer_kernels", "layer_dilations", "labels"):
            if tup_key in filtered and isinstance(filtered[tup_key], list):
                filtered[tup_key] = tuple(filtered[tup_key])
        return cls(**filtered)
