"""Configuration for FlashNER (`FlashDeltaSemiCRF`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class FlashConfig:
    """Engine and training configuration for FlashDeltaSemiCRF."""

    d_model: int = 256
    n_layers: int = 6
    d_ff: int = 512
    n_heads: int = 4
    d_head: int = 64
    window_radius: int = 12
    rope_theta: float = 10000.0

    # Bi-Gated-DeltaNet (active on odd layers 1, 3, 5)
    delta_layers: tuple[int, ...] = (1, 3, 5)
    n_delta_heads: int = 4
    d_delta_k: int = 32
    d_delta_v: int = 32

    # ShiftConv schedule across the 6 layers: (kernel_size, dilation)
    layer_kernels: tuple[int, ...] = (3, 3, 5, 3, 5, 3)
    layer_dilations: tuple[int, ...] = (1, 1, 1, 2, 1, 1)

    # Stem, collision-free PtrHash MPHF, and morph router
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

    # Exact Semi-Markov CRF
    labels: tuple[str, ...] = ("PER", "LOC", "ORG")
    num_labels: int = 3
    max_span: int = 20
    d_span: int = 48

    # Streaming chunk parameters & dual-mode scout gate
    max_chunk_tokens: int = 192
    stride_tokens: int = 160
    gate_threshold: float = -4.5
    ner_gate_threshold: float = -100.0

    # Training regularization & QAT mode
    dropout: float = 0.08
    lex_dropout: float = 0.12
    quant_mode: str = "int8_vnni"  # "fp32", "int8_vnni", or "int4_tmac"
    cayley_block_size: int = 32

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
        """Deserialize configuration from a dictionary, ignoring extra keys."""
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        for tup_key in ("delta_layers", "layer_kernels", "layer_dilations", "labels"):
            if tup_key in filtered and isinstance(filtered[tup_key], list):
                filtered[tup_key] = tuple(filtered[tup_key])
        return cls(**filtered)
