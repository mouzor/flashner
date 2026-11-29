"""Unit tests for `flashner.training` components and `.fln` round-trip export."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from flashner.training import (
    FLN_MAGIC,
    ActiveRowAdam,
    BlockCayleyOrthogonal,
    FlashConfig,
    FlashDeltaSemiCRF,
    FlnReferenceEngine,
    PtrHashTable,
    build_gold_segmentation_tensors,
    build_smoke_test_fln,
    compute_ortho12,
    fwht_blocks,
    fwht_blocks_numpy,
    pack_i8_vnni_tile,
    pack_u4_tmac_lut,
    scan_tokens,
    semi_crf_gold_loss,
    semi_crf_log_marginals,
    simulate_vpdpbusd_linear,
    stitch_document_chunks,
    unpack_i8_vnni_tile,
    viterbi_decode_chunk,
)


def test_config_roundtrip() -> None:
    cfg = FlashConfig(d_model=256, max_chunk_tokens=192, gate_threshold=-1.2)
    restored = FlashConfig.from_dict(cfg.to_dict())
    assert restored == cfg


def test_fwht_cayley_and_vnni_tmac_packing() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(5, 256)).astype(np.float32)
    y_np = fwht_blocks_numpy(x, 256)
    y_pt = fwht_blocks(torch.from_numpy(x), 256).numpy()
    assert np.allclose(y_np, y_pt, atol=1e-5)
    assert np.allclose(np.linalg.norm(y_np, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-4)

    cay = BlockCayleyOrthogonal(dim=64, block_size=32)
    with torch.no_grad():
        cay.skew_raw.normal_(std=0.2)
    q = cay.matrix()
    assert torch.allclose(q.T @ q, torch.eye(64), atol=1e-5)

    w_i8 = rng.integers(-64, 64, size=(48, 64), dtype=np.int8)
    tiles, bc = pack_i8_vnni_tile(w_i8)
    assert np.array_equal(unpack_i8_vnni_tile(tiles, 48, 64), w_i8)
    y_sim = simulate_vpdpbusd_linear(x[:, :64], tiles, bc, np.full((48,), 0.02, dtype=np.float32), None, 48, 64, fwht_block_size=64)
    assert y_sim.shape == (5, 48)

    w_i4 = rng.integers(-8, 8, size=(32, 64), dtype=np.int8)
    u4_packed, bc_u4 = pack_u4_tmac_lut(w_i4)
    assert u4_packed.shape == (1, 64, 16)
    assert bc_u4.shape == (32,)


def test_tokenizer_mphf_and_ortho12() -> None:
    vocab = ["иван", "петров", "москва", "сбербанк", "john", "smith"]
    mphf = PtrHashTable.build(vocab, num_buckets=16, num_slots=64)
    for w in vocab:
        _, hit = mphf.lookup(w)
        assert hit
    _, oov = mphf.lookup("неизвестноеслово")
    assert not oov

    toks = scan_tokens("Иван Петров-Сидоров позвонил: 12.5")
    assert len(toks) == 5
    assert (compute_ortho12("Петров", has_internal_conn=False) & 0x7) == 2
    assert (compute_ortho12("ООО", has_internal_conn=False) & 0x7) == 3


def test_semi_crf_marginals_loss_viterbi_and_stitch() -> None:
    psi_span = torch.full((1, 5, 4, 3), -4.0)
    psi_o = torch.zeros((1, 5))
    trans = torch.zeros((4, 4))
    vl = torch.tensor([5], dtype=torch.int32)

    psi_span[0, 1, 1, 0] = 9.0  # span (1, 2, PER)
    gold_sp, gold_o = build_gold_segmentation_tensors([[(1, 2, 0)]], vl, max_m=5, max_span=4, num_classes=3)
    loss = semi_crf_gold_loss(psi_span, psi_o, trans, vl, gold_sp, gold_o, spans_list=[[(1, 2, 0)]])
    assert float(loss.item()) >= 0.0

    log_z, log_m_sp, _ = semi_crf_log_marginals(psi_span, psi_o, trans, vl)
    assert torch.isfinite(log_z).all()
    assert float(log_m_sp[0, 1, 1, 0].exp().item()) > 0.99

    dec = viterbi_decode_chunk(psi_span[0].numpy(), psi_o[0].numpy(), trans.numpy(), 5)
    assert [(s, e, c) for s, e, c, _ in dec] == [(1, 2, 0)]

    stitched = stitch_document_chunks(
        [dec],
        np.array([[0, 3, 7, 12, 16]], dtype=np.int32),
        np.array([[2, 6, 11, 15, 20]], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([5], dtype=np.int32),
    )
    assert len(stitched) == 1 and stitched[0]["start"] == 3 and stitched[0]["end"] == 11 and stitched[0]["label"] == "PER"


def test_active_row_adam_updates_only_active_rows() -> None:
    w = torch.nn.Parameter(torch.zeros((8, 4), dtype=torch.float32))
    opt = ActiveRowAdam([(w, 0.1)])
    loss = (w[2] - 1.0).pow(2).sum()
    loss.backward()
    n_act, _ = opt.step()
    assert n_act == 1
    assert torch.allclose(w[0], torch.zeros(4))
    assert float(w[2].abs().sum().item()) > 0.0


def test_smoke_model_forward_and_fln_reference_parity(tmp_path: Path) -> None:
    fln_path = tmp_path / "smoke.fln"
    model, mphf, sz = build_smoke_test_fln(fln_path)
    assert sz > 1024
    assert fln_path.read_bytes()[:8] == FLN_MAGIC

    ref = FlnReferenceEngine(fln_path)
    lx = np.array([mphf.lookup("иван")[0], mphf.lookup("петров")[0], mphf.lookup("москва")[0]], dtype=np.int64)
    iv = np.array([1, 1, 1], dtype=np.uint8)
    ng = np.ones((3, 12), dtype=np.int64)
    od = np.array([compute_ortho12("Иван"), compute_ortho12("Петров"), compute_ortho12("Москва")], dtype=np.int64)

    with torch.no_grad():
        pt = model(
            torch.from_numpy(lx).unsqueeze(0),
            torch.from_numpy(iv).unsqueeze(0),
            torch.from_numpy(ng).unsqueeze(0),
            torch.from_numpy(od).unsqueeze(0),
            torch.tensor([3], dtype=torch.int32),
        )
    rf = ref.forward_chunk(lx, iv.astype(np.uint8), ng.astype(np.uint16), od.astype(np.uint16), bypass_scout=True)
    r = float(np.corrcoef(pt["psi_span"][0, :, 0].numpy().ravel(), rf["psi_span"][:, 0].ravel())[0, 1])
    assert r >= 0.999
