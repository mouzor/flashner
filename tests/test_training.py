"""Unit tests for FlashNER v0.2.0 (`Katana`) training algebra, MDL stemmer, and `.fln` export."""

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
    EmbeddedMicroScout,
    FlashConfig,
    FlashV020Config,
    FlashV020SemiCRF,
    KatanaAuxTables,
    KatanaRootLexicon,
    V020FlnReferenceEngine,
    build_cuckoo_affix_lut,
    build_gold_segmentation_tensors,
    build_v020_smoke_test_fln,
    calibrate_v020_act_scales_and_audit,
    combined_paradigm_js_bits,
    default_katana_tables_dir,
    export_v020_to_fln,
    fwht_blocks,
    fwht_blocks_f64,
    fwht_blocks_numpy,
    make_bent_sign_f64,
    pack_i8_vnni_tile,
    pack_u4_tmac_lut,
    semi_crf_gold_loss,
    semi_crf_log_marginals,
    simulate_vpdpbusd_linear,
    stitch_document_chunks,
    unpack_i8_vnni_tile,
    unpack_u4_tmac_lut,
    viterbi_decode_chunk,
)
from flashner.training import katana_lexicon as kv


def test_configs_roundtrip() -> None:
    cfg = FlashConfig(d_model=256, max_chunk_tokens=192, gate_threshold=-1.2)
    assert FlashConfig.from_dict(cfg.to_dict()) == cfg

    v2 = FlashV020Config(n_layers=8, max_span=28, crf_mode="a8_morph416", gate_threshold=-5.12)
    d2 = v2.to_dict()
    assert d2["stem_mode"] == "katana_v020" and d2["crf_mode"] == "a8_morph416" and d2["n_layers"] == 8


def test_bent_fwht_flat_spectrum_and_vnni_tmac_packing() -> None:
    # Theorem 1: Maiorana-McFarland bent pre-signs satisfy |H_B s_B|_u == 1 everywhere (zero DC spike!)
    for bsz in (64, 256):
        s_b = make_bent_sign_f64(bsz, bsz)
        spec = fwht_blocks_f64(s_b, bsz)
        assert np.allclose(np.abs(spec), 1.0, atol=1e-12)

    rng = np.random.default_rng(42)
    x = np.abs(rng.standard_cauchy(size=(64, 256))).clip(0.0, 25.0).astype(np.float32)
    x_bent = fwht_blocks_numpy(x * make_bent_sign_f64(256, 256).astype(np.float32), 256)
    m2 = float(np.mean(x_bent ** 2))
    kurt = float(np.mean(x_bent ** 4)) / (m2 * m2)
    assert kurt < 3.5

    y_pt = fwht_blocks(torch.from_numpy(x[:4]), 256).numpy()
    assert np.allclose(fwht_blocks_numpy(x[:4], 256), y_pt, atol=1e-5)

    w_i8 = rng.integers(-64, 64, size=(48, 64), dtype=np.int8)
    tiles, bc = pack_i8_vnni_tile(w_i8)
    assert np.array_equal(unpack_i8_vnni_tile(tiles, 48, 64), w_i8)
    y_sim = simulate_vpdpbusd_linear(x[:5, :64], tiles, bc, np.full((48,), 0.02, np.float32), None, 48, 64, fwht_block_size=64)
    assert y_sim.shape == (5, 48)

    w_i4 = rng.integers(-8, 8, size=(64, 64), dtype=np.int8)
    u4_packed, bc_u4 = pack_u4_tmac_lut(w_i4)
    assert u4_packed.shape == (2, 64, 16) and bc_u4.shape == (64,)
    assert np.array_equal(unpack_u4_tmac_lut(u4_packed.tobytes(), 64, 64), w_i4)


def test_katana_root_affix_unihan_and_mdl_js() -> None:
    aux = KatanaAuxTables.from_tables_dir(default_katana_tables_dir())
    # Directional Unihan T -> S + Slot-11 codepoint residual: 發 and 髮 share slots 0..10 with 发, differ on slot 11
    ng_fa_s, _ = kv.u2_compute_ngrams12_v020("发", aux)
    ng_fa_t1, _ = kv.u2_compute_ngrams12_v020("發", aux)
    ng_fa_t2, _ = kv.u2_compute_ngrams12_v020("髮", aux)
    assert ng_fa_t1[:11] == ng_fa_s[:11] and ng_fa_t2[:11] == ng_fa_s[:11]
    assert ng_fa_t1[11] != ng_fa_t2[11]

    # Romance elision tokenization: d'Artagnan -> ["d", "'", "Artagnan"]
    toks = kv.scan_tokens_v020("d'Artagnan l'Espagne", aux)
    pieces = ["d'Artagnan l'Espagne"[t[0] : t[1]] for t in toks]
    assert pieces == ["d", "'", "Artagnan", "l", "'", "Espagne"]

    # Katana-Root (x) Affix M61 suffix inversion + indeclinable bit-0 guard
    m61_base = 0x13779B97F4A7C15D
    aff_lut = build_cuckoo_affix_lut([
        (kv.affix_key(kv.m61_hash_str("а", m61_base), 1, 1), 1, 0, 0x0002),
        (kv.affix_key(kv.m61_hash_str("у", m61_base), 1, 1), 2, 0, 0x0002),
    ])
    lex = KatanaRootLexicon.build_u8_ptrhash(
        [("петров", 0x0003), ("париж", 0x0001)],  # париж has only bit 0 (indeclinable), петров has bit 1
        m61_base=m61_base,
        affix_lut=aff_lut,
        inner_chain_map={},
        num_buckets=32,
        num_slots=128,
    )
    cyr_title_ortho = (1 << 3) | 2
    sl_nom, hit_nom, sp_nom, a0_nom, _, _, _ = lex.lookup_token("Петров", cyr_title_ortho)
    sl_gen, hit_gen, sp_gen, a0_gen, _, _, _ = lex.lookup_token("Петрова", cyr_title_ortho)
    assert hit_nom and hit_gen and sl_nom == sl_gen and not sp_nom and sp_gen and a0_gen == 1

    # Indeclinable guard: "парижа" does NOT falsely split onto "париж" when pmask lacks bit 1
    _, hit_par_a, _, _, _, _, _ = lex.lookup_token("парижа", 1 << 3)
    assert not hit_par_a

    # MDL JS divergence check: identical label/case distributions yield 0.0 bits
    v8 = np.array([10.0, 2.0, 40.0, 120.0, 1.0, 3.0, 1.0, 2.0])
    assert combined_paradigm_js_bits(v8, v8 * 2.0) < 1e-4


def test_semi_crf_and_active_row_adam() -> None:
    psi_span = torch.full((1, 5, 4, 3), -4.0)
    psi_o = torch.zeros((1, 5))
    trans = torch.zeros((4, 4))
    vl = torch.tensor([5], dtype=torch.int32)
    psi_span[0, 1, 1, 0] = 9.0

    gold_sp, gold_o = build_gold_segmentation_tensors([[(1, 2, 0)]], vl, max_m=5, max_span=4, num_classes=3)
    loss = semi_crf_gold_loss(psi_span, psi_o, trans, vl, gold_sp, gold_o, spans_list=[[(1, 2, 0)]])
    assert float(loss.item()) >= 0.0

    log_z, log_m_sp, _ = semi_crf_log_marginals(psi_span, psi_o, trans, vl)
    assert torch.isfinite(log_z).all() and float(log_m_sp[0, 1, 1, 0].exp().item()) > 0.99

    dec = viterbi_decode_chunk(psi_span[0].numpy(), psi_o[0].numpy(), trans.numpy(), 5)
    assert [(s, e, c) for s, e, c, _ in dec] == [(1, 2, 0)]
    stitched = stitch_document_chunks(
        [dec],
        np.array([[0, 3, 7, 12, 16]], dtype=np.int32),
        np.array([[2, 6, 11, 15, 20]], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([5], dtype=np.int32),
    )
    assert len(stitched) == 1 and stitched[0]["start"] == 3 and stitched[0]["end"] == 11

    w = torch.nn.Parameter(torch.zeros((8, 4), dtype=torch.float32))
    opt = ActiveRowAdam([(w, 0.1)])
    (w[2] - 1.0).pow(2).sum().backward()
    n_act, _ = opt.step()
    assert n_act == 1 and torch.allclose(w[0], torch.zeros(4))


def test_v020_katana_train_step_export_int8_int4_and_ref_parity(tmp_path: Path) -> None:
    fln_i8 = tmp_path / "v020_i8.fln"
    model, bundle, sz_i8 = build_v020_smoke_test_fln(fln_i8, use_int4=False)
    assert sz_i8 > 64 * 1024 and fln_i8.read_bytes()[:8] == FLN_MAGIC
    assert isinstance(model.scout, EmbeddedMicroScout)

    # Verify one end-to-end gradient training step on FlashV020SemiCRF (`a8_morph416`)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    vl = torch.tensor([6], dtype=torch.int32)
    batch = {
        "lex_slots": torch.randint(0, model.cfg.mphf_slots, (1, 6)),
        "in_vocab": torch.ones((1, 6), dtype=torch.uint8),
        "ngram_ids": torch.randint(1, 256, (1, 6, 12)),
        "ortho_ids": torch.randint(0, 32, (1, 6)),
        "valid_lens": vl,
        "ng_signs": torch.ones((1, 6, 12)),
        "affix_chain": torch.zeros((1, 6, 2), dtype=torch.long),
        "tok_meta": torch.zeros((1, 6, 5)),
        "att_bits": torch.zeros((1, 6, 2)),
    }
    out = model(**batch)
    g_sp, g_o = build_gold_segmentation_tensors([[(1, 2, 0)]], vl, max_m=6, max_span=model.cfg.max_span, num_classes=3)
    loss = semi_crf_gold_loss(out["psi_span_ner"], out["psi_o_ner"], model.ner_crf_trans, vl, g_sp, g_o, spans_list=[[(1, 2, 0)]])
    loss.backward()
    opt.step()
    model.eval()

    audit = calibrate_v020_act_scales_and_audit(model, [batch], torch.device("cpu"))
    assert audit["max_clip_sigma"] <= 4.0

    # Export both INT8 and INT4 (`U4_TMAC_LUT`) and verify smaller INT4 size + V020FlnReferenceEngine parity
    sz_re_i8 = export_v020_to_fln(model, bundle["mphf_data"], default_katana_tables_dir(), fln_i8, use_int4=False)
    fln_i4 = tmp_path / "v020_i4.fln"
    sz_re_i4 = export_v020_to_fln(model, bundle["mphf_data"], default_katana_tables_dir(), fln_i4, use_int4=True)
    assert sz_re_i4 < sz_re_i8

    ref_i8 = V020FlnReferenceEngine(fln_i8)
    ref_i4 = V020FlnReferenceEngine(fln_i4)
    r8 = ref_i8.encode_and_forward_text("Иван Петрова в Москве", bypass_scout=True)
    r4 = ref_i4.encode_and_forward_text("Иван Петрова в Москве", bypass_scout=True)
    assert r8["valid_len"] == r4["valid_len"] == 4
    assert abs(r8["scout_logit"] - r4["scout_logit"]) < 1e-5
