//! Zero-copy `.fln` weight views and fixed `<= 512 KB` per-thread workspace.

use crate::fln::{f16_to_f32, EngineConfig, FlnDType, FlnFile};
use crate::katana_root::KatanaRootView;
use crate::tokenizer::{PtrHashView, TokFeat, TokenizerScratch, MAX_WINDOW_TOKENS};
use crate::u2_stem::U2AuxView;

use super::{softplus_exact, D_FF, D_MODEL, MAX_C, MAX_CHUNK_M, MAX_W};

/// Zero-copy quantized linear layer view over `.fln` mmap slices.
pub struct QuantLinearView<'a> {
    pub n: usize,
    pub k: usize,
    pub fwht_size: usize,
    pub bent_presign: bool,
    /// Optional explicit per-input-channel pre-FWHT sign vector (`{prefix}.pre_sign`, F32 +-1).
    /// When present it overrides the formula bent mask, so any exporter sign construction is honored.
    pub pre_sign: Option<&'a [f32]>,
    pub dtype: FlnDType,
    pub weight_bytes: &'a [u8],
    pub bias_corr: &'a [i32],
    pub act_scale: f32,
    pub eff_baked: bool,
    pub w_scales: Vec<f32>,
    pub bias: &'a [f32],
}

impl<'a> QuantLinearView<'a> {
    pub fn load(fln: &'a FlnFile, prefix: &str) -> Result<Self, String> {
        Self::load_with_opts(fln, prefix, None, false)
    }

    pub fn load_with_opts(
        fln: &'a FlnFile,
        prefix: &str,
        fwht_size_override: Option<usize>,
        bent_presign: bool,
    ) -> Result<Self, String> {
        let w_name = format!("{prefix}.weight");
        let (desc, weight_bytes) = fln.raw_bytes(&w_name)?;
        if desc.dtype != FlnDType::I8VnniTile && desc.dtype != FlnDType::U4TmacLut {
            return Err(format!(
                "Unsupported quantized linear dtype {:?} for '{w_name}'",
                desc.dtype
            ));
        }
        let n = desc.shape[0];
        let k = desc.shape[1];
        let fwht_size = if let Some(ov) = fwht_size_override {
            ov
        } else if k % 256 == 0 {
            256
        } else {
            64
        };

        let bias_corr = fln.slice_i32(&format!("{prefix}.bias_corr"))?;
        let act_scale = if fln.has_tensor(&format!("{prefix}.act_scale")) {
            fln.slice_f32(&format!("{prefix}.act_scale"))?[0]
        } else {
            0.0
        };
        let bias = fln.slice_f32(&format!("{prefix}.bias"))?;
        let pre_sign = if fln.has_tensor(&format!("{prefix}.pre_sign")) {
            let ps = fln.slice_f32(&format!("{prefix}.pre_sign"))?;
            if ps.is_empty() || k % ps.len() != 0 {
                return Err(format!(
                    "'{prefix}.pre_sign' length {} does not divide K={k}",
                    ps.len()
                ));
            }
            Some(ps)
        } else {
            None
        };

        let (w_scales, eff_baked): (Vec<f32>, bool) =
            if fln.has_tensor(&format!("{prefix}.eff_scale")) {
                let eff = fln.slice_f32(&format!("{prefix}.eff_scale"))?;
                (eff.to_vec(), act_scale > 0.0)
            } else {
                (fln.slice_f32(&format!("{prefix}.scale"))?.to_vec(), false)
            };

        if bias_corr.len() < n || w_scales.len() < n || bias.len() < n {
            return Err(format!("QuantLinear '{prefix}' parameter length < N={n}"));
        }

        Ok(Self {
            n,
            k,
            fwht_size,
            bent_presign,
            pre_sign,
            dtype: desc.dtype,
            weight_bytes,
            bias_corr,
            act_scale,
            eff_baked,
            w_scales,
            bias,
        })
    }

    #[inline(always)]
    pub fn w_i8(&self) -> &[i8] {
        unsafe {
            core::slice::from_raw_parts(
                self.weight_bytes.as_ptr() as *const i8,
                self.weight_bytes.len(),
            )
        }
    }
}

/// Precomputed morphosyntactic unification and exclusivity parameters for the `a8_morph416` head.
pub struct MorphHeadView {
    pub morph_bypass: Vec<f32>, // [16 * 34] row-major
    pub mu: [[f32; 16]; MAX_C], // softplus(mu_raw) normalized to mean 15.0 (lane 15 = 0.0)
    pub gamma_adj: [f32; MAX_C],
    pub sp_beta_l: [f32; MAX_C],
    pub sp_beta_r: [f32; MAX_C],
    pub alpha_att_in: [[f32; 2]; MAX_C],
    pub beta_att_ext_l: [[f32; 2]; MAX_C],
    pub beta_att_ext_r: [[f32; 2]; MAX_C],
    pub delta_clitic: [f32; MAX_C],
    pub v_role: Option<[[f32; 8]; MAX_C]>,
}

impl MorphHeadView {
    pub fn load(fln: &FlnFile, prefix: &str) -> Result<Self, String> {
        let byp_f16 = fln.slice_u16(&format!("{prefix}.morph_bypass"))?;
        if byp_f16.len() < 16 * 34 {
            return Err(format!("{prefix}.morph_bypass len {} < 544", byp_f16.len()));
        }
        let morph_bypass: Vec<f32> = byp_f16[..16 * 34].iter().map(|&b| f16_to_f32(b)).collect();

        let mu_raw = fln.slice_f32(&format!("{prefix}.mu_raw"))?;
        if mu_raw.len() < MAX_C * 15 {
            return Err(format!("{prefix}.mu_raw len < 45"));
        }
        let mut mu = [[0.0f32; 16]; MAX_C];
        for c in 0..MAX_C {
            let mut sum = 0.0f32;
            for k in 0..15 {
                let sp = softplus_exact(mu_raw[c * 15 + k]);
                mu[c][k] = sp;
                sum += sp;
            }
            let norm = 15.0 / (sum / 15.0).max(1e-4);
            for m_ck in mu[c].iter_mut().take(15) {
                *m_ck *= norm;
            }
        }

        let ga = fln.slice_f32(&format!("{prefix}.gamma_adj"))?;
        let bl = fln.slice_f32(&format!("{prefix}.beta_L"))?;
        let br = fln.slice_f32(&format!("{prefix}.beta_R"))?;
        let a_in = fln.slice_f32(&format!("{prefix}.alpha_att_in"))?;
        let ext_l = fln.slice_f32(&format!("{prefix}.beta_att_extL"))?;
        let ext_r = fln.slice_f32(&format!("{prefix}.beta_att_extR"))?;
        let dc = fln.slice_f32(&format!("{prefix}.delta_clitic"))?;

        let mut gamma_adj = [0.0f32; MAX_C];
        let mut sp_beta_l = [0.0f32; MAX_C];
        let mut sp_beta_r = [0.0f32; MAX_C];
        let mut alpha_att_in = [[0.0f32; 2]; MAX_C];
        let mut beta_att_ext_l = [[0.0f32; 2]; MAX_C];
        let mut beta_att_ext_r = [[0.0f32; 2]; MAX_C];
        let mut delta_clitic = [0.0f32; MAX_C];
        for c in 0..MAX_C {
            gamma_adj[c] = ga[c];
            sp_beta_l[c] = softplus_exact(bl[c]);
            sp_beta_r[c] = softplus_exact(br[c]);
            alpha_att_in[c] = [a_in[c * 2], a_in[c * 2 + 1]];
            beta_att_ext_l[c] = [ext_l[c * 2], ext_l[c * 2 + 1]];
            beta_att_ext_r[c] = [ext_r[c * 2], ext_r[c * 2 + 1]];
            delta_clitic[c] = dc[c];
        }

        let v_role = if fln.has_tensor(&format!("{prefix}.v_role")) {
            let vr_s = fln.slice_f32(&format!("{prefix}.v_role"))?;
            let mut vr = [[0.0f32; 8]; MAX_C];
            for c in 0..MAX_C {
                vr[c].copy_from_slice(&vr_s[c * 8..(c + 1) * 8]);
            }
            Some(vr)
        } else {
            None
        };

        Ok(Self {
            morph_bypass,
            mu,
            gamma_adj,
            sp_beta_l,
            sp_beta_r,
            alpha_att_in,
            beta_att_ext_l,
            beta_att_ext_r,
            delta_clitic,
            v_role,
        })
    }
}

pub struct AffixRotorView {
    pub num_rows: usize,
    pub rotor_cs: Vec<f32>,  // [num_rows * 32]
    pub affix_vec: Vec<f32>, // [num_rows * 32]
}

pub struct CrfHeadView<'a> {
    pub proj: QuantLinearView<'a>,
    pub width_emb: Option<&'a [f32]>, // [W, C, d_span], None when width-folded
    pub trans: &'a [f32],             // [4, 4]
    pub morph: Option<MorphHeadView>,
}

pub struct LayerView<'a> {
    pub kernel_size: usize,
    pub dilation: usize,
    pub attn_qkv: QuantLinearView<'a>,
    pub attn_out: QuantLinearView<'a>,
    pub delta_in: Option<QuantLinearView<'a>>,
    pub delta_out: Option<QuantLinearView<'a>>,
    pub ffn_up: QuantLinearView<'a>,
    pub ffn_down: QuantLinearView<'a>,
}

/// Zero-copy view of `.fln` tensors and precomputed F32 scales.
pub struct ModelWeights<'a> {
    pub cfg: EngineConfig,
    pub mphf: PtrHashView<'a>,
    pub katana_root: Option<KatanaRootView<'a>>,
    pub u2_aux: Option<U2AuxView<'a>>,
    pub is_lex_u4: bool,
    pub ngram_modulo: u32,
    pub lex_u8: &'a [u8],
    pub lex_scale_f16: &'a [u16],
    pub ngram_u8: &'a [u8],
    pub ngram_scale_f32: Vec<f32>,
    pub ngram_slot_w: &'a [f32], // [12, 64]
    pub ortho_f32: Vec<f32>,     // [4096, 64]
    pub morph_dw_w: &'a [f32],   // [3, 64]
    pub morph_dw_b: &'a [f32],   // [64]
    pub hnet_gate_w: &'a [f32],  // [65] or [69]
    pub hnet_gate_b: f32,
    pub affix_rotor: Option<AffixRotorView>,
    pub scout_fc1: QuantLinearView<'a>,
    pub scout_fc2: QuantLinearView<'a>,
    pub scout_head_w: &'a [f32], // [128]
    pub scout_head_b: f32,
    pub stem_proj: QuantLinearView<'a>,
    pub layers: Vec<LayerView<'a>>,
    pub crf_pii: CrfHeadView<'a>,
    pub crf_ner: Option<CrfHeadView<'a>>,
    pub rope_cos: Vec<f32>, // [MAX_CHUNK_M, 32]
    pub rope_sin: Vec<f32>, // [MAX_CHUNK_M, 32]
}

fn load_crf_heads<'a>(
    fln: &'a FlnFile,
    cfg: &EngineConfig,
) -> Result<(CrfHeadView<'a>, Option<CrfHeadView<'a>>), String> {
    let has_morph_head = cfg.crf_mode == "a8_morph416" && fln.has_tensor("pii_morph.morph_bypass");
    let pii_morph = if has_morph_head {
        Some(MorphHeadView::load(fln, "pii_morph")?)
    } else {
        None
    };

    let pii_width_emb = if cfg.width_folded || !fln.has_tensor("width_emb") {
        None
    } else {
        Some(fln.slice_f32("width_emb")?)
    };
    let crf_pii = CrfHeadView {
        proj: QuantLinearView::load(fln, "crf_proj")?,
        width_emb: pii_width_emb,
        trans: fln.slice_f32("crf_trans")?,
        morph: pii_morph,
    };

    let crf_ner = if fln.has_tensor("crf_ner_proj.weight") {
        let w_emb = if cfg.width_folded {
            None
        } else if fln.has_tensor("ner_width_emb") {
            Some(fln.slice_f32("ner_width_emb")?)
        } else {
            crf_pii.width_emb
        };
        let tr = if fln.has_tensor("ner_crf_trans") {
            fln.slice_f32("ner_crf_trans")?
        } else {
            crf_pii.trans
        };
        let ner_morph = if has_morph_head && fln.has_tensor("ner_morph.morph_bypass") {
            Some(MorphHeadView::load(fln, "ner_morph")?)
        } else {
            None
        };
        Some(CrfHeadView {
            proj: QuantLinearView::load(fln, "crf_ner_proj")?,
            width_emb: w_emb,
            trans: tr,
            morph: ner_morph,
        })
    } else {
        None
    };

    let crf_logical = 2 * MAX_C + 1 + cfg.max_span * MAX_C + 2 * MAX_C * cfg.d_span;
    if crf_pii.proj.n < crf_logical || crf_pii.proj.n > 416 {
        return Err(format!(
            "Unsupported crf_proj N={} for max_span={} (expected {}..=416)",
            crf_pii.proj.n, cfg.max_span, crf_logical
        ));
    }
    if let Some(we) = crf_pii.width_emb {
        if we.len() < cfg.max_span * MAX_C * 48 {
            return Err("width_emb too small for max_span".into());
        }
    }
    if let Some(ref cn) = crf_ner {
        if cn.proj.n != crf_pii.proj.n {
            return Err("crf_ner_proj shape mismatch".into());
        }
        if let Some(we) = cn.width_emb {
            if we.len() < cfg.max_span * MAX_C * 48 {
                return Err("ner_width_emb too small for max_span".into());
            }
        }
    }

    Ok((crf_pii, crf_ner))
}

fn build_rope_tables(cfg: &EngineConfig) -> (Vec<f32>, Vec<f32>) {
    let half_d = cfg.d_head / 2;
    let mut inv_freq = vec![0.0f32; half_d];
    for (i, slot) in inv_freq.iter_mut().enumerate().take(half_d) {
        *slot = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / (cfg.d_head as f32));
    }
    let max_m = cfg.max_chunk_tokens.max(MAX_CHUNK_M);
    let mut rope_cos = vec![0.0f32; max_m * half_d];
    let mut rope_sin = vec![0.0f32; max_m * half_d];
    for pos in 0..max_m {
        for i in 0..half_d {
            let ang = (pos as f32) * inv_freq[i];
            rope_cos[pos * half_d + i] = ang.cos();
            rope_sin[pos * half_d + i] = ang.sin();
        }
    }
    (rope_cos, rope_sin)
}

impl<'a> ModelWeights<'a> {
    pub fn from_fln(fln: &'a FlnFile) -> Result<Self, String> {
        let mut cfg = fln.config.clone();
        if cfg.d_model != D_MODEL || cfg.d_ff != D_FF {
            return Err(format!(
                "Unsupported backbone dims d_model={} d_ff={} (expected 256, 512)",
                cfg.d_model, cfg.d_ff
            ));
        }
        if cfg.max_span == 0 || cfg.max_span > MAX_W {
            return Err(format!(
                "Unsupported max_span={} (expected 1..={MAX_W})",
                cfg.max_span
            ));
        }

        let has_katana_v020 = fln.has_tensor("lex_meta")
            && fln.has_tensor("mphf_pilots_u8")
            && fln.has_tensor("affix_lut");

        let u2_aux = if has_katana_v020 {
            cfg.stem_mode = "katana_v020".to_string();
            Some(U2AuxView::from_fln(fln)?)
        } else if fln.has_tensor("u2_cjk_lo") {
            cfg.stem_mode = "u2".to_string();
            Some(U2AuxView::from_fln(fln)?)
        } else if cfg.stem_mode == "u2" || cfg.stem_mode == "katana_v020" {
            return Err(format!(
                "Model metadata specifies stem_mode='{}' but u2_* tables are missing",
                cfg.stem_mode
            ));
        } else {
            cfg.stem_mode = "v1".to_string();
            None
        };

        let num_buckets = fln
            .meta_raw
            .get("num_buckets")
            .and_then(|v| v.as_usize())
            .unwrap_or(cfg.mphf_buckets);
        let num_slots = fln
            .meta_raw
            .get("num_slots")
            .and_then(|v| v.as_usize())
            .unwrap_or(cfg.mphf_slots);

        static DUMMY_PILOTS_U16: [u16; 1] = [0];
        static DUMMY_FPS_I32: [i32; 1] = [0];

        let (mphf, katana_root) = if has_katana_v020 {
            let m61_base = if fln.has_tensor("m61_base_u64") {
                let sl = fln.slice_u64("m61_base_u64")?;
                if sl.is_empty() {
                    return Err("m61_base_u64 tensor is empty".into());
                }
                sl[0]
            } else if let Some(hex_s) = fln.meta_raw.get("m61_base_hex").and_then(|v| v.as_str()) {
                u64::from_str_radix(hex_s.trim_start_matches("0x"), 16)
                    .map_err(|e| format!("Invalid m61_base_hex '{hex_s}': {e}"))?
            } else if let (Some(lo), Some(hi)) = (
                fln.meta_raw.get("m61_base_lo32").and_then(|v| v.as_usize()),
                fln.meta_raw.get("m61_base_hi32").and_then(|v| v.as_usize()),
            ) {
                ((hi as u64) << 32) | ((lo as u64) & 0xFFFF_FFFF)
            } else {
                return Err("katana_v020 .fln requires m61_base_u64 tensor or m61_base_hex".into());
            };
            let pilots_u8 = fln.slice_u8("mphf_pilots_u8")?;
            let lex_meta = fln.slice_u64("lex_meta")?;
            let affix_lut = fln.slice_u64("affix_lut")?;
            let inner_chain_keys: &'a [u32] = if fln.has_tensor("inner_chain_keys") {
                let i32s = fln.slice_i32("inner_chain_keys")?;
                unsafe { core::slice::from_raw_parts(i32s.as_ptr() as *const u32, i32s.len()) }
            } else {
                &[]
            };
            let kr = KatanaRootView::new(
                m61_base,
                num_buckets,
                num_slots,
                pilots_u8,
                lex_meta,
                affix_lut,
                inner_chain_keys,
            )?;
            let dummy_mphf = PtrHashView::new(1, 1, &DUMMY_PILOTS_U16, &DUMMY_FPS_I32)?;
            (dummy_mphf, Some(kr))
        } else {
            let pilots = fln.slice_u16("mphf_pilots")?;
            let slot_fps = fln.slice_i32("lex_fp")?;
            (
                PtrHashView::new(num_buckets, num_slots, pilots, slot_fps)?,
                None,
            )
        };

        let (lex_desc, lex_u8) = fln.raw_bytes("lex_emb")?;
        let is_lex_u4 = (lex_desc.ndim >= 2 && lex_desc.shape[1] == cfg.d_lex / 2)
            || (cfg.lex_bits == 4 && lex_u8.len() == num_slots * (cfg.d_lex / 2));
        if is_lex_u4 {
            cfg.lex_bits = 4;
        }
        let req_lex_bytes = num_slots * (if is_lex_u4 { 32 } else { 64 });
        if lex_u8.len() < req_lex_bytes {
            return Err(format!(
                "lex_emb byte_len {} < required {} (slots={num_slots}, u4={is_lex_u4})",
                lex_u8.len(),
                req_lex_bytes
            ));
        }
        let lex_scale_f16: &'a [u16] = if has_katana_v020 {
            &[]
        } else {
            let sc = fln.slice_u16("lex_scale")?;
            if sc.len() < num_slots {
                return Err(format!(
                    "lex_scale len {} < num_slots {}",
                    sc.len(),
                    num_slots
                ));
            }
            sc
        };

        let ngram_modulo = (cfg.ngram_vocab_size.saturating_sub(1)).max(1) as u32;
        let ngram_u8 = fln.slice_u8("ngram_emb")?;
        if ngram_u8.len() < cfg.ngram_vocab_size * 64 {
            return Err(format!(
                "ngram_emb byte_len {} < {}",
                ngram_u8.len(),
                cfg.ngram_vocab_size * 64
            ));
        }
        let ngram_scale_f16 = fln.slice_u16("ngram_scale")?;
        if ngram_scale_f16.len() < cfg.ngram_vocab_size {
            return Err("ngram_scale length < ngram_vocab_size".into());
        }
        let ngram_scale_f32: Vec<f32> = ngram_scale_f16.iter().map(|&b| f16_to_f32(b)).collect();
        let ngram_slot_w = fln.slice_f32("ngram_slot_w")?;

        let ortho_f16 = fln.slice_u16("ortho_emb")?;
        let ortho_f32: Vec<f32> = ortho_f16.iter().map(|&b| f16_to_f32(b)).collect();

        let morph_dw_w = fln.slice_f32("morph_dw_w")?;
        let morph_dw_b = fln.slice_f32("morph_dw_b")?;
        let hnet_gate_w = fln.slice_f32("hnet_gate_w")?;
        let hnet_gate_b = fln.slice_f32("hnet_gate_b")?[0];

        let affix_rotor = if cfg.use_affix_rotor && fln.has_tensor("affix_rotor_cs") {
            let rcs_f16 = fln.slice_u16("affix_rotor_cs")?;
            let av_f16 = fln.slice_u16("affix_vec")?;
            if rcs_f16.len() % 32 != 0 || av_f16.len() != rcs_f16.len() {
                return Err("affix_rotor_cs / affix_vec shape mismatch".into());
            }
            let num_rows = rcs_f16.len() / 32;
            Some(AffixRotorView {
                num_rows,
                rotor_cs: rcs_f16.iter().map(|&b| f16_to_f32(b)).collect(),
                affix_vec: av_f16.iter().map(|&b| f16_to_f32(b)).collect(),
            })
        } else {
            None
        };

        let scout_fc1 = QuantLinearView::load(fln, "scout_fc1")?;
        let scout_fc2 = QuantLinearView::load_with_opts(fln, "scout_fc2", None, cfg.bent_presign)?;
        let scout_head_w = fln.slice_f32("scout_head_w")?;
        let scout_head_b = fln.slice_f32("scout_head_b")?[0];
        let stem_proj = QuantLinearView::load_with_opts(fln, "stem_proj", None, cfg.bent_presign)?;

        let delta_fwht_ov = if cfg.delta_fwht128 { Some(128) } else { None };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let pfx = format!("layers.{l}");
            let attn_qkv = QuantLinearView::load(fln, &format!("{pfx}.attn_qkv"))?;
            let attn_out = QuantLinearView::load(fln, &format!("{pfx}.attn_out"))?;
            let has_delta = fln.has_tensor(&format!("{pfx}.delta_in.weight"));
            let (delta_in, delta_out) = if has_delta {
                (
                    Some(QuantLinearView::load(fln, &format!("{pfx}.delta_in"))?),
                    Some(QuantLinearView::load_with_opts(
                        fln,
                        &format!("{pfx}.delta_out"),
                        delta_fwht_ov,
                        false,
                    )?),
                )
            } else {
                (None, None)
            };
            let ffn_up = QuantLinearView::load(fln, &format!("{pfx}.ffn_up"))?;
            let ffn_down = QuantLinearView::load_with_opts(
                fln,
                &format!("{pfx}.ffn_down"),
                None,
                cfg.bent_presign,
            )?;

            layers.push(LayerView {
                kernel_size: *cfg.layer_kernels.get(l).unwrap_or(&3),
                dilation: *cfg.layer_dilations.get(l).unwrap_or(&1),
                attn_qkv,
                attn_out,
                delta_in,
                delta_out,
                ffn_up,
                ffn_down,
            });
        }

        let (crf_pii, crf_ner) = load_crf_heads(fln, &cfg)?;
        let (rope_cos, rope_sin) = build_rope_tables(&cfg);

        Ok(Self {
            cfg,
            mphf,
            katana_root,
            u2_aux,
            is_lex_u4,
            ngram_modulo,
            lex_u8,
            lex_scale_f16,
            ngram_u8,
            ngram_scale_f32,
            ngram_slot_w,
            ortho_f32,
            morph_dw_w,
            morph_dw_b,
            hnet_gate_w,
            hnet_gate_b,
            affix_rotor,
            scout_fc1,
            scout_fc2,
            scout_head_w,
            scout_head_b,
            stem_proj,
            layers,
            crf_pii,
            crf_ner,
            rope_cos,
            rope_sin,
        })
    }
}

/// Fixed per-thread workspace (`<= 512 KB`, 64-byte aligned, zero runtime malloc).
#[repr(align(64))]
pub struct ThreadWorkspace {
    pub tok_ring: [TokFeat; MAX_WINDOW_TOKENS], // 10,240 B (10.0 KB)
    pub tok_scratch: TokenizerScratch,          //  1,040 B ( 1.0 KB)
    pub x: [f32; MAX_CHUNK_M * D_MODEL],        // 196,608 B (192.0 KB)
    pub buf_a: [f32; MAX_CHUNK_M * D_MODEL],    // 196,608 B (192.0 KB)
    pub buf_scratch: [f32; 15_360],             //  61,440 B ( 60.0 KB)
    pub u_pad: [u8; MAX_CHUNK_M * D_MODEL],     //  49,152 B ( 48.0 KB)
    pub row_scales: [f32; MAX_CHUNK_M],         //     768 B
    pub acc_i32: [i32; 1_536],                  //   6,144 B (  6.0 KB, 48x32 L1 tile)
    pub viterbi_back: [u16; (MAX_CHUNK_M + 1) * 4], //   1,544 B
}

// Compile-time check that `ThreadWorkspace <= 512 KB` (`524,288` bytes).
const _: () = assert!(core::mem::size_of::<ThreadWorkspace>() <= 512 * 1024);

impl ThreadWorkspace {
    /// Allocate directly on the heap via `alloc_zeroed` so worker stacks stay small.
    pub fn new_boxed() -> Box<Self> {
        let layout = core::alloc::Layout::new::<Self>();
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}
