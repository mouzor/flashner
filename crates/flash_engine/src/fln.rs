//! Single-file `.fln` 64-byte aligned zero-copy mmap reader & config loader.
//!
//! Layout:
//! - Magic `b"FLNR\x01\x00\x00\x00"`
//! - 64B header `<IIIIQQQQQ` (with fallback auto-detection for `<IQQIQI`)
//! - 80B tensor directory entries `<40sII4IQQ` (`name[40]`, `dtype`, `ndim`, `shape[4]`, `offset`, `byte_len`)
//! - 64-byte aligned payloads mapped zero-copy directly from OS page cache.

use std::collections::HashMap;
use std::path::Path;

use crate::json_lite::{parse_json_bytes, JsonVal};
use crate::mmap::ReadOnlyMmap;

pub const FLN_MAGIC: [u8; 8] = *b"FLNR\x01\x00\x00\x00";

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FlnDType {
    F32 = 0,
    F16 = 1,
    I32 = 2,
    U16 = 3,
    U8 = 4,
    I8VnniTile = 5,
    U4TmacLut = 6,
}

impl FlnDType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::I32),
            3 => Ok(Self::U16),
            4 => Ok(Self::U8),
            5 => Ok(Self::I8VnniTile),
            6 => Ok(Self::U4TmacLut),
            _ => Err(format!("Unsupported .fln tensor dtype code: {v}")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorDesc {
    pub name: String,
    pub dtype: FlnDType,
    pub ndim: usize,
    pub shape: [usize; 4],
    pub offset: usize,
    pub byte_len: usize,
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub d_model: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub d_head: usize,
    pub window_radius: usize,
    pub rope_theta: f32,
    pub delta_layers: Vec<usize>,
    pub n_delta_heads: usize,
    pub d_delta_k: usize,
    pub d_delta_v: usize,
    pub layer_kernels: Vec<usize>,
    pub layer_dilations: Vec<usize>,
    pub stem_mode: String,
    pub lex_bits: usize,
    pub v_lex: usize,
    pub mphf_buckets: usize,
    pub mphf_slots: usize,
    pub d_lex: usize,
    pub ngram_vocab_size: usize,
    pub num_ngrams: usize,
    pub d_ngram: usize,
    pub ortho_vocab_size: usize,
    pub d_ortho: usize,
    pub d_scout: usize,
    pub labels: Vec<String>,
    pub num_labels: usize,
    pub max_span: usize,
    pub d_span: usize,
    pub max_chunk_tokens: usize,
    pub stride_tokens: usize,
    pub gate_threshold: f32,
    pub ner_gate_threshold: f32,
    pub quant_mode: String,
    // v0.2.0 core feature flags (default false for full v0.1.0 / multi compatibility)
    pub bent_presign: bool,
    pub delta_fwht128: bool,
    pub delta_pre_write_read: bool,
    pub delta_per_head_rms: bool,
    pub width_folded: bool,
    pub use_affix_rotor: bool,
    pub num_affixes: usize,
    pub hnet_v2_extra: usize,
    pub crf_mode: String,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            d_model: 256,
            n_layers: 6,
            d_ff: 512,
            n_heads: 4,
            d_head: 64,
            window_radius: 12,
            rope_theta: 10000.0,
            delta_layers: vec![1, 3, 5],
            n_delta_heads: 4,
            d_delta_k: 32,
            d_delta_v: 32,
            layer_kernels: vec![3, 3, 5, 3, 5, 3],
            layer_dilations: vec![1, 1, 1, 2, 1, 1],
            stem_mode: "v1".to_string(),
            lex_bits: 8,
            v_lex: 81920,
            mphf_buckets: 16384,
            mphf_slots: 86016,
            d_lex: 64,
            ngram_vocab_size: 32768,
            num_ngrams: 12,
            d_ngram: 64,
            ortho_vocab_size: 4096,
            d_ortho: 64,
            d_scout: 64,
            labels: vec!["PER".to_string(), "LOC".to_string(), "ORG".to_string()],
            num_labels: 3,
            max_span: 20,
            d_span: 48,
            max_chunk_tokens: 192,
            stride_tokens: 160,
            gate_threshold: -4.5,
            ner_gate_threshold: -4.5,
            quant_mode: "int8_vnni".to_string(),
            bent_presign: false,
            delta_fwht128: false,
            delta_pre_write_read: false,
            delta_per_head_rms: false,
            width_folded: false,
            use_affix_rotor: false,
            num_affixes: 512,
            hnet_v2_extra: 5,
            crf_mode: String::new(),
        }
    }
}

impl EngineConfig {
    pub fn from_json(meta: &HashMap<String, JsonVal>) -> Self {
        let mut cfg = Self::default();
        if let Some(v) = meta.get("d_model").and_then(|x| x.as_usize()) {
            cfg.d_model = v;
        }
        if let Some(v) = meta.get("n_layers").and_then(|x| x.as_usize()) {
            cfg.n_layers = v;
        }
        if let Some(v) = meta.get("d_ff").and_then(|x| x.as_usize()) {
            cfg.d_ff = v;
        }
        if let Some(v) = meta.get("n_heads").and_then(|x| x.as_usize()) {
            cfg.n_heads = v;
        }
        if let Some(v) = meta.get("d_head").and_then(|x| x.as_usize()) {
            cfg.d_head = v;
        }
        if let Some(v) = meta.get("window_radius").and_then(|x| x.as_usize()) {
            cfg.window_radius = v;
        }
        if let Some(v) = meta.get("rope_theta").and_then(|x| x.as_f64()) {
            cfg.rope_theta = v as f32;
        }
        if let Some(arr) = meta.get("delta_layers").and_then(|x| x.as_arr()) {
            cfg.delta_layers = arr.iter().filter_map(|x| x.as_usize()).collect();
        }
        if let Some(v) = meta.get("n_delta_heads").and_then(|x| x.as_usize()) {
            cfg.n_delta_heads = v;
        }
        if let Some(v) = meta.get("d_delta_k").and_then(|x| x.as_usize()) {
            cfg.d_delta_k = v;
        }
        if let Some(v) = meta.get("d_delta_v").and_then(|x| x.as_usize()) {
            cfg.d_delta_v = v;
        }
        if let Some(arr) = meta.get("layer_kernels").and_then(|x| x.as_arr()) {
            cfg.layer_kernels = arr.iter().filter_map(|x| x.as_usize()).collect();
        }
        if let Some(arr) = meta.get("layer_dilations").and_then(|x| x.as_arr()) {
            cfg.layer_dilations = arr.iter().filter_map(|x| x.as_usize()).collect();
        }
        if let Some(s) = meta.get("stem_mode").and_then(|x| x.as_str()) {
            cfg.stem_mode = s.to_string();
        } else if meta.contains_key("u2_stem_version") {
            cfg.stem_mode = "u2".to_string();
        }
        if let Some(v) = meta.get("lex_bits").and_then(|x| x.as_usize()) {
            cfg.lex_bits = v;
        } else if meta.get("lex_quant").and_then(|x| x.as_str()) == Some("u4_zp8") {
            cfg.lex_bits = 4;
        }
        if let Some(v) = meta.get("v_lex").and_then(|x| x.as_usize()) {
            cfg.v_lex = v;
        }
        if let Some(v) = meta.get("mphf_buckets").and_then(|x| x.as_usize()) {
            cfg.mphf_buckets = v;
        }
        if let Some(v) = meta
            .get("mphf_slots")
            .or_else(|| meta.get("table_cap"))
            .and_then(|x| x.as_usize())
        {
            cfg.mphf_slots = v;
        }
        if let Some(v) = meta.get("d_lex").and_then(|x| x.as_usize()) {
            cfg.d_lex = v;
        }
        if let Some(v) = meta.get("ngram_vocab_size").and_then(|x| x.as_usize()) {
            cfg.ngram_vocab_size = v;
        }
        if let Some(v) = meta.get("num_ngrams").and_then(|x| x.as_usize()) {
            cfg.num_ngrams = v;
        }
        if let Some(v) = meta.get("d_ngram").and_then(|x| x.as_usize()) {
            cfg.d_ngram = v;
        }
        if let Some(v) = meta.get("ortho_vocab_size").and_then(|x| x.as_usize()) {
            cfg.ortho_vocab_size = v;
        }
        if let Some(v) = meta.get("d_ortho").and_then(|x| x.as_usize()) {
            cfg.d_ortho = v;
        }
        if let Some(v) = meta.get("d_scout").and_then(|x| x.as_usize()) {
            cfg.d_scout = v;
        }
        if let Some(arr) = meta.get("labels").and_then(|x| x.as_arr()) {
            let lbs: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
            if !lbs.is_empty() {
                cfg.num_labels = lbs.len();
                cfg.labels = lbs;
            }
        }
        if let Some(v) = meta.get("num_labels").and_then(|x| x.as_usize()) {
            cfg.num_labels = v;
        }
        if let Some(v) = meta.get("max_span").and_then(|x| x.as_usize()) {
            cfg.max_span = v;
        }
        if let Some(v) = meta.get("d_span").and_then(|x| x.as_usize()) {
            cfg.d_span = v;
        }
        if let Some(v) = meta.get("max_chunk_tokens").and_then(|x| x.as_usize()) {
            cfg.max_chunk_tokens = v;
        }
        if let Some(v) = meta.get("stride_tokens").and_then(|x| x.as_usize()) {
            cfg.stride_tokens = v;
        }
        if let Some(v) = meta.get("gate_threshold").and_then(|x| x.as_f64()) {
            cfg.gate_threshold = v as f32;
            cfg.ner_gate_threshold = v as f32;
        }
        if let Some(v) = meta.get("ner_gate_threshold").and_then(|x| x.as_f64()) {
            cfg.ner_gate_threshold = v as f32;
        }
        if let Some(s) = meta.get("quant_mode").and_then(|x| x.as_str()) {
            cfg.quant_mode = s.to_string();
        }
        if let Some(b) = meta.get("bent_presign").and_then(json_flag) {
            cfg.bent_presign = b;
        }
        if let Some(b) = meta.get("delta_fwht128").and_then(json_flag) {
            cfg.delta_fwht128 = b;
        }
        if let Some(b) = meta
            .get("delta_pre_write_read")
            .or_else(|| meta.get("pre_write_delta"))
            .and_then(json_flag)
        {
            cfg.delta_pre_write_read = b;
        }
        if let Some(b) = meta
            .get("delta_per_head_rms")
            .or_else(|| meta.get("per_head_delta_rms"))
            .and_then(json_flag)
        {
            cfg.delta_per_head_rms = b;
        }
        if let Some(b) = meta.get("width_folded").and_then(json_flag) {
            cfg.width_folded = b;
        }
        if let Some(b) = meta.get("use_affix_rotor").and_then(json_flag) {
            cfg.use_affix_rotor = b;
        }
        if let Some(v) = meta.get("num_affixes").and_then(|x| x.as_usize()) {
            cfg.num_affixes = v;
        }
        if let Some(v) = meta.get("hnet_v2_extra").and_then(|x| x.as_usize()) {
            cfg.hnet_v2_extra = v;
        }
        if let Some(s) = meta.get("crf_mode").and_then(|x| x.as_str()) {
            cfg.crf_mode = s.to_string();
        }
        cfg
    }
}

/// Accept JSON `true/false` or numeric `0/1` feature flags.
fn json_flag(v: &JsonVal) -> Option<bool> {
    v.as_bool().or_else(|| v.as_f64().map(|x| x != 0.0))
}

#[inline(always)]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Exact IEEE-754 binary16 (`f16` bits) to `f32` conversion.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        let f_bits = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(f_bits);
    }
    let f_bits = sign | ((exp + 112) << 23) | (mant << 13);
    f32::from_bits(f_bits)
}

pub struct FlnFile {
    mmap: ReadOnlyMmap,
    pub flags: u32,
    pub config: EngineConfig,
    pub meta_raw: HashMap<String, JsonVal>,
    tensors: HashMap<String, TensorDesc>,
}

impl FlnFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = ReadOnlyMmap::open(path)
            .map_err(|e| format!("Failed to mmap .fln file '{}': {e}", path.display()))?;
        let bytes = mmap.as_bytes();
        if bytes.len() < 64 {
            return Err(format!(
                ".fln file too small ({} bytes < 64B header)",
                bytes.len()
            ));
        }
        if bytes[0..8] != FLN_MAGIC {
            return Err("Invalid .fln magic header (expected FLNR\\x01\\x00\\x00\\x00)".into());
        }

        let header_size = read_u32_le(bytes, 8) as usize;
        if header_size != 64 {
            return Err(format!(
                "Unsupported .fln header_size={header_size} (expected 64)"
            ));
        }

        // Primary header layout `<8sIIIIQQQQQ`:
        // 8:header_size(u32), 12:flags(u32), 16:num_tensors(u32), 20:entry_size(u32),
        // 24:json_meta_offset(u64), 32:json_meta_len(u64), 40:table_offset(u64), 48:data_offset(u64), 56:reserved(u64)
        let cand_entry_sz = read_u32_le(bytes, 20) as usize;
        let cand_json_off = read_u64_le(bytes, 24) as usize;

        let (flags, num_tensors, entry_size, json_off, json_len, table_off) =
            if (cand_entry_sz == 80 || cand_entry_sz == 64)
                && cand_json_off >= 64
                && cand_json_off < bytes.len()
            {
                (
                    read_u32_le(bytes, 12),
                    read_u32_le(bytes, 16) as usize,
                    cand_entry_sz,
                    cand_json_off,
                    read_u64_le(bytes, 32) as usize,
                    read_u64_le(bytes, 40) as usize,
                )
            } else {
                // Fallback `<8sIQQIQI` layout:
                // 8:header_size(u32), 12:json_off(u64), 20:json_len(u64), 28:num_tensors(u32), 32:table_off(u64), 40:flags(u32), 44:entry_sz(u32)
                let esz = {
                    let v = read_u32_le(bytes, 44) as usize;
                    if v == 64 || v == 80 {
                        v
                    } else {
                        80
                    }
                };
                (
                    read_u32_le(bytes, 40),
                    read_u32_le(bytes, 28) as usize,
                    esz,
                    read_u64_le(bytes, 12) as usize,
                    read_u64_le(bytes, 20) as usize,
                    read_u64_le(bytes, 32) as usize,
                )
            };

        if json_off.saturating_add(json_len) > bytes.len() {
            return Err("JSON metadata range out of bounds in .fln".into());
        }
        let json_slice = &bytes[json_off..json_off + json_len];
        let json_end = json_slice
            .iter()
            .rposition(|&b| b != 0)
            .map(|i| i + 1)
            .unwrap_or(0);
        let meta_val = if json_end > 0 {
            parse_json_bytes(&json_slice[..json_end])?
        } else {
            JsonVal::Obj(HashMap::new())
        };
        let meta_raw = meta_val
            .as_obj()
            .cloned()
            .ok_or_else(|| ".fln JSON metadata root must be an object".to_string())?;
        let config = EngineConfig::from_json(&meta_raw);

        let dir_bytes_needed = num_tensors
            .checked_mul(entry_size)
            .ok_or_else(|| "Directory size overflow".to_string())?;
        if table_off.saturating_add(dir_bytes_needed) > bytes.len() {
            return Err("Tensor directory range out of bounds in .fln".into());
        }

        let name_len = if entry_size == 80 { 40usize } else { 24usize };
        let mut tensors = HashMap::with_capacity(num_tensors);

        for i in 0..num_tensors {
            let base = table_off + i * entry_size;
            let raw_name = &bytes[base..base + name_len];
            let nul_pos = raw_name.iter().position(|&b| b == 0).unwrap_or(name_len);
            let name = core::str::from_utf8(&raw_name[..nul_pos])
                .map_err(|_| format!("Invalid UTF-8 tensor name at index {i}"))?
                .to_string();

            let p = base + name_len;
            let dtype = FlnDType::from_u32(read_u32_le(bytes, p))?;
            let ndim = read_u32_le(bytes, p + 4) as usize;
            let s0 = read_u32_le(bytes, p + 8) as usize;
            let s1 = read_u32_le(bytes, p + 12) as usize;
            let s2 = read_u32_le(bytes, p + 16) as usize;
            let s3 = read_u32_le(bytes, p + 20) as usize;
            let offset = read_u64_le(bytes, p + 24) as usize;
            let byte_len = read_u64_le(bytes, p + 32) as usize;

            if (offset & 63) != 0 {
                return Err(format!(
                    "Tensor '{name}' offset {offset} is not 64-byte aligned"
                ));
            }
            if offset.saturating_add(byte_len) > bytes.len() {
                return Err(format!("Tensor '{name}' payload exceeds .fln file size"));
            }

            tensors.insert(
                name.clone(),
                TensorDesc {
                    name,
                    dtype,
                    ndim,
                    shape: [s0, s1, s2, s3],
                    offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            flags,
            config,
            meta_raw,
            tensors,
        })
    }

    #[inline(always)]
    pub fn file_size_bytes(&self) -> usize {
        self.mmap.len()
    }

    #[inline(always)]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    #[inline(always)]
    pub fn desc(&self, name: &str) -> Option<&TensorDesc> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.tensors.keys().map(|s| s.as_str()).collect();
        v.sort_unstable();
        v
    }

    #[inline(always)]
    pub fn raw_bytes(&self, name: &str) -> Result<(&TensorDesc, &[u8]), String> {
        let d = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing required tensor '{name}' in .fln"))?;
        let sl = &self.mmap.as_bytes()[d.offset..d.offset + d.byte_len];
        Ok((d, sl))
    }

    #[inline(always)]
    pub fn slice_f32(&self, name: &str) -> Result<&[f32], String> {
        let (d, sl) = self.raw_bytes(name)?;
        if d.dtype != FlnDType::F32 {
            return Err(format!("Expected F32 for '{name}', got {:?}", d.dtype));
        }
        if sl.len() % 4 != 0 {
            return Err(format!("Misaligned F32 byte_len for '{name}'"));
        }
        // SAFETY: `d.offset` is 64-byte aligned and mmap base is OS page aligned.
        Ok(unsafe { core::slice::from_raw_parts(sl.as_ptr() as *const f32, sl.len() / 4) })
    }

    #[inline(always)]
    pub fn slice_u16(&self, name: &str) -> Result<&[u16], String> {
        let (d, sl) = self.raw_bytes(name)?;
        if d.dtype != FlnDType::U16 && d.dtype != FlnDType::F16 {
            return Err(format!("Expected U16/F16 for '{name}', got {:?}", d.dtype));
        }
        if sl.len() % 2 != 0 {
            return Err(format!("Misaligned U16 byte_len for '{name}'"));
        }
        Ok(unsafe { core::slice::from_raw_parts(sl.as_ptr() as *const u16, sl.len() / 2) })
    }

    #[inline(always)]
    pub fn slice_i32(&self, name: &str) -> Result<&[i32], String> {
        let (d, sl) = self.raw_bytes(name)?;
        if d.dtype != FlnDType::I32 {
            return Err(format!("Expected I32 for '{name}', got {:?}", d.dtype));
        }
        if sl.len() % 4 != 0 {
            return Err(format!("Misaligned I32 byte_len for '{name}'"));
        }
        Ok(unsafe { core::slice::from_raw_parts(sl.as_ptr() as *const i32, sl.len() / 4) })
    }

    #[inline(always)]
    pub fn slice_u64(&self, name: &str) -> Result<&[u64], String> {
        let (_, sl) = self.raw_bytes(name)?;
        if sl.len() % 8 != 0 {
            return Err(format!("Misaligned U64 byte_len for '{name}'"));
        }
        Ok(unsafe { core::slice::from_raw_parts(sl.as_ptr() as *const u64, sl.len() / 8) })
    }

    #[inline(always)]
    pub fn slice_u8(&self, name: &str) -> Result<&[u8], String> {
        let (_, sl) = self.raw_bytes(name)?;
        Ok(sl)
    }

    #[inline(always)]
    pub fn slice_i8(&self, name: &str) -> Result<&[i8], String> {
        let (_, sl) = self.raw_bytes(name)?;
        Ok(unsafe { core::slice::from_raw_parts(sl.as_ptr() as *const i8, sl.len()) })
    }
}
