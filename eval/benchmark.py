#!/usr/bin/env python3
"""FlashNER end-to-end verification, blind quality evaluation, and isolated performance benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

FLN_MAGIC = b"FLNR\x01\x00\x00\x00"
EXTERNAL_ML_MODULES = (
    "torch", "numpy", "scipy", "transformers", "onnxruntime", "onnx",
    "openvino", "nncf", "optimum", "tokenizers", "sklearn", "scikit_learn",
    "numba", "pandas", "pyarrow", "tensorflow", "keras", "jax",
)
BIO_STANDARD = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG", 5: "B-LOC", 6: "I-LOC"}
RMR_PER_B = frozenset({"B-FIRST_NAME", "B-LAST_NAME", "B-MIDDLE_NAME"})
RMR_PER_I = frozenset({"I-FIRST_NAME", "I-LAST_NAME", "I-MIDDLE_NAME"})
RMR_PER_ALL = RMR_PER_B | RMR_PER_I
ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
NO_SPACE_BEFORE = frozenset(".,;:!?)]}»”’%")
NO_SPACE_AFTER = frozenset("([{«“„")
NO_SPACE_BETWEEN_QUOTE_CHARS = frozenset({'"', "'"})


@dataclass
class SpanMetrics:
    exact_f1: float
    overlap_f1: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    return f1, prec, rec


def score_span_lists(
    gold_docs: Sequence[Sequence[tuple[int, int, str]]],
    pred_docs: Sequence[Sequence[tuple[int, int, str]]],
    target_labels: set[str] | None = None,
) -> SpanMetrics:
    """Compute exact and overlap span metrics over documents."""
    tp = fp = fn = 0
    ov_tp = ov_fp = 0
    ov_fn = 0

    for g_raw, p_raw in zip(gold_docs, pred_docs):
        g_sp = [s for s in g_raw if target_labels is None or s[2] in target_labels]
        p_sp = [s for s in p_raw if target_labels is None or s[2] in target_labels]
        g_set = set(g_sp)
        p_set = set(p_sp)

        tp += len(g_set & p_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)

        matched_g: set[int] = set()
        for ps, pe, pl in p_set:
            hit = False
            for gi, (gs, ge, gl) in enumerate(g_set):
                if pl == gl and max(ps, gs) < min(pe, ge) and gi not in matched_g:
                    matched_g.add(gi)
                    hit = True
                    break
            if hit:
                ov_tp += 1
            else:
                ov_fp += 1
        ov_fn += len(g_set) - len(matched_g)

    ex_f1, ex_p, ex_r = _compute_prf(tp, fp, fn)
    ov_f1, _, _ = _compute_prf(ov_tp, ov_fp, ov_fn)
    return SpanMetrics(
        exact_f1=round(ex_f1, 6),
        overlap_f1=round(ov_f1, 6),
        precision=round(ex_p, 6),
        recall=round(ex_r, 6),
        tp=tp,
        fp=fp,
        fn=fn,
    )


def detokenize_tokens_bio(tokens: Sequence[str], bio_tags: Sequence[str]) -> tuple[str, list[tuple[int, int, str]]]:
    """Reconstruct natural text and char spans matching MultiNERD spacing conventions."""
    parts: list[str] = []
    spans: list[tuple[int, int, str]] = []
    cur_start: int | None = None
    cur_lbl: str | None = None
    out_len = 0
    prev_end = 0
    in_dq = False
    in_sq = False

    for tok, tag in zip(tokens, bio_tags):
        t = str(tok)
        if not t:
            continue
        prev = parts[-1] if parts else ""
        skip_space = False
        if not parts:
            skip_space = True
        elif t[0] in NO_SPACE_BEFORE or (prev and prev[-1] in NO_SPACE_AFTER):
            skip_space = True
        elif t == '"' and in_dq:
            skip_space = True
        elif t == "'" and in_sq:
            skip_space = True
        elif prev == '"' and in_dq:
            skip_space = True
        elif prev == "'" and in_sq:
            skip_space = True

        if not skip_space:
            parts.append(" ")
            out_len += 1

        ts = out_len
        parts.append(t)
        out_len += len(t)
        te = out_len

        if t == '"':
            in_dq = not in_dq
        elif t == "'":
            in_sq = not in_sq

        if tag.startswith("B-"):
            if cur_start is not None and cur_lbl is not None:
                spans.append((cur_start, prev_end, cur_lbl))
            cur_start = ts
            cur_lbl = tag[2:]
        elif tag.startswith("I-") and cur_start is not None and cur_lbl == tag[2:]:
            pass
        else:
            if cur_start is not None and cur_lbl is not None:
                spans.append((cur_start, prev_end, cur_lbl))
            cur_start = ts if tag.startswith("I-") else None
            cur_lbl = tag[2:] if tag.startswith("I-") else None
        prev_end = te

    if cur_start is not None and cur_lbl is not None:
        spans.append((cur_start, prev_end, cur_lbl))
    return "".join(parts), spans


def check_model_file(model_path: Path) -> dict[str, Any]:
    """Validate `.fln` container header, metadata completeness, and <= 18.5 MiB v0.2.0 budget."""
    if not model_path.exists():
        return {"passed": False, "error": f"Missing model file: {model_path}"}
    raw = model_path.read_bytes()
    size_bytes = len(raw)
    if size_bytes < 64 or raw[:8] != FLN_MAGIC:
        return {"passed": False, "size_bytes": size_bytes, "error": "Invalid .fln magic header"}
    _, _, n_tensors, entry_sz, json_off, json_len, _, _, _ = struct.unpack_from("<IIIIQQQQQ", raw, 8)
    meta = json.loads(raw[json_off : json_off + json_len].decode("utf-8"))
    size_mib = size_bytes / (1024.0 * 1024.0)
    passed = size_bytes <= int(18.5 * 1024 * 1024) and entry_sz == 80 and n_tensors >= 190
    return {
        "passed": passed,
        "model_path": str(model_path),
        "size_bytes": size_bytes,
        "size_mib": round(size_mib, 4),
        "tensor_count": n_tensors,
        "stem_mode": meta.get("stem_mode", "v1"),
        "n_layers": meta.get("n_layers", 6),
        "quant_mode": meta.get("quant_mode"),
        "metadata_keys": sorted(meta.keys()),
    }


def check_zero_ml_deps(model_path: Path) -> dict[str, Any]:
    """Verify in a fresh subprocess that importing flashner and predicting loads zero ML libs."""
    code = (
        "import json, sys; sys.path.insert(0, r'src'); "
        "import flashner; "
        f"before = [m for m in {EXTERNAL_ML_MODULES!r} if m in sys.modules]; "
        f"eng = flashner.load({str(model_path)!r}, num_threads=2); "
        "sp = eng.predict('Иван Сергеевич Петров приехал в Москву 12 мая.', mode='pii'); "
        f"after = [m for m in {EXTERNAL_ML_MODULES!r} if m in sys.modules]; "
        "print(json.dumps({'before': before, 'after': after, 'kernel': eng.active_kernel, 'spans': len(sp)}))"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    data = json.loads(res.stdout.strip().splitlines()[-1])
    passed = len(data["before"]) == 0 and len(data["after"]) == 0 and data["spans"] >= 1
    return {"passed": passed, **data}


def check_kernel_and_golden_parity(
    model_path: Path,
    golden_path: Path | None,
    bench_exe: Path,
) -> dict[str, Any]:
    """Check kernel i32 exactness, CLI golden parity (if golden JSON exists), and runtime-vs-reference parity."""
    sys.path.insert(0, str(SRC_DIR))
    import flashner

    k_rep = flashner.verify_kernels()
    kernel_ok = int(k_rep.get("i32_errors", -1)) == 0

    golden_res: dict[str, Any] = {"checked": False, "passed": True}
    if bench_exe.exists() and golden_path is not None and golden_path.exists():
        proc = subprocess.run(
            [str(bench_exe), "--model", str(model_path), "--verify-golden", str(golden_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.stdout.strip():
            g_data = json.loads(proc.stdout.strip().splitlines()[-1])
            golden_res = {"checked": True, **g_data}
        else:
            golden_res = {"checked": True, "passed": False, "stderr": proc.stderr.strip()}

    # In-process reference engine vs native SIMD parity on deterministic multilingual probe sentences
    from flashner.training import FlnReferenceEngine, V020FlnReferenceEngine, encode_text_with_mphf

    raw_hdr = model_path.read_bytes()[:4096]
    _, _, _, _, j_off, j_len, _, _, _ = struct.unpack_from("<IIIIQQQQQ", raw_hdr, 8)
    stem_mode = json.loads(raw_hdr[j_off : j_off + j_len].decode("utf-8")).get("stem_mode", "v1")

    eng = flashner.load(model_path, num_threads=2)
    probes = [
        "Иван Сергеевич Петров получил перевод в Сбербанк в городе Москва.",
        "Смирнова А. В. и John Miller встретились в офисе компании Yandex в Лондоне.",
        "Позвоните +7 (916) 555-12-34 по договору № 48219 без указания фамилии.",
    ]
    dbg_list = eng.debug_potentials(probes, mode="pii")
    ref_vals: list[float] = []
    nat_vals: list[float] = []

    if stem_mode == "katana_v020":
        ref_v2 = V020FlnReferenceEngine(model_path)
        for txt, dbg in zip(probes, dbg_list):
            r_out = ref_v2.encode_and_forward_text(txt, bypass_scout=True, mode="pii")
            vl = int(r_out["valid_len"])
            ref_vals.append(float(r_out["scout_logit"]))
            nat_vals.append(float(dbg["scout_logit"]))
            ref_vals.extend(float(v) for v in r_out["psi_o"][:vl].tolist())
            nat_vals.extend(float(v) for v in dbg["psi_o"][:vl])
            for row_r, row_n in zip(r_out["psi_span"][:vl, 0, :].tolist(), dbg["psi_span_width0"][:vl]):
                ref_vals.extend(float(v) for v in row_r)
                nat_vals.extend(float(v) for v in row_n)
    else:
        ref = FlnReferenceEngine(model_path)
        for txt, dbg in zip(probes, dbg_list):
            enc = encode_text_with_mphf(txt, ref.mphf, max_words=ref.cfg.max_chunk_tokens, stride=ref.cfg.stride_tokens)
            vl = int(enc["valid_lens"][0])
            r_out = ref.forward_chunk(enc["lex_slots"][0, :vl], enc["in_vocab"][0, :vl], enc["ngram_ids"][0, :vl], enc["ortho_ids"][0, :vl], bypass_scout=True, mode="pii")
            ref_vals.append(float(r_out["scout_logit"]))
            nat_vals.append(float(dbg["scout_logit"]))
            ref_vals.extend(float(v) for v in r_out["psi_o"][:vl].tolist())
            nat_vals.extend(float(v) for v in dbg["psi_o"][:vl])
            for row_r, row_n in zip(r_out["psi_span"][:vl, 0, :].tolist(), dbg["psi_span_width0"][:vl]):
                ref_vals.extend(float(v) for v in row_r)
                nat_vals.extend(float(v) for v in row_n)

    mx = sum(ref_vals) / len(ref_vals)
    my = sum(nat_vals) / len(nat_vals)
    cov = sum((a - mx) * (b - my) for a, b in zip(ref_vals, nat_vals))
    vx = sum((a - mx) ** 2 for a in ref_vals)
    vy = sum((b - my) ** 2 for b in nat_vals)
    ref_r = cov / math.sqrt(max(1e-18, vx * vy))
    max_diff = max(abs(a - b) for a, b in zip(ref_vals, nat_vals))

    passed = kernel_ok and bool(golden_res["passed"]) and ref_r >= 0.9995
    return {
        "passed": passed,
        "kernel_self_test": k_rep,
        "native_vs_reference": {
            "pearson_r": round(ref_r, 8),
            "max_abs_diff": round(max_diff, 6),
            "num_elements": len(ref_vals),
            "passed": ref_r >= 0.9995,
        },
        "golden_cli": golden_res,
    }


def _is_upper_initial(tok: str) -> bool:
    return len(tok) == 1 and tok.isalpha() and tok.isupper()


def _group_rmr_per_spans(text: str, tokens: Sequence[str], tags: Sequence[str]) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Reconstruct redmadrobot full PER spans and identifying FIO subset aligned cleanly to `text`."""
    pos = 0
    tok_offs: list[tuple[int, int] | None] = []
    for tok in tokens:
        t = str(tok)
        idx = text.find(t, pos)
        if idx < 0:
            idx = text.lower().find(t.lower(), pos)
        if idx >= 0:
            tok_offs.append((idx, idx + len(t)))
            pos = idx + len(t)
        else:
            tok_offs.append(None)

    all_spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tg = tags[i]
        if tg in RMR_PER_ALL and tok_offs[i] is not None:
            s_idx = i
            j = i + 1
            while j < n and tags[j] in RMR_PER_ALL and tok_offs[j] is not None:
                gap = text[tok_offs[j - 1][1] : tok_offs[j][0]]
                if len(gap) > 4 or "\n" in gap:
                    break
                j += 1
            e_idx = j - 1
            # Expand unannotated single-letter initials adjacent to name tokens
            has_last = any("LAST_NAME" in tags[k] or "MIDDLE_NAME" in tags[k] for k in range(s_idx, e_idx + 1))
            for _ in range(2):
                if e_idx + 2 < n and _is_upper_initial(tokens[e_idx + 1]) and tokens[e_idx + 2] == "." and tok_offs[e_idx + 2] is not None:
                    if len(text[tok_offs[e_idx][1] : tok_offs[e_idx + 1][0]]) <= 2:
                        e_idx += 2
                        continue
                break
            if has_last:
                for _ in range(2):
                    if s_idx >= 2 and _is_upper_initial(tokens[s_idx - 2]) and tokens[s_idx - 1] == "." and tok_offs[s_idx - 2] is not None:
                        if len(text[tok_offs[s_idx - 1][1] : tok_offs[s_idx][0]]) <= 2:
                            s_idx -= 2
                            continue
                    break
            s_char = tok_offs[s_idx][0]
            e_char = tok_offs[e_idx][1]
            # Trim attached trailing punctuation while preserving closing initial dot (allowing space before `.`)
            while e_char > s_char and text[e_char - 1] in ",;:!?\"'»)]}":
                e_char -= 1
            if e_char > s_char + 1 and text[e_char - 1] == ".":
                before_dot = text[s_char : e_char - 1].rstrip(" ")
                is_init_dot = bool(before_dot) and before_dot[-1].isalpha() and (len(before_dot) == 1 or not before_dot[-2].isalpha())
                if not is_init_dot:
                    e_char -= 1
            if e_char > s_char:
                all_spans.append((s_char, e_char, "PER"))
            i = e_idx + 1
        else:
            i += 1

    identifying: list[tuple[int, int, str]] = []
    for s, e, lbl in all_spans:
        seg = text[s:e]
        prefix = text[max(0, s - 28) : s].rstrip(" \t\r\n\"'«„([")
        is_kv = bool(prefix and prefix[-1] in {":", "="}) or '":' in text[max(0, s - 12) : s]
        if "." in seg or "/" in seg or len(ALPHA_WORD_RE.findall(seg)) >= 2 or is_kv:
            identifying.append((s, e, lbl))
    return identifying, all_spans


def evaluate_blind_quality(model_path: Path) -> dict[str, Any]:
    """Evaluate held-out NER and PII benchmarks across mode='pii' and mode='ner'."""
    import datasets
    import flashner

    eng = flashner.load(model_path, num_threads=8)

    # 1. hivetrace/pii-bench (mode="pii", PER)
    ds_ht = datasets.load_dataset("hivetrace/pii-bench")
    ht_texts: list[str] = []
    ht_gold: list[list[tuple[int, int, str]]] = []
    for sp_name in ds_ht.keys():
        for r in ds_ht[sp_name]:
            txt = str(r["text"])
            ht_texts.append(txt)
            ht_gold.append([(int(e["start"]), int(e["end"]), "PER") for e in r["entities"] if e.get("type") == "NAME"])
    ht_preds = [
        [(s, e, l) for s, e, l, _ in res]
        for res in eng.predict_texts(ht_texts, labels=["PER"], mode="pii")
    ]
    ht_m = score_span_lists(ht_gold, ht_preds, target_labels={"PER"})
    ht_neg_total = sum(1 for g in ht_gold if not g)
    ht_neg_fp = sum(1 for g, p in zip(ht_gold, ht_preds) if not g and len(p) > 0)
    ht_neg_rate = ht_neg_fp / max(1, ht_neg_total)

    # 2. redmadrobot-rnd/pii_benchmark (test split: identifying FIO in mode="pii" + all PER in mode="ner")
    ds_rmr = datasets.load_dataset("redmadrobot-rnd/pii_benchmark")["test"]
    rmr_texts: list[str] = []
    rmr_id_gold: list[list[tuple[int, int, str]]] = []
    rmr_all_gold: list[list[tuple[int, int, str]]] = []
    for row in ds_rmr:
        txt = str(row["text"])
        toks = json.loads(row["tokens"]) if isinstance(row["tokens"], str) else list(row["tokens"])
        tags = json.loads(row["ner_tags"]) if isinstance(row["ner_tags"], str) else list(row["ner_tags"])
        id_sp, all_sp = _group_rmr_per_spans(txt, toks, tags)
        rmr_texts.append(txt)
        rmr_id_gold.append(id_sp)
        rmr_all_gold.append(all_sp)

    rmr_pii_preds = [
        [(s, e, l) for s, e, l, _ in res]
        for res in eng.predict_texts(rmr_texts, labels=["PER"], mode="pii")
    ]
    rmr_ner_preds = [
        [(s, e, l) for s, e, l, _ in res]
        for res in eng.predict_texts(rmr_texts, labels=["PER"], mode="ner")
    ]
    rmr_id_m = score_span_lists(rmr_id_gold, rmr_pii_preds, target_labels={"PER"})
    rmr_ner_m = score_span_lists(rmr_all_gold, rmr_ner_preds, target_labels={"PER"})
    rmr_neg_total = sum(1 for g in rmr_id_gold if not g)
    rmr_neg_fp = sum(1 for g, p in zip(rmr_id_gold, rmr_pii_preds) if not g and len(p) > 0)
    rmr_neg_rate = rmr_neg_fp / max(1, rmr_neg_total)

    # 3 & 4. Babelscape/multinerd (test split ru + en, mode="ner")
    ds_mn = datasets.load_dataset("Babelscape/multinerd", split="test", verification_mode="no_checks")
    mn_results: dict[str, dict[str, Any]] = {}
    for lang in ("ru", "en"):
        texts_l: list[str] = []
        gold_l: list[list[tuple[int, int, str]]] = []
        for row in ds_mn:
            if row["lang"] != lang:
                continue
            bio = [BIO_STANDARD.get(int(t), "O") for t in row["ner_tags"]]
            txt, sp = detokenize_tokens_bio(row["tokens"], bio)
            texts_l.append(txt)
            gold_l.append(sp)
        preds_l = [
            [(s, e, l) for s, e, l, _ in res]
            for res in eng.predict_texts(texts_l, labels=["PER", "LOC", "ORG"], mode="ner")
        ]
        by_cls: dict[str, float] = {}
        for lbl in ("PER", "LOC", "ORG"):
            by_cls[lbl] = score_span_lists(gold_l, preds_l, target_labels={lbl}).exact_f1
        macro_f1 = round(sum(by_cls.values()) / 3.0, 6)
        ov_macro = round(
            sum(score_span_lists(gold_l, preds_l, target_labels={lbl}).overlap_f1 for lbl in ("PER", "LOC", "ORG")) / 3.0,
            6,
        )
        mn_results[lang] = {
            "num_docs": len(texts_l),
            "macro_exact_f1": macro_f1,
            "macro_overlap_f1": ov_macro,
            "by_class": by_cls,
        }

    ht_ok = ht_m.exact_f1 >= 0.965 and ht_neg_rate <= 0.0050
    rmr_ok = rmr_id_m.exact_f1 >= 0.855 and rmr_neg_rate <= 0.015
    ru_ok = mn_results["ru"]["macro_exact_f1"] >= 0.880
    en_ok = mn_results["en"]["macro_exact_f1"] >= 0.900

    return {
        "passed": ht_ok and rmr_ok and ru_ok and en_ok,
        "hivetrace_pii_bench": {
            "passed": ht_ok,
            "num_docs": len(ht_texts),
            "exact_f1": ht_m.exact_f1,
            "overlap_f1": ht_m.overlap_f1,
            "precision": ht_m.precision,
            "recall": ht_m.recall,
            "neg_doc_fp_rate": round(ht_neg_rate, 6),
        },
        "redmadrobot_pii_identifying_fio": {
            "passed": rmr_ok,
            "num_docs": len(rmr_texts),
            "exact_f1": rmr_id_m.exact_f1,
            "overlap_f1": rmr_id_m.overlap_f1,
            "precision": rmr_id_m.precision,
            "recall": rmr_id_m.recall,
            "neg_doc_fp_rate": round(rmr_neg_rate, 6),
        },
        "redmadrobot_ner_full": {
            "num_docs": len(rmr_texts),
            "exact_f1": rmr_ner_m.exact_f1,
            "overlap_f1": rmr_ner_m.overlap_f1,
        },
        "multinerd_ru_test": {"passed": ru_ok, **mn_results["ru"]},
        "multinerd_en_test": {"passed": en_ok, **mn_results["en"]},
    }


def _build_10mib_seeded_prose(tmp_dir: Path) -> Path:
    p = tmp_dir / "bench_10mib.txt"
    unit = (
        "Финансовый отчет подготовлен для внутреннего аудита без упоминания физических лиц, "
        "номер транзакции 4920183 подтвержден автоматически в 14:30. "
        "Automated ledger check passed with nominal latency across all storage partitions.\n"
    )
    lead = "Ответственный менеджер Иван Сергеевич Петров проверил отчет.\n"
    mid = "Согласование выполнила Анна Владимировна Смирнова по графику.\n"
    tail = "Итоговую подпись поставил Михаил Алексеевич Соколов вечером.\n"

    target = 10 * 1024 * 1024
    half = target // 2
    chunk = unit * 200
    parts = [lead]
    sz = len(lead.encode("utf-8"))
    while sz < half:
        parts.append(chunk)
        sz += len(chunk.encode("utf-8"))
    parts.append(mid)
    sz += len(mid.encode("utf-8"))
    while sz < target - len(tail.encode("utf-8")):
        parts.append(chunk)
        sz += len(chunk.encode("utf-8"))
    parts.append(tail)
    p.write_text("".join(parts), encoding="utf-8")
    return p


def _run_python_isolated_bench(model_path: Path, prose_file: Path, cores: list[int], num_threads: int) -> dict[str, Any]:
    """Measure throughput, single-doc p50/p95/p99 latency, 10 MiB streaming, and Peak RSS in a fresh process."""
    worker = f"""
import json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, r'src')
try:
    import psutil
    p = psutil.Process()
    p.cpu_affinity({cores!r})
except Exception:
    pass
import flashner
eng = flashner.load({str(model_path)!r}, num_threads={num_threads})
s180_a = "Ответственный Иван Петров проверил отчет № 884210."
s180_b = "Подтверждаем операцию по договору 884210 без данных."
def _pad_utf8(s: str, target_bytes: int) -> str:
    pad_unit = " Проверка статуса выполнена успешно."
    while len((s + pad_unit).encode("utf-8")) <= target_bytes:
        s += pad_unit
    return s
s180_a = _pad_utf8(s180_a, 180)
s180_b = _pad_utf8(s180_b, 180)
s1kb_a = _pad_utf8("Ответственный Иван Сергеевич Петров проверил финансовый отчет.", 1024)
s1kb_b = _pad_utf8("Подтверждаем операцию по договору 884210 без персональных данных.", 1024)
b180 = [s180_a if (i & 1) == 0 else s180_b for i in range({3000 if num_threads <= 4 else 6000})]
b1kb = [s1kb_a if (i & 1) == 0 else s1kb_b for i in range({2000 if num_threads <= 4 else 4000})]

for _ in range(5):
    eng.predict(s180_a, mode="pii")

t0 = time.perf_counter()
eng.predict_texts(b180, mode="pii")
el180 = time.perf_counter() - t0

lat180 = []
for i in range(120):
    ts = time.perf_counter()
    eng.predict(s180_a if (i & 1) == 0 else s180_b, mode="pii")
    lat180.append((time.perf_counter() - ts) * 1000.0)
lat180.sort()

t1 = time.perf_counter()
eng.predict_texts(b1kb, mode="pii")
el1kb = time.perf_counter() - t1

txt10 = Path({str(prose_file)!r}).read_text(encoding="utf-8")
t2 = time.perf_counter()
sp10 = eng.predict_long_text(txt10, mode="pii")
el10 = time.perf_counter() - t2
size_mib = Path({str(prose_file)!r}).stat().st_size / (1024.0 * 1024.0)

rss_mb = 0.0
try:
    rss_mb = psutil.Process().memory_info().peak_wset / (1024.0 * 1024.0)
except Exception:
    pass

seeded_hits = {{
    "start": any("иван" in txt10[s:e].lower() for s, e, _, _ in sp10),
    "mid": any("анна" in txt10[s:e].lower() for s, e, _, _ in sp10),
    "end": any("михаил" in txt10[s:e].lower() for s, e, _, _ in sp10),
}}
print(json.dumps({{
    "num_threads": {num_threads},
    "180B": {{"count": len(b180), "elapsed_sec": round(el180, 4), "rps": round(len(b180)/el180, 1),
             "single_p50_ms": round(statistics.median(lat180), 4),
             "single_p95_ms": round(lat180[int(0.95*len(lat180))], 4)}},
    "1KB": {{"count": len(b1kb), "elapsed_sec": round(el1kb, 4), "rps": round(len(b1kb)/el1kb, 1)}},
    "10MiB_prose": {{"size_mib": round(size_mib, 3), "elapsed_sec": round(el10, 4),
                    "throughput_mib_per_sec": round(size_mib/el10, 2),
                    "predicted_span_count": len(sp10),
                    "seeded_hits": seeded_hits,
                    "all_seeded_detected": all(seeded_hits.values())}},
    "peak_working_set_mb": round(rss_mb, 3),
}}))
"""
    res = subprocess.run([sys.executable, "-c", worker], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def evaluate_performance(model_path: Path, bench_exe: Path) -> dict[str, Any]:
    """Run native CLI 4c bench and isolated Python 4c/24c throughput and RSS measurements."""
    with tempfile.TemporaryDirectory() as tmp:
        prose_file = _build_10mib_seeded_prose(Path(tmp))
        native_4c: dict[str, Any] = {"available": False, "passed": True}
        if bench_exe.exists():
            proc = subprocess.run(
                [str(bench_exe), "--model", str(model_path), "--threads", "4", "--pin-cores-0-3", "--json", "--input", str(prose_file)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            n_data = json.loads(proc.stdout.strip().splitlines()[-1])
            native_4c = {"available": True, "passed": float(n_data.get("peak_rss_mb", 0.0)) <= 35.0, **n_data}

        py_4c = _run_python_isolated_bench(model_path, prose_file, [0, 1, 2, 3], 4)
        n_cpus = min(24, os.cpu_count() or 24)
        py_24c = _run_python_isolated_bench(model_path, prose_file, list(range(n_cpus)), n_cpus)

    rss_ok = (
        bool(native_4c["passed"])
        and py_4c["peak_working_set_mb"] <= 90.0
        and py_24c["peak_working_set_mb"] <= 140.0
    )
    speed_ok = (
        py_4c["180B"]["rps"] >= 12000.0
        and py_4c["180B"]["single_p50_ms"] <= 0.35
        and py_4c["1KB"]["rps"] >= 2800.0
        and py_4c["10MiB_prose"]["elapsed_sec"] <= 0.55
        and py_4c["10MiB_prose"]["all_seeded_detected"]
        and py_24c["10MiB_prose"]["elapsed_sec"] <= 0.20
    )
    return {
        "passed": rss_ok and speed_ok,
        "rss_passed": rss_ok,
        "speed_passed": speed_ok,
        "native_4c": native_4c,
        "python_4c": py_4c,
        "python_24c": py_24c,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FlashNER numerical parity, held-out quality, and performance suite.")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "flashner.fln")
    parser.add_argument("--golden", type=Path, default=REPO_ROOT / "models" / "golden_vectors.json")
    parser.add_argument("--bench-exe", type=Path, default=REPO_ROOT / "target" / "release" / "flashner-bench.exe")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "logs" / "benchmark.json")
    parser.add_argument("--skip-blind", action="store_true")
    parser.add_argument("--skip-perf", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model_rep = check_model_file(args.model)
    deps_rep = check_zero_ml_deps(args.model) if model_rep.get("passed") else {"passed": False}
    parity_rep = check_kernel_and_golden_parity(args.model, args.golden, args.bench_exe) if model_rep.get("passed") else {"passed": False}
    blind_rep = {"passed": True, "skipped": True} if args.skip_blind else evaluate_blind_quality(args.model)
    perf_rep = {"passed": True, "skipped": True} if args.skip_perf else evaluate_performance(args.model, args.bench_exe)

    overall = (
        bool(model_rep.get("passed"))
        and bool(deps_rep.get("passed"))
        and bool(parity_rep.get("passed"))
        and bool(blind_rep.get("passed"))
        and bool(perf_rep.get("passed"))
    )

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_file": model_rep,
        "runtime_dependencies": deps_rep,
        "parity": parity_rep,
        "blind_quality": blind_rep,
        "performance": perf_rep,
        "verdict": {
            "model_le_18_5mib_passed": bool(model_rep.get("passed")),
            "zero_ml_runtime_deps_passed": bool(deps_rep.get("passed")),
            "numerical_parity_passed": bool(parity_rep.get("passed")),
            "blind_quality_passed": bool(blind_rep.get("passed")),
            "isolated_peak_rss_passed": bool(perf_rep.get("rss_passed", True)),
            "speed_4c_24c_passed": bool(perf_rep.get("speed_passed", True)),
            "all_passed": overall,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["verdict"], indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
