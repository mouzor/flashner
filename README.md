# FlashNER

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24652095.svg)](https://doi.org/10.5281/zenodo.24652095)
[![PyPI](https://img.shields.io/pypi/v/flashner.svg)](https://pypi.org/project/flashner/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](./pyproject.toml)
[![Rust + VNNI SIMD](https://img.shields.io/badge/Engine-Rust%20%2B%20x86__64%20VNNI-orange.svg)](./crates/flash_engine)
[![Zero ML Runtime Deps](https://img.shields.io/badge/Runtime%20Deps-0%20(Zero%20NumPy%20%2F%20ORT%20%2F%20OV)-brightgreen.svg)](./pyproject.toml)

**FlashNER** (`FlashDelta-SemiCRF`) is a drop-in bilingual (`RU` + `EN`) Named Entity Recognition (`PER`, `LOC`, `ORG`) and regulatory 152-FZ / GDPR PII redaction engine built for **sub-millisecond CPU inference** with **zero ML runtime dependencies** (no PyTorch, NumPy, Transformers, ONNX Runtime, or OpenVINO).

A single **`11.97 MiB` `.fln`** model (`10.25 MiB` `INT4` variant) runs inside `16.4 MB` native RSS at `0.17 ms` median latency (`19,785` RPS / `123 MiB/s` on 4 CPU cores), preserving `98.6%` of its `590 MB` Transformer teacher's F1 while beating `GLiNER` / `XLM-RoBERTa` by `+12–30` points on Russian out-of-domain benchmarks at `44x–1,460x` faster CPU execution.

---

## 30-Second Quickstart (`pip install flashner`)

Prebuilt wheels bundle `flashner.fln` (`INT8`) directly inside the package — **works 100% offline right after `pip install`** (and source installs auto-download + SHA-256 verify on first `flashner.load()`).

```bash
pip install flashner
```

```python
import flashner

# 1. One-liner extraction, redaction, and reversible LLM anonymization
print(flashner.redact("Клиент Иван Сергеевич Петров (ООО «Вектор», г. Казань). Привет, Алексей!"))
# -> "Клиент [PER] ([ORG], г. [LOC]). Привет, Алексей!"

# 2. Reversible anonymization for Cloud LLM gateways ("tag" placeholders + recursive dict/list restoration)
safe_prompt, mapping = flashner.anonymize(
    "Спроси у Елены Петровой статус по Сбербанку в Москве. Елена Петрова ждёт ответ.",
    mode="ner",
)
# safe_prompt -> "Спроси у [PER_1] статус по [ORG_1] в [LOC_1]. [PER_1] ждёт ответ."
# mapping     -> {"[PER_1]": "Елены Петровой", "[ORG_1]": "Сбербанку", "[LOC_1]": "Москве"}

llm_reply = "Передали запрос [PER_1] в [ORG_1]."
restored = flashner.deanonymize(llm_reply, mapping)

# Works recursively on nested dict/list LLM tool-call payloads before DB/table writes:
real_args = flashner.deanonymize({"client": "[PER_1]", "city": "[LOC_1]", "amount": 50000}, mapping)

# 3. Dedicated thread-safe engine instance (explicit "int8", "int4", or path/to/model.fln)
with flashner.load("int8", num_threads=4) as ner:
    entities = ner.extract(
        "Договор подписал Кузнецов А. В. от имени ООО «Вектор» в Казани.",
        labels=("PER", "LOC", "ORG"),
        mode="pii",   # "pii" (default): strict FIO/PII; "ner": all general NER mentions
    )
    for ent in entities:
        print(ent.label, repr(ent.text), (ent.start, ent.end), round(ent.score, 3))

    # Batch and streaming long documents (>10 MiB prose)
    batch_results = ner.extract_texts(["Alice works at Acme in Berlin.", "Иван Петров, Москва"], mode="ner")
    long_entities = ner.extract(open("contract.txt", encoding="utf-8").read(), mode="pii", long_text=True)
```

---

## CLI, Streaming Logs (`JSONL`), and HTTP Microservice

Installing the package exposes the zero-dependency `flashner` CLI:

```bash
# Check active SIMD kernel (avx512vnni / avx2vnni / avx2 / scalar_ref) and run self-tests
flashner info --json
flashner --verify-kernels

# Extract entities from text, file, or stdin
flashner predict "Договор подписал Кузнецов А. В. от имени ООО «Вектор» в г. Казань." --json
flashner predict --input contract.txt --long --mode pii --json

# Scrub PII from text files or stdin streams
cat access.log | flashner redact --mode pii --mask "[REDACTED_{label}]" > clean.log

# Stream-process JSONL telemetry / LLM prompt logs in 256-row SIMD batches
cat prompts.jsonl | flashner jsonl --field prompt --redact --mode pii > safe_prompts.jsonl

# Start a multi-threaded HTTP microservice (zero FastAPI/uvicorn dependencies)
flashner serve --host 0.0.0.0 --port 8000
```

HTTP endpoints exposed by `flashner serve`:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "Elena Petrova signed in Berlin.", "mode": "ner"}'
curl -s http://127.0.0.1:8000/anonymize -H "Content-Type: application/json" \
  -d '{"text": "Иван Петров переехал в Казань.", "mode": "pii"}'
curl -s http://127.0.0.1:8000/deanonymize -H "Content-Type: application/json" \
  -d '{"text": "Привет, [PER_1] из [LOC_1]!", "mapping": {"[PER_1]": "Иван Петров", "[LOC_1]": "Казань"}}'
```

### Docker Microservice

```bash
docker build -t flashner:latest .
docker run -d --name flashner -p 8000:8000 flashner:latest
```

---

## Building from Source (Wheels, Native CLI, and C ABI)

Requires Rust (`cargo >= 1.80`) and Python `>= 3.10` (`maturin`).

```bash
# Build a self-contained abi3 wheel with bundled flashner.fln inside dist/
pip install maturin
python scripts/build_wheel.py --variant int8

# Or install editable for local development
maturin develop --manifest-path crates/flash_engine/Cargo.toml --features python --release

# Build the native CLI (target/release/flashner-bench) and C shared library
cargo build --release -p flash_cli -p flash_engine
```

### C / C++ / Go / FFI ABI ([`include/flash_engine.h`](./include/flash_engine.h))

```c
#include "flash_engine.h"

FlashEngineHandle* engine = flash_engine_open("models/flashner.fln", 4);
FlashSpanC spans[256];
const char* text = "Elena Petrova signed the contract in Berlin.";
int64_t n = flash_engine_predict(
    engine,
    (const uint8_t*)text,
    strlen(text),
    0x7,              /* bitmask: bit 0=PER, bit 1=LOC, bit 2=ORG */
    FLASH_MODE_NER,   /* FLASH_MODE_PII (0) or FLASH_MODE_NER (1) */
    spans,
    256
);
flash_engine_free(engine);
```

---

## Architecture Highlights

- **Outlier-Free `BlockCayley + Signed-FWHT` Quantization**: Orthogonal residual folding combined with a Rademacher-signed 256-point Fast Walsh–Hadamard butterfly suppresses activation kurtosis (`26.38 -> 2.90`) for exact `u8 * i8 -> i32` VNNI and `INT4 T-MAC LUT4` inference (`Pearson r = 0.999998` vs. PyTorch QAT).
- **`Bi-Gated-DeltaNet` + `Windowed-RoPE` Hybrid Backbone**: Combines local `±12`-token Rotary Position Attention with a spectral-contractive bidirectional Householder-Delta associative memory (`32 x 32` per-head state fitting in 16 YMM registers).
- **Zero-Collision `PtrHash` + `H-Net` Morphological Stem**: `81,920`-word minimal perfect hash (`0.00%` intra-vocabulary collisions + 32-bit verification fingerprint) blended dynamically with character n-grams and 12-bit orthography.
- **Dual-Mode Exact Semi-Markov CRF (`mode="pii"` vs. `mode="ner"`)**: Shares one 6-layer backbone pass across two decoupled CRF heads—regulatory PII redaction (`mode="pii"`, default) and full academic NER (`mode="ner"`).

---

## Benchmark Summary (`Intel Core Ultra 9 285K`, `models/flashner.fln`)

Measured in isolated processes with zero external ML/NumPy runtime imports.

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Model Footprint (`.fln`)** | **`11.97 MiB`** (`10.25 MiB` `INT4`) | Single 64B-aligned `mmap` file (`193` tensors, `int8_vnni`) |
| **Peak RSS (Native CLI 4c / Python 4c / Python 24c)** | **`16.36 MB`** / `66.26 MB` / `79.78 MB` | `0` external ML/NumPy modules loaded |
| **Kernel & QAT Parity** | `0` `i32` errors / `r = 0.999998` | Across `scalar_ref`, `avx2`, `avx2vnni`, `tmac_lut4` |
| **`hivetrace/pii-bench` (`1,810` docs, `mode="pii"`)** | **`0.9688` Exact / `0.9777` Overlap** | `P = 0.9864`, `R = 0.9518`, `0.06%` neg-doc FP |
| **`redmadrobot-rnd/pii_benchmark` (`2,841` docs, `mode="pii"`)** | **`0.8870` Exact / `0.9212` Overlap** | `P = 0.8946`, `R = 0.8795`, `0.95%` neg-doc FP |
| **`redmadrobot-rnd/pii_benchmark` (`2,841` docs, `mode="ner"`)** | **`0.8139` Exact / `0.8485` Overlap** | Full merged FIO evaluation |
| **`Babelscape/multinerd-ru` (`8,338` docs, `mode="ner"`)** | **`0.9506` Macro Exact** (`0.9623` Ov) | `PER = 0.9759`, `LOC = 0.9693`, `ORG = 0.9065` |
| **`Babelscape/multinerd-en` (`16,454` docs, `mode="ner"`)** | **`0.9557` Macro Exact** (`0.9637` Ov) | `PER = 0.9734`, `LOC = 0.9744`, `ORG = 0.9193` |
| **`RCC-MSU/collection3` *(unseen RU news, `1,922` docs)*** | **`0.8333` (`INT4`) / `0.8295` (`INT8`)** | `0.9002` Ov; `PER = 0.9285`, `LOC = 0.8865` vs `GLiNER v2.1` `0.6903` |
| **`FactRuEval-2016` *(unseen RU media, `2,582` docs)*** | **`0.8513` (`INT8`) / `0.8492` (`INT4`)** | `0.8968` Ov; `PER = 0.9171`, `LOC = 0.9117` vs `GLiNER v2.1` `0.6886` |
| **4-Core Throughput (`~180 B` / `~1 KB` / `10.06 MiB`)** | **`19,785` / `3,627` RPS / `0.0816 s`** | `123.18 MiB/s` Python (`121.38 MiB/s` native CLI), `p50 = 0.170 ms` |
| **24-Core Throughput (`~180 B` / `~1 KB` / `10.06 MiB`)** | **`82,508` / `16,659` RPS / `0.0315 s`** | `319.31 MiB/s` per `10.06 MiB` prose stream |

---

## Verification & Training Reproduction

```bash
# Rust tests, clippy, and formatting
cargo test --release
cargo clippy --workspace --all-targets -- -D warnings

# Python unit, engine parity, and distribution tests
pytest -v

# Full blind quality, kernel parity, memory, and throughput benchmark
python eval/benchmark.py --model models/flashner.fln --output logs/benchmark.json
```

---

## Repository Structure

```text
flashner/
├── Cargo.toml                  # Rust workspace manifest
├── pyproject.toml              # Python packaging (maturin abi3-py310, CLI script, zero deps)
├── Dockerfile                  # Multi-stage standalone HTTP microservice image
├── LICENSE                     # Apache License 2.0
├── README.md
├── .github/workflows/          # CI tests + multi-OS abi3 wheel / Native SDK / PyPI release
├── crates/
│   ├── flash_engine/           # Rust + x86_64 VNNI / T-MAC LUT4 engine & PyO3 abi3 bindings
│   └── flash_cli/              # Native `flashner-bench` runner & microbenchmark CLI
├── include/
│   └── flash_engine.h          # C ABI header
├── src/flashner/
│   ├── __init__.py             # High-level Python SDK (`load`, `extract`, `redact`, `anonymize`)
│   ├── _hub.py                 # Offline-first model resolver & SHA-256 verified downloader
│   ├── cli.py                  # `flashner` CLI & zero-dependency HTTP server (`flashner serve`)
│   ├── _flash_engine.pyi       # PEP 561 type stubs
│   └── training/               # PyTorch training, Cayley+FWHT algebra, Semi-CRF, .fln exporter
├── models/
│   ├── flashner.fln            # INT8 VNNI model (11.97 MiB)
│   ├── flashner_int4.fln       # INT4 T-MAC LUT4 model (10.25 MiB)
│   └── golden_vectors.json     # Cross-runtime numerical parity vectors
├── scripts/                    # Wheel builder (`build_wheel.py`), data prep, training & export (`prepare_data`, `train_teacher`, `train`, `export`)
├── eval/                       # Blind evaluation & isolated throughput harness (`benchmark.py`)
├── examples/                   # Quickstart inference CLI (`quickstart.py`)
└── tests/                      # Engine, distribution, and training test suites
```

---

## License & Citation

FlashNER is released under the [Apache License 2.0](./LICENSE).

```bibtex
@misc{magerramov2026flashner,
  title     = {FlashNER: Outlier-Free Bidirectional Delta Memory for Structured Named Entity Recognition},
  author    = {Magerramov, Amin},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24652095},
  url       = {https://doi.org/10.5281/zenodo.24652095}
}
```
