<div align="center">

# FlashNER

**Fast 24-language NER and PII redaction for CPU, written in Rust.**

[![Version](https://img.shields.io/badge/release-v0.2.0-0969da.svg)](https://github.com/mouzor/flashner/releases)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776ab.svg)](https://pypi.org/project/flashner/)
[![Runtime Deps](https://img.shields.io/badge/runtime%20deps-0-2da44e.svg)](pyproject.toml)
[![Languages](https://img.shields.io/badge/languages-24-8250df.svg)](#models--supported-languages)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)<br/>
[![Katana Paper](https://img.shields.io/badge/paper%20(Katana)-10.5281%2Fzenodo.25108846-1682D4.svg)](https://doi.org/10.5281/zenodo.25108846)
[![FlashNER Paper](https://img.shields.io/badge/paper%20(FlashNER)-10.5281%2Fzenodo.24652095-1682D4.svg)](https://doi.org/10.5281/zenodo.24652095)

[**Quickstart**](#quickstart) · [**Performance**](#performance) · [**Accuracy**](#accuracy) · [**Usage**](#usage) · [**Models & Languages**](#models--supported-languages) · [**C / Rust API**](#c--c--go--rust-embedding-c99-abi) · [**How it works**](#how-it-works)

</div>

FlashNER finds people, places, and organizations (`PER`, `LOC`, `ORG`) in text in 24 languages and redacts personal names, directly on ordinary server CPUs. The whole model is one `18 MB` file that is memory-mapped by a Rust extension with zero runtime dependencies: no PyTorch, ONNX Runtime, NumPy, or GPU.

- **Fast:** `0.25 ms` per request on one core and `30,000+ req/s` on eight in PII mode (`0.50 ms` / `15,500 req/s` for full NER).
- **Small:** `~20 MB` of RAM under load, versus 2–4 GB for transformer taggers.
- **Accurate:** best 24-language macro F1 among the models we tested, including mBERT and XLM-R taggers 40–60× larger.

## Quickstart

```bash
pip install flashner
```

Pre-built wheels bundle the default `INT8` weights, so it works offline.

```python
import flashner

nlp = flashner.load(num_threads=4)

# Extract typed entities (PER, LOC, ORG)
text = "Sarah Jenkins signed the contract for Acme Systems in London."
for ent in nlp.extract(text, mode="ner"):
    print(ent.text, ent.label, round(ent.score, 2))
# Sarah Jenkins PER 1.0 | Acme Systems ORG 0.99 | London LOC 0.9

# Redact personal names in logs or user messages (default mode="pii")
clean = nlp.redact("Contact Sarah Jenkins at Acme Systems in London.", mode="pii")
# "Contact [PER] at Acme Systems in London."

# Reversible prompt anonymization for LLM gateways
masked, mapping = flashner.anonymize("Contract for Sarah Jenkins at Acme Systems in London.", mode="ner")
# masked -> "Contract for [PER_1] at [ORG_1] in [LOC_1]."
restored = flashner.deanonymize({"signatory": "[PER_1]", "company": "[ORG_1]", "city": "[LOC_1]"}, mapping)
# {'signatory': 'Sarah Jenkins', 'company': 'Acme Systems', 'city': 'London'}
```

## Performance

8 P-cores of an `Intel Core Ultra 9 285K` (AVX-VNNI), ~180-byte requests and a 10 MiB multilingual prose stream. Reproduce with `python eval/benchmark.py`.

| System | Model size | Peak RAM (8t) | Latency (1t p50) | Throughput (8t) | 10 MiB stream (8t) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FlashNER `INT8` (`mode="pii"`)** | `17.9 MiB` | `20.7 MB` | **`0.25 ms`** | **`30,500 req/s`** | **`205.6 MiB/s`** |
| **FlashNER `INT8` (`mode="ner"`)** | `17.9 MiB` | `20.7 MB` | `0.50 ms` | `15,580 req/s` | `2.3 MiB/s` |
| **FlashNER `INT4` (`mode="pii"`)** | `15.7 MiB` | **`18.4 MB`** | `0.89 ms` | `7,510 req/s` | `146.3 MiB/s` |
| `spaCy xx_ent_wiki_sm` | `38.6 MiB` | `9,229 MB` | `1.18 ms` | `9,620 req/s` | `1.7 MiB/s` |
| `WikiNEuRal mBERT` (`ORT INT8`) | `169.8 MiB` | `1,970 MB` | `17.30 ms` | `382 req/s` | `0.04 MiB/s` |
| `GLiNER-multi-v2.1` (`ORT INT8`) | `414.3 MiB` | `3,969 MB` | `52.95 ms` | `103 req/s` | `0.02 MiB/s` |

Run through the same ONNX Runtime `INT8` session as the baselines, the FlashNER model is still 8.4× faster than GLiNER-multi-v2.1, so the speedup is not only the Rust engine.

## Accuracy

Exact span F1 on held-out test sets. OntoNotes is English; FactRuEval, Collection3, Hivetrace, and RedMadRobot are Russian.

| Model | 24-lang macro | MultiNERD-10 | UNER-11 | OntoNotes 5.0 | FactRuEval / Collection3 | Hivetrace PII | RedMadRobot PII |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlashNER `v0.2.0` (`INT8`)** | **`0.652`** | `0.840` | `0.581` | `0.713` | `0.877` / `0.869` | **`0.971`** | **`0.879`** |
| **FlashNER `v0.2.0` (`INT4`)** | `0.650` | `0.840` | `0.579` | `0.716` | **`0.880`** / **`0.873`** | `0.967` | **`0.879`** |
| `WikiNEuRal` (`mBERT`, `679 MB`) | `0.632` | **`0.877`** | **`0.669`** | **`0.757`** | `0.720` / `0.747` | `0.878` | `0.527` |
| `XLM-R-HRL` (`1.1 GB`) | `0.564` | `0.739` | `0.633` | `0.719` | `0.730` / `0.689` | `0.833` | `0.569` |
| `GLiNER-multi-v2.1` (`1.1 GB`) | `0.490` | `0.662` | `0.393` | `0.471` | `0.685` / `0.689` | `0.432` | `0.396` |
| `GLiNER2-PII` (`1.2 GB`) | - | - | - | - | - | `0.959` | `0.756` |

*FlashNER `v0.2.0` also reaches `0.926` (`INT8`) / `0.928` (`INT4`) on MultiNERD EN, `0.919` on MultiNERD RU, and `0.698` on UNER `en_ewt`. On Hivetrace it flags 1 of 1,582 clean prompts (`0.06%`), against `0.76%` for GLiNER2-PII.*

## Usage

### Modes: `pii` vs. `ner`

Both modes share the same memory-mapped model, so switching costs nothing:

- **`mode="pii"`** *(default)*: for log scrubbing, request gateways, and redacting personal names. An early-exit filter skips entity-free windows in `~9 µs`, so clean traffic is almost free.
- **`mode="ner"`**: runs every layer on every window for full `PER`, `LOC`, and `ORG` extraction on arbitrary prose.

Filter entity types or customize the replacement with a string, a format template, or a callable:

```python
nlp.redact("Meet Marcus Vance in Zurich.", labels=("PER",), mask="***")
# "Meet *** in Zurich."
nlp.redact("Meet Marcus Vance in Zurich.", mask=lambda e: f"<{e.label}:{len(e.text)}>")
# "Meet <PER:12> in Zurich."
```

### Multi-script batches and large files

`extract_texts()` and `redact_texts()` process multilingual batches in parallel across a dedicated Rust worker pool. For multi-megabyte files or byte streams, `predict_stream()` yields deduplicated `Entity` spans with exact global character offsets in constant memory:

```python
from pathlib import Path
import flashner

nlp = flashner.load("int8", num_threads=8)

samples = [
    "Marcus Vance joined Meridian Robotics in San Francisco.",
    "Lettre remise à Charles d'Artagnan près de l'Opéra à Paris.",
    "张伟在北京的清华大学工作。",
    "التقى محمد بن سلمان في الرياض.",
    "Договор подписан с Коваленко Натальей Петровной в Москве.",
]
for entities in nlp.extract_texts(samples, mode="ner"):
    print([(e.text, e.label) for e in entities])
# [('Marcus Vance', 'PER'), ('Meridian Robotics', 'ORG'), ('San Francisco', 'LOC')]
# [("Charles d'Artagnan", 'PER'), ('Opéra', 'LOC'), ('Paris', 'LOC')]
# [('张伟', 'PER'), ('北京', 'LOC'), ('清华大学', 'ORG')]
# [('محمد بن سلمان', 'PER'), ('الرياض', 'LOC')]
# [('Коваленко Натальей Петровной', 'PER'), ('Москве', 'LOC')]

for ent in nlp.predict_stream(Path("events.log"), mode="pii"):
    print(ent.start, ent.end, ent.label, ent.text)
```

### Reversible LLM prompt anonymization

`anonymize()` assigns co-indexed placeholders (`[PER_1]`, `[ORG_1]`, `[LOC_1]`), so repeated mentions of the same entity get the same placeholder. `deanonymize()` restores strings, lists, and nested JSON tool-call arguments:

```python
prompt = "Compare Alice Chen (Acme Corp) and Alice Chen's team in Zurich."
safe_prompt, mapping = flashner.anonymize(prompt, mode="ner")
# safe_prompt -> "Compare [PER_1] ([ORG_1]) and [PER_1]'s team in [LOC_1]."

llm_tool_args = {"candidate": "[PER_1]", "city": "[LOC_1]", "notes": ["Approved for [ORG_1]"]}
restored = flashner.deanonymize(llm_tool_args, mapping)
```

### CLI, HTTP server, and Docker

```bash
flashner info
flashner predict --mode ner "Contract signed by Sarah Jenkins at Acme Systems in London."
cat access.log | flashner redact --mode pii --mask "[REDACTED_{label}]" > access.clean.log
cat events.jsonl | flashner jsonl --field message --redact --mode pii > events.redacted.jsonl
```

Built-in multi-threaded HTTP server (`GET /health`, `POST /predict`, `/redact`, `/anonymize`, `/deanonymize`):

```bash
flashner serve --model int8 --threads 8 --host 127.0.0.1 --port 8000
```

Or as a container:

```bash
docker build -t flashner:0.2.0 .
docker run --rm -p 8000:8000 flashner:0.2.0
```

### C / C++ / Go / Rust embedding (C99 ABI)

Build `flash_engine.dll` / `libflash_engine.so` / `libflash_engine.dylib` and the `flashner-bench` CLI from source. There are no third-party Cargo dependencies (`cargo tree -p flash_engine -p flash_cli` lists none):

```bash
cargo build --release -p flash_cli -p flash_engine
./target/release/flashner-bench --model models/flashner.fln --mode pii --text "Alice met Bob in Paris."
```

Embed into C, C++, Go (`cgo`), or Zig via [`include/flash_engine.h`](include/flash_engine.h):

```c
#include "flash_engine.h"

FlashEngineHandle* eng = flash_engine_open("models/flashner.fln", 4);
FlashSpanC spans[64];
int64_t n = flash_engine_predict(
    eng, (const uint8_t*)utf8_buf, utf8_len,
    0x7u,            /* label mask: PER | LOC | ORG */
    FLASH_MODE_PII, spans, 64
);
flash_engine_free(eng);
```

## Models & Supported Languages

Both variants load through `flashner.load()`. `pip install flashner` includes `int8`; `int4` is downloaded and SHA-256-verified on first use, or can be bundled into a custom wheel with `python scripts/build_wheel.py --variant int4`.

| Alias | Disk size | Peak RAM (8t) | When to use | SHA-256 |
| :--- | ---: | ---: | :--- | :--- |
| `flashner.load("int8")` / `"multi"` *(default)* | `17.9 MiB` | `20.7 MB` | Standard server CPUs. 4.1–4.7× faster than `INT4` on AVX-VNNI. | `31976a7d7180a301320deeb700d6c731501206548befc647f903cc555125dae7` |
| `flashner.load("int4")` / `"multi-int4"` | `15.7 MiB` | `18.4 MB` | Tight container images, or cache-starved vCPUs where the `2.6 MiB` dense set fits in L2. | `763980698c0e1146b1e3a7568e1b6b59bad9bf49ed5d462976c4cd610afab92a` |

**24 languages, 9 script families:**
- **Latin:** English (`en`), German (`de`), French (`fr`), Spanish (`es`), Italian (`it`), Dutch (`nl`), Polish (`pl`), Portuguese (`pt`), Czech (`cs`), Indonesian (`id`), Turkish (`tr`), Uzbek (`uz`), Vietnamese (`vi`)
- **Cyrillic:** Russian (`ru`), Ukrainian (`uk`), Kazakh (`kk`)
- **CJK & Korean:** Chinese Simplified & Traditional (`zh`), Japanese (`ja`), Korean (`ko`)
- **RTL:** Arabic (`ar`), Persian (`fa`), Hebrew (`he`)
- **Indic & Tai:** Hindi (`hi`), Thai (`th`)

## How it works

FlashNER `v0.2.0` runs on the **Katana** architecture:

- **No tokenizer.** A single-pass segmenter splits raw UTF-8 text, and fixed Unicode mappings share character features across related scripts (features learned on Hindi carry over to Bengali, which was never seen in training).
- **Hot/cold split.** Large lookup tables (stems, character n-grams) are memory-mapped and read a few rows per token. Only `4.90 MiB` of dense weights (`2.62 MiB` in `INT4`) run on every window, so they stay in the L3 cache and the CPU never waits on RAM.
- **Morphology-aware lexicon.** Words are split into a stem and an affix, so different case forms of the same name share one stem instead of taking separate slots.
- **Outlier-free quantization.** A fixed sign pattern applied before Hadamard rotations keeps ReLU activations free of outliers, so `INT4` weights work without retraining and stay within about half an F1 point of `INT8`.
- **Span decoder.** Eight layers of local attention and bidirectional gated delta memory, decoded by a semi-Markov CRF that also scores agreement between neighboring words.

Details and ablations are in the [technical report](https://doi.org/10.5281/zenodo.25108846).

## Development & Testing

```bash
cargo test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings
python -m pytest -v
python eval/benchmark.py --model models/flashner.fln --golden models/golden_vectors.json
```

PyTorch training, MDL lexicon construction, and `.fln` quantization/export live in `src/flashner/training/` (`pip install "flashner[train,dev]"`).

## Citation

If you use FlashNER `v0.2.0`, please cite the Katana report. The original bilingual `v0.1.0` model is described in the FlashNER paper.

```bibtex
@techreport{magerramov2026katana,
  title   = {Katana: {Bent--Hadamard} Quantization and Algebraic Morphology
             for Cache-Resident Multilingual {NER}},
  author  = {Magerramov, Amin},
  year    = {2026},
  note    = {FlashNER v0.2.0 Technical Report},
  doi     = {10.5281/zenodo.25108846},
  url     = {https://doi.org/10.5281/zenodo.25108846}
}

@article{magerramov2026flashner,
  title   = {FlashNER: Sub-Millisecond Bilingual Named Entity Recognition on {CPU}
             via Hardware-Co-Designed Gated Delta Networks},
  author  = {Magerramov, Amin},
  year    = {2026},
  doi     = {10.5281/zenodo.24652095},
  url     = {https://doi.org/10.5281/zenodo.24652095}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
