# pdftrans

`pdftrans` is a layout-preserving PDF translator written in Rust for Linux (`x86_64`, glibc). It translates English PDFs to Indonesian while keeping the original document structure intact: images, tables, vector diagrams, code blocks, inline monospace tokens, URLs, and formulas stay in place.

It supports three translation modes in a single ~12 MB binary:

- **Offline local ONNX NMT**: `Helsinki-NLP/opus-mt-en-id` (default) and `Ik45/nllb-en-id-finetuned` (or custom seq2seq ONNX models) via embedded ONNX Runtime.
- **Free cloud NMT (zero API key, zero local NMT RAM)**: `google`, `bing` (Edge Translate), `mymemory`, and `lingva`.
- **LLM engines (cloud free tiers or local Ollama)**: `gemini` (Google AI Studio), `groq`, `openrouter`, `openai` (any OpenAI-compatible API), and `ollama`.

## How It Works

`pdftrans` processes a PDF in four stages instead of converting to Markdown or rasterizing pages:

1. **Hybrid layout extraction (`pdfium-render` + `DocLayout-YOLO`)**: Pdfium extracts character bounding boxes, font styles, colors, images, and vector rules (table borders and shaded row backgrounds). When enabled, DocLayout-YOLO (1024px ONNX) tags semantic regions (titles, tables, figures, captions, headers/footers, isolated formulas) and is dropped from memory before translation starts.
2. **Classification and masking**: Code blocks, running headers/footers, TOC dot-leaders, isolated formulas, and short figure labels are marked protected. Inside translatable blocks, inline monospace spans, URLs, IPs, and file paths are masked as `ZXC{n}` tokens, and technical terms are masked in a single pass with an Aho-Corasick automaton (`GLS{n}Q`).
3. **Translation with SQLite cache**: Offline ONNX engines run sentence-level decoding with zero-copy KV-cache and n-gram repetition suppression. Free cloud (`google`, `bing`, `lingva`) and LLM engines run in paragraph mode (up to 2,400 chars per call) with concurrency gating and interruptible backoff on HTTP 429/5xx. Results are cached in `~/.pdftrans/cache.db` keyed by BLAKE3 hash of engine/model ID, language pair, glossary signature, and normalized text.
4. **In-place PDF rewriting (`lopdf` + `subsetter`)**: Original text operators overlapping translated blocks are stripped (including recursive cycle-safe stripping inside `/Subtype /Form` XObjects), translated lines are reflowed into the original bounding boxes with adaptive font scaling, and used Unicode glyphs are embedded as subsetted Type0/Identity-H TrueType fonts. Output is written to a sibling `.tmp` file and atomically renamed.

## Requirements

- **OS / Arch**: Linux `x86_64` (`glibc`).
- **Build toolchain**: Rust (`cargo`, `rustc`). Optional: `mold` linker (`.cargo/config.toml` is preconfigured for `mold` and ThinLTO; remove or edit `.cargo/config.toml` if `mold` is not installed).
- **System fonts**: Latin TrueType fonts such as `fonts-noto` or `fonts-liberation` (auto-detected from `/usr/share/fonts/`, or configurable in `~/.pdftrans/config.toml`).
- **Optional (only for converting custom NLLB/M2M100 models)**: Python 3 with `torch`, `transformers`, `onnx`, and `onnxruntime`.

## Build and Setup

```bash
cargo build --release
```

The release binary compiles to roughly 12 MB at `target/release/pdftrans`.

Download the runtime shared libraries (`libpdfium.so`, `libonnxruntime.so`), the default INT8 translation model (`Xenova/opus-mt-en-id`), and `DocLayout-YOLO` into `~/.pdftrans/`:

```bash
./target/release/pdftrans setup
```

Use `--force` to re-download assets. All downloads stream to temporary files and rename atomically on completion.

## Usage

### Basic Translation

```bash
# Default offline engine (opus-mt-en-id)
pdftrans translate book.pdf

# Specific 1-based page ranges into a standalone subset PDF
pdftrans translate book.pdf -p 59-68 --subset-output -o chapter3.id.pdf

# Bilingual output: interleaved [Original, Translated] pages for layout review
pdftrans translate book.pdf -p 59-68 --bilingual --subset-output -o chapter3.bilingual.pdf

# Merge an external technical wordlist (.tsv, .txt, or .toml, up to 16 MB)
pdftrans translate book.pdf -g extra_terms.tsv

# Skip DocLayout-YOLO and rely on vector/geometric heuristics only
pdftrans translate book.pdf --no-yolo
```

### Free Cloud Engines (No API Key Required)

Cloud engines skip loading any local NMT weights into RAM and send full paragraphs for higher coherence:

```bash
# Google Translate (free public endpoint)
pdftrans translate book.pdf -e google

# Microsoft Edge / Bing Translate (free short-lived JWT)
pdftrans translate book.pdf -e bing

# MyMemory free API (optional MYMEMORY_EMAIL env var raises daily quota)
pdftrans translate book.pdf -e mymemory

# Lingva open-source proxy (default https://lingva.ml, override with --api-base)
pdftrans translate book.pdf -e lingva --api-base https://lingva.ml
```

### LLM Engines (Cloud Free Tiers and Local Ollama)

LLM engines use a strict placeholder-preserving system prompt (`ZXC{n}` and `GLS{n}Q` kept verbatim) at `temperature = 0.1` in paragraph mode. Prefer environment variables or `~/.pdftrans/config.toml` over `--api-key` so keys do not appear in shell history.

```bash
# Google Gemini API (free tier via Google AI Studio, default: gemini-2.5-flash)
export GEMINI_API_KEY="your-key"
pdftrans translate book.pdf -e gemini

# Groq Cloud (fast free tier, default: llama-3.3-70b-versatile)
export GROQ_API_KEY="your-key"
pdftrans translate book.pdf -e groq

# OpenRouter (free tier models, default: meta-llama/llama-3.3-70b-instruct:free)
export OPENROUTER_API_KEY="your-key"
pdftrans translate book.pdf -e openrouter -m google/gemma-3-27b-it:free

# Any OpenAI-compatible API (OpenAI, DeepSeek, Cerebras, Together, vLLM)
export OPENAI_API_KEY="your-key"
pdftrans translate book.pdf -e openai --api-base https://api.openai.com/v1 -m gpt-4o-mini

# Local Ollama (no API key needed, default: qwen2.5:7b)
pdftrans translate book.pdf -e ollama -m qwen2.5:7b
```

Use `--concurrency <N>` to tune parallel HTTP requests (defaults: `3` for `google`/`bing`/`lingva`/`openai`, `2` for `mymemory`/`gemini`/`groq`/`openrouter`, `1` for `ollama`).

### Offline Local ONNX Engines

```bash
# Default offline model: Helsinki-NLP/opus-mt-en-id (~77M params)
pdftrans translate book.pdf -e opus-mt -j 8

# Higher-accuracy offline model: Ik45/nllb-en-id-finetuned (~442M params, INT8 ONNX)
pdftrans translate book.pdf -e nllb-en-id -p 62 --subset-output -o p62.nllb.pdf

# Custom local ONNX model directory (overrides --engine)
pdftrans translate book.pdf --model-dir /path/to/my-onnx-model
```

### Inspect Layout and Manage Cache

```bash
# Print extracted blocks, YOLO classes, bounding boxes, and masked text
pdftrans inspect book.pdf -p 59-62

# Show SQLite cache entry count and size
pdftrans cache

# Clear cached translations and VACUUM cache.db
pdftrans cache --clear
```

## Engine Summary

| Engine (`-e`) | Type | API Key / Env Var | Default Model / Endpoint | Mode |
| --- | --- | --- | --- | --- |
| `opus-mt` | Offline ONNX | None | `~/.pdftrans/models/opus-mt-en-id` | Sentence |
| `nllb-en-id` | Offline ONNX | None | `~/.pdftrans/models/nllb-en-id-finetuned` | Sentence |
| `google` | Free Cloud | None | `translate.googleapis.com` | Paragraph |
| `bing` | Free Cloud | None | Edge Translator (`api-edge.cognitive.microsofttranslator.com`) | Paragraph |
| `mymemory` | Free Cloud | None (`MYMEMORY_EMAIL` optional) | `api.mymemory.translated.net` | Sentence |
| `lingva` | Free Cloud | None | `https://lingva.ml` (`--api-base`) | Paragraph |
| `gemini` | Cloud LLM | `GEMINI_API_KEY` | `gemini-2.5-flash` | Paragraph |
| `groq` | Cloud LLM | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | Paragraph |
| `openrouter` | Cloud LLM | `OPENROUTER_API_KEY` | `meta-llama/llama-3.3-70b-instruct:free` | Paragraph |
| `openai` | Cloud / Custom LLM | `OPENAI_API_KEY` | `gpt-4o-mini` (`--api-base`) | Paragraph |
| `ollama` | Local LLM | None | `qwen2.5:7b` (`http://localhost:11434/v1`) | Paragraph |

## Converting `Ik45/nllb-en-id-finetuned` (or Custom NLLB/M2M100 Models)

`pdftrans setup` installs `opus-mt-en-id` by default. To add `Ik45/nllb-en-id-finetuned` (or another Hugging Face M2M100/NLLB seq2seq model), run the bundled conversion script:

```bash
python3 scripts/convert_nllb_en_id.py \
  --src Ik45/nllb-en-id-finetuned \
  --out ~/.pdftrans/models/nllb-en-id-finetuned \
  --src-lang eng_Latn \
  --tgt-lang ind_Latn
```

The script exports `encoder`, `decoder_init`, and `decoder_with_past` in isolated subprocesses, quantizes `MatMul`, `Gemm`, and `Gather` weights to INT8 in memory without writing intermediate FP32 ONNX files to disk, generates `engine.toml`, and runs an ONNX Runtime verification pass.

### Custom Engine Directory Layout (`engine.toml`)

Any directory passed to `--model-dir` (or placed under `~/.pdftrans/models/<name>/` and selected with `-e <name>`) needs:

- `config.json` (Hugging Face model config with `decoder_start_token_id`, `eos_token_id`, `decoder_layers`)
- `tokenizer.json`
- `encoder_model_quantized.onnx`
- `decoder_model_quantized.onnx`
- `decoder_with_past_model_quantized.onnx` (optional; enables O(N) KV-cache decoding)
- `engine.toml` (optional; required when the model needs explicit source/target language tokens)

Example `engine.toml`:

```toml
name = "nllb-en-id-finetuned"
source_repo = "Ik45/nllb-en-id-finetuned"
src_lang_token = "eng_Latn"
tgt_lang_token = "ind_Latn"
src_lang_token_id = 86758
forced_bos_token_id = 86786
max_new_tokens = 384
```

## Offline Model Comparison

| Model | Params | Quantized Size | Published EN-ID Quality | Upstream License |
| --- | --- | --- | --- | --- |
| `Helsinki-NLP/opus-mt-en-id` | ~77M | 151.5 MB | 38.3 BLEU / 0.636 chr-F (Tatoeba) | Apache-2.0 |
| `Ik45/nllb-en-id-finetuned` | ~442M | 954.0 MB | 42.71 sacreBLEU / 66.68 chrF++ (FLORES-200 devtest) | CC-BY-NC 4.0 (Meta NLLB-200 base) |

Note on licensing: `Ik45/nllb-en-id-finetuned` derives from Meta `facebook/nllb-200-distilled-600M`, which is distributed under CC-BY-NC 4.0 (non-commercial). Use `opus-mt-en-id` if you need an Apache-2.0 offline model.

## Measured Offline Benchmarks

Measured on a 2-vCPU Linux `x86_64` VM using *Bug Bounty Bootcamp* (Vickie Li):

| Run | Engine | Scope | Cold Total | Extract | Translate | Write | Warm Cache |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chapter 3 | `opus-mt-en-id` | 10 pages (pp. 59-68), 84 translatable / 51 protected blocks, 113 YOLO regions | 115.25s | 8.65s | 102.12s | 2.51s | 11.67s - 12.48s (translate 0.00s) |
| Single page | `nllb-en-id-finetuned` | 1 page (p. 62), 9 translatable / 2 protected blocks, 12 YOLO regions | 24.93s | 0.98s | 12.01s (0.75 blocks/s) | 1.77s | Cached per block |

## Glossary Format

`pdftrans` ships with 589 built-in technical entries (cybersecurity, networking, web, cloud, cryptography, Linux, and common programming terms). ALL-UPPERCASE acronyms and HTTP verbs (such as `GET`, `POST`, `PUT`, `DELETE`, `API`, `DNS`, `IP`, `XSS`) require exact-case matching so ordinary lowercase words ("get", "post", "delete") are still translated normally.

External glossary files passed via `-g` support:

- **TSV / TXT**: `source_term<TAB>preferred_translation` per line, or a single column `term` to keep verbatim. Lines starting with `#` are ignored.
- **TOML**: `[terms]` table matching `~/.pdftrans/glossary.toml`.

Changing the active glossary automatically changes the BLAKE3 glossary signature in the cache key, preventing stale cached translations.

## Storage Layout

All configuration, runtime libraries, models, and cache live under `~/.pdftrans/` (override with `PDFTRANS_HOME`):

```text
~/.pdftrans/
├── config.toml          # Default engine, LLM model/base/keys, threads, min_font_scale, font paths
├── glossary.toml        # User-editable technical glossary merged with built-in terms
├── cache.db             # SQLite WAL translation cache
├── lib/
│   ├── libpdfium.so
│   └── libonnxruntime.so
└── models/
    ├── opus-mt-en-id/
    ├── nllb-en-id-finetuned/
    └── doclayout-yolo/
```

## Signal Handling and Safety

- **First `SIGINT` (`Ctrl+C`) or `SIGTERM`**: sets a cooperative cancellation flag. Active worker loops and HTTP retry backoffs stop cleanly (checked every 100ms), completed blocks remain committed in SQLite WAL cache, temporary `.tmp` files are deleted, and the process exits with code `130`.
- **Second `SIGINT` / `SIGTERM`**: exits immediately via `_exit(130)`.
- **Input validation**: checks that the input is a regular non-empty file containing a `%PDF-` header before loading Pdfium or translation engines.

## Limitations

- **Scanned / image-only PDFs**: `pdftrans` expects selectable text streams. It does not run OCR.
- **Platform**: `pdftrans setup` fetches Linux `x86_64` (`glibc`) shared libraries. Other platforms require supplying `PDFIUM_LIB_PATH` and `ORT_DYLIB_PATH` manually.
- **Unofficial free endpoints**: `google`, `bing`, and `lingva` rely on public endpoints that may throttle heavy batches; keep `--concurrency` conservative (2 to 3) and rely on `cache.db` for resume.
- **Complex ligatures and RTL scripts**: Font embedding and reflow target Latin-script technical PDFs (English to Indonesian).
