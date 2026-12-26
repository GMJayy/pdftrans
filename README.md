# pdftrans

`pdftrans` adalah penerjemah dokumen PDF berbasis Rust untuk Linux (`x86_64`, `glibc`) yang mempertahankan tata letak asli dokumen. Alat ini menerjemahkan PDF berbahasa Inggris ke bahasa Indonesia langsung di dalam stream PDF tanpa konversi ke Markdown dan tanpa rasterisasi halaman, sehingga gambar, tabel, diagram vektor, blok kode, token monospace inline, URL, dan rumus tetap berada di posisi aslinya.

Seluruh fungsionalitas dikemas dalam satu binary rilis (~12 MB) dengan tiga mode mesin terjemahan:

- **ONNX NMT lokal (offline)**: `Helsinki-NLP/opus-mt-en-id` (bawaan) dan `Ik45/nllb-en-id-finetuned` (atau model seq2seq ONNX kustom) lewat ONNX Runtime.
- **Cloud NMT gratis (tanpa API key, tanpa beban RAM model NMT lokal)**: `google` (dengan failover otomatis `translate.googleapis.com` ke `clients5.google.com`), `bing` (Edge Translate), `mymemory`, dan `lingva`.
- **Mesin LLM (free tier cloud atau Ollama lokal)**: `gemini` (Google AI Studio), `groq`, `openrouter`, `openai` (semua endpoint kompatibel OpenAI), dan `ollama`.

## Cara Kerja

`pdftrans` memproses PDF dalam empat tahap:

1. **Ekstraksi tata letak hibrida (`pdfium-render` + `DocLayout-YOLO`)**: Pdfium mengekstrak kotak batas (*bounding box*) karakter, posisi baseline asli (`origin_y`), flag font bawaan (tebal, miring, monospace, sans-serif), warna, gambar, dan garis vektor tabel. Jika diaktifkan, DocLayout-YOLO (ONNX 1024px) menandai area semantik (judul, tabel, gambar, keterangan gambar, header/footer, rumus terisolasi) lalu dilepas dari RAM sebelum tahap terjemahan dimulai.
2. **Klasifikasi dan masking**: Blok kode, running header/footer, halaman Daftar Isi (*TOC dot-leader*), sampul penuh, rumus terisolasi, dan label gambar pendek ditandai sebagai dilindungi (*protected*). Di dalam blok yang diterjemahkan, rentang monospace inline, URL, alamat IP, dan path file disembunyikan sebagai token `ZXC{n}`, sementara istilah teknis diproses dalam satu lintasan dengan automaton Aho-Corasick (`GLS{n}Q`).
3. **Terjemahan dengan cache SQLite**: Mesin ONNX offline berjalan per kalimat dengan KV-cache *zero-copy* dan penekan pengulangan n-gram. Mesin cloud gratis (`google`, `bing`, `lingva`) dan LLM berjalan dalam mode paragraf (hingga 2.400 karakter per panggilan) dengan pembatasan konkurensi dan backoff yang bisa dihentikan saat HTTP 429/5xx. Hasil disimpan di `~/.pdftrans/cache.db` berdasarkan hash BLAKE3 dari ID engine/model, pasangan bahasa, tanda tangan glosarium, dan teks yang dinormalisasi.
4. **Penulisan ulang PDF di tempat (`lopdf` + `subsetter`)**: Operator teks asli yang tumpang tindih dengan blok terjemahan dihapus (termasuk penghapusan rekursif aman-siklus di dalam `/Subtype /Form` XObject). Teks hasil terjemahan di-reflow ke kotak aslinya dengan penjangkaran baseline presisi, deteksi perataan tengah/kiri/kanan, penskalaan adaptif (termasuk penyesuaian lebar otomatis untuk judul display satu baris agar tidak menimpa subjudul), serta penyematan glyph Unicode sebagai font TrueType Type0/Identity-H yang di-subset. Objek tak terpakai dibersihkan (`prune_objects`), lalu dokumen dikompresi dengan PDF 1.5+ Object Stream (`/ObjStm`) dan ditulis secara atomik lewat file sementara `.tmp`.

## Prasyarat

- **OS / Arsitektur**: Linux `x86_64` (`glibc`).
- **Toolchain build**: Rust (`cargo`, `rustc`). Opsional: linker `mold` (`.cargo/config.toml` sudah dikonfigurasi untuk `mold` dan ThinLTO; hapus atau ubah file tersebut jika `mold` belum terpasang).
- **Font sistem**: Font Latin TrueType seperti `fonts-noto` atau `fonts-liberation` (terdeteksi otomatis dari `/usr/share/fonts/`, atau bisa diatur manual di `~/.pdftrans/config.toml`).
- **Opsional (hanya untuk konversi model NLLB/M2M100 kustom)**: Python 3 dengan `torch`, `transformers`, `onnx`, dan `onnxruntime`.

## Kompilasi dan Setup Awal

Kompilasi binary rilis:

```bash
cargo build --release
```

Binary rilis berukuran sekitar 12 MB akan dihasilkan di `target/release/pdftrans`.

Unduh pustaka runtime (`libpdfium.so`, `libonnxruntime.so`), model terjemahan INT8 bawaan (`Xenova/opus-mt-en-id`), dan `DocLayout-YOLO` ke `~/.pdftrans/`:

```bash
./target/release/pdftrans setup
```

Tambahkan `--force` jika ingin mengunduh ulang seluruh aset. Semua unduhan ditulis ke file sementara terlebih dahulu lalu di-rename secara atomik setelah selesai.

## Panduan Penggunaan

### Terjemahan Dasar

```bash
# Mesin offline bawaan (opus-mt-en-id)
pdftrans translate buku.pdf

# Rentang halaman tertentu (berbasis 1) menjadi file PDF terpisah
pdftrans translate buku.pdf -p 59-68 --subset-output -o bab3.id.pdf

# Output bilingual: halaman [Asli, Terjemahan] berselang-seling untuk pengecekan tata letak
pdftrans translate buku.pdf -p 59-68 --bilingual --subset-output -o bab3.bilingual.pdf

# Gabungkan daftar istilah teknis tambahan (.tsv, .txt, atau .toml, maksimal 16 MB)
pdftrans translate buku.pdf -g istilah_tambahan.tsv

# Lewati DocLayout-YOLO dan gunakan heuristik geometris/vektor saja (lebih cepat)
pdftrans translate buku.pdf --no-yolo
```

### Mesin Cloud Gratis (Tanpa API Key)

Mesin cloud tidak memuat bobot model NMT ke RAM lokal dan mengirim teks per paragraf penuh agar konteks kalimat lebih utuh:

```bash
# Google Translate (endpoint publik gratis dengan failover otomatis)
pdftrans translate buku.pdf -e google

# Microsoft Edge / Bing Translate (JWT publik jangka pendek)
pdftrans translate buku.pdf -e bing

# MyMemory API gratis (opsional: set MYMEMORY_EMAIL untuk kuota harian lebih besar)
pdftrans translate buku.pdf -e mymemory

# Lingva proxy open-source (bawaan https://lingva.ml, bisa diubah dengan --api-base)
pdftrans translate buku.pdf -e lingva --api-base https://lingva.ml
```

### Mesin LLM (Free Tier Cloud dan Ollama Lokal)

Mesin LLM menggunakan system prompt ketat agar placeholder (`ZXC{n}` dan `GLS{n}Q`) tidak berubah pada `temperature = 0.1` dalam mode paragraf. Gunakan environment variable atau `~/.pdftrans/config.toml` alih-alih flag `--api-key` agar kunci tidak tercatat di riwayat shell.

```bash
# Google Gemini API (free tier lewat Google AI Studio, bawaan: gemini-2.5-flash)
export GEMINI_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e gemini

# Groq Cloud (free tier cepat, bawaan: llama-3.3-70b-versatile)
export GROQ_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e groq

# OpenRouter (model free tier, bawaan: meta-llama/llama-3.3-70b-instruct:free)
export OPENROUTER_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e openrouter -m google/gemma-3-27b-it:free

# Semua API kompatibel OpenAI (OpenAI, DeepSeek, Cerebras, Together, vLLM)
export OPENAI_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e openai --api-base https://api.openai.com/v1 -m gpt-4o-mini

# Ollama lokal (tanpa API key, bawaan: qwen2.5:7b)
pdftrans translate buku.pdf -e ollama -m qwen2.5:7b
```

Gunakan `--concurrency <N>` untuk mengatur jumlah permintaan HTTP paralel (bawaan: `3` untuk `google`/`bing`/`lingva`/`openai`, `2` untuk `mymemory`/`gemini`/`groq`/`openrouter`, dan `1` untuk `ollama`).

### Mesin ONNX Lokal (Offline)

```bash
# Model offline bawaan: Helsinki-NLP/opus-mt-en-id (~77M parameter)
pdftrans translate buku.pdf -e opus-mt -j 8

# Model offline akurasi lebih tinggi: Ik45/nllb-en-id-finetuned (~442M parameter, INT8 ONNX)
pdftrans translate buku.pdf -e nllb-en-id -p 62 --subset-output -o p62.nllb.pdf

# Direktori model ONNX kustom (menggantikan --engine)
pdftrans translate buku.pdf --model-dir /path/ke/model-onnx-anda
```

### Inspeksi Tata Letak dan Kelola Cache

```bash
# Cetak blok teks hasil ekstraksi, kelas YOLO, bounding box, dan teks termasking
pdftrans inspect buku.pdf -p 59-62

# Lihat jumlah entri dan ukuran cache SQLite
pdftrans cache

# Hapus seluruh cache terjemahan dan jalankan VACUUM pada cache.db
pdftrans cache --clear
```

## Ringkasan Engine

| Engine (`-e`) | Tipe | API Key / Env Var | Model / Endpoint Bawaan | Mode |
| --- | --- | --- | --- | --- |
| `opus-mt` | Offline ONNX | Tidak perlu | `~/.pdftrans/models/opus-mt-en-id` | Kalimat |
| `nllb-en-id` | Offline ONNX | Tidak perlu | `~/.pdftrans/models/nllb-en-id-finetuned` | Kalimat |
| `google` | Cloud Gratis | Tidak perlu | `translate.googleapis.com` | Paragraf |
| `bing` | Cloud Gratis | Tidak perlu | Edge Translator (`api-edge.cognitive.microsofttranslator.com`) | Paragraf |
| `mymemory` | Cloud Gratis | Tidak perlu (`MYMEMORY_EMAIL` opsional) | `api.mymemory.translated.net` | Kalimat |
| `lingva` | Cloud Gratis | Tidak perlu | `https://lingva.ml` (`--api-base`) | Paragraf |
| `gemini` | Cloud LLM | `GEMINI_API_KEY` | `gemini-2.5-flash` | Paragraf |
| `groq` | Cloud LLM | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | Paragraf |
| `openrouter` | Cloud LLM | `OPENROUTER_API_KEY` | `meta-llama/llama-3.3-70b-instruct:free` | Paragraf |
| `openai` | Cloud / LLM Kustom | `OPENAI_API_KEY` | `gpt-4o-mini` (`--api-base`) | Paragraf |
| `ollama` | LLM Lokal | Tidak perlu | `qwen2.5:7b` (`http://localhost:11434/v1`) | Paragraf |

## Konversi Model `Ik45/nllb-en-id-finetuned` atau NLLB/M2M100 Kustom

`pdftrans setup` memasang `opus-mt-en-id` secara default. Untuk menambahkan `Ik45/nllb-en-id-finetuned` atau model seq2seq M2M100/NLLB lain dari Hugging Face, jalankan skrip konversi bawaan:

```bash
python3 scripts/convert_nllb_en_id.py \
  --src Ik45/nllb-en-id-finetuned \
  --out ~/.pdftrans/models/nllb-en-id-finetuned \
  --src-lang eng_Latn \
  --tgt-lang ind_Latn
```

Skrip ini mengekspor `encoder`, `decoder_init`, dan `decoder_with_past` dalam subproses terpisah, mengkuantisasi bobot `MatMul`, `Gemm`, dan `Gather` ke INT8 langsung di memori tanpa menulis file FP32 sementara ke disk, membuat `engine.toml`, dan menjalankan uji verifikasi ONNX Runtime.

### Struktur Direktori Model Kustom (`engine.toml`)

Setiap direktori yang diberikan ke `--model-dir` (atau diletakkan di `~/.pdftrans/models/<nama>/` lalu dipanggil lewat `-e <nama>`) memerlukan:

- `config.json` (konfigurasi Hugging Face dengan `decoder_start_token_id`, `eos_token_id`, `decoder_layers`)
- `tokenizer.json`
- `encoder_model_quantized.onnx`
- `decoder_model_quantized.onnx`
- `decoder_with_past_model_quantized.onnx` (opsional; mengaktifkan decoding KV-cache O(N))
- `engine.toml` (opsional; wajib jika model membutuhkan token bahasa sumber/target eksplisit)

Contoh `engine.toml`:

```toml
name = "nllb-en-id-finetuned"
source_repo = "Ik45/nllb-en-id-finetuned"
src_lang_token = "eng_Latn"
tgt_lang_token = "ind_Latn"
src_lang_token_id = 86758
forced_bos_token_id = 86786
max_new_tokens = 384
```

## Perbandingan Model Offline

| Model | Parameter | Ukuran Terkuantisasi | Kualitas EN-ID Terpublikasi | Lisensi Upstream |
| --- | --- | --- | --- | --- |
| `Helsinki-NLP/opus-mt-en-id` | ~77M | 151,5 MB | 38.3 BLEU / 0.636 chr-F (Tatoeba) | Apache-2.0 |
| `Ik45/nllb-en-id-finetuned` | ~442M | 954,0 MB | 42.71 sacreBLEU / 66.68 chrF++ (FLORES-200 devtest) | CC-BY-NC 4.0 (basis Meta NLLB-200) |

Catatan lisensi: `Ik45/nllb-en-id-finetuned` diturunkan dari `facebook/nllb-200-distilled-600M` milik Meta yang berlisensi CC-BY-NC 4.0 (non-komersial). Gunakan `opus-mt-en-id` jika memerlukan model offline berlisensi Apache-2.0.

## Benchmark Terukur

Diukur pada VM Linux `x86_64` menggunakan buku teknis *Bug Bounty Bootcamp* (Vickie Li, 418 halaman, ukuran asli 10,79 MB):

| Pengujian | Engine | Cakupan | Total Cold | Ekstrak | Terjemah | Tulis | Catatan / Warm Cache |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Buku penuh (`--no-yolo`) | `google` | 418 halaman (3.711 blok diterjemahkan / 2.241 dilindungi) | 98,27 dtk | 0,95 dtk | 94,49 dtk | 2,74 dtk | Output ~8,2 MB (kompresi `/ObjStm`) |
| Bab 3 (2-vCPU + YOLO) | `opus-mt-en-id` | 10 halaman (hal. 59-68), 84 blok diterjemahkan / 51 dilindungi, 113 area YOLO | 115,25 dtk | 8,65 dtk | 102,12 dtk | 2,51 dtk | Warm cache: 11,67 - 12,48 dtk (terjemah 0,00 dtk) |
| Halaman tunggal (2-vCPU + YOLO) | `nllb-en-id-finetuned` | 1 halaman (hal. 62), 9 blok diterjemahkan / 2 dilindungi, 12 area YOLO | 24,93 dtk | 0,98 dtk | 12,01 dtk | 1,77 dtk | Di-cache per blok di SQLite |

## Format Glosarium

`pdftrans` menyertakan 589 entri istilah teknis bawaan (keamanan siber, jaringan, web, cloud, kriptografi, Linux, dan istilah pemrograman umum). Akronim huruf besar seluruhnya dan metode HTTP (seperti `GET`, `POST`, `PUT`, `DELETE`, `API`, `DNS`, `IP`, `XSS`) dicocokkan secara *exact-case* agar kata huruf kecil biasa ("get", "post", "delete") tetap diterjemahkan normal.

File glosarium eksternal lewat flag `-g` mendukung:

- **TSV / TXT**: `istilah_sumber<TAB>terjemahan_pilihan` per baris, atau satu kolom `istilah` untuk dipertahankan apa adanya. Baris yang diawali `#` diabaikan.
- **TOML**: tabel `[terms]` dengan format yang sama seperti `~/.pdftrans/glossary.toml`.

Setiap perubahan glosarium otomatis mengubah tanda tangan BLAKE3 di kunci cache sehingga hasil terjemahan lama tidak bercampur dengan glosarium baru.

## Struktur Penyimpanan

Seluruh konfigurasi, pustaka runtime, model, dan cache disimpan terpusat di `~/.pdftrans/` (bisa diubah lewat `PDFTRANS_HOME`):

```text
~/.pdftrans/
├── config.toml          # Engine bawaan, model/endpoint/key LLM, thread, min_font_scale, path font
├── glossary.toml        # Glosarium teknis yang bisa diedit pengguna (digabung dengan bawaan)
├── cache.db             # Cache terjemahan SQLite WAL
├── lib/
│   ├── libpdfium.so
│   └── libonnxruntime.so
└── models/
    ├── opus-mt-en-id/
    ├── nllb-en-id-finetuned/
    └── doclayout-yolo/
```

## Penanganan Sinyal dan Keamanan

- **`SIGINT` (`Ctrl+C`) atau `SIGTERM` pertama**: mengaktifkan flag pembatalan kooperatif. Loop worker dan backoff HTTP berhenti bersih (dicek tiap 100 ms), blok yang sudah selesai tetap tersimpan aman di cache SQLite WAL, file sementara `.tmp` dihapus, dan proses keluar dengan kode `130`.
- **`SIGINT` / `SIGTERM` kedua**: keluar segera melalui `_exit(130)`.
- **Validasi input**: memastikan file input adalah file reguler tidak kosong dengan header `%PDF-` sebelum memuat Pdfium atau mesin terjemahan.

## Batasan

- **PDF hasil scan / hanya gambar**: `pdftrans` membutuhkan stream teks yang dapat dipilih (*selectable text*) dan tidak menjalankan OCR.
- **Platform**: `pdftrans setup` mengunduh pustaka shared library untuk Linux `x86_64` (`glibc`). Platform lain perlu menyediakan `PDFIUM_LIB_PATH` dan `ORT_DYLIB_PATH` secara manual.
- **Endpoint gratis tidak resmi**: `google`, `bing`, dan `lingva` bergantung pada endpoint publik yang bisa membatasi (*throttle*) batch besar; jaga `--concurrency` tetap konservatif (2 sampai 3) dan manfaatkan `cache.db` untuk melanjutkan proses.
- **Ligatur kompleks dan aksara RTL**: penyematan font dan reflow ditujukan untuk PDF teknis beraksara Latin (Inggris ke Indonesia).

## Uninstall

Untuk menghapus binary terpasang (`~/.local/bin/pdftrans`, `~/.cargo/bin/pdftrans`, atau `/usr/local/bin/pdftrans`) beserta direktori data `~/.pdftrans/` (model, pustaka, konfigurasi, dan cache):

```bash
./uninstall.sh

# Hapus binary saja, pertahankan model dan cache di ~/.pdftrans/
./uninstall.sh --keep-data

# Tanpa prompt konfirmasi
./uninstall.sh -y
```
