# pdftrans

Penerjemah dokumen PDF murni (Inggris ke Indonesia) berbasis Rust untuk Linux `x86_64` (`glibc`) yang menulis ulang teks langsung di dalam content stream PDF.

Berbeda dari konverter PDF-ke-Markdown atau PDF-ke-Word yang membongkar struktur halaman, `pdftrans` mempertahankan gambar, diagram vektor, tabel, blok kode, URL, istilah teknis, dan geometri halaman asli di tempatnya. Alat ini dirancang khusus untuk dokumen PDF digital dengan teks yang dapat dipilih (*selectable text*), bukan untuk PDF hasil foto atau scan OCR.

## Instalasi Cepat (Binary Rilis)

Unduh binary tunggal (~12 MB, dikompilasi dengan `mold` dan profil `dist` LTO) langsung dari halaman [GitHub Releases](https://github.com/GMJayy/pdftrans/releases):

```bash
curl -fLO https://github.com/GMJayy/pdftrans/releases/latest/download/pdftrans-linux-x86_64
chmod +x pdftrans-linux-x86_64
sudo mv pdftrans-linux-x86_64 /usr/local/bin/pdftrans

# Setup ringan (hanya unduh libpdfium.so ke ~/.pdftrans/, ~15-20 MB)
pdftrans setup

# Terjemahkan PDF pertama Anda (bawaan: cloud Google gratis, heuristik geometris tanpa YOLO)
pdftrans translate buku.pdf

# Opsional: unduh juga runtime ONNX, opus-mt-en-id, dan DocLayout-YOLO (~250 MB)
pdftrans setup --local
```

## Tiga Mode Mesin Terjemahan

Seluruh mode tersedia dalam satu binary tanpa dependensi Python saat runtime:

- **Cloud NMT gratis (tanpa API key, tanpa beban RAM model NMT)**: `google` (dengan failover otomatis `translate.googleapis.com` ke `clients5.google.com`), `bing` (Edge Translate), `mymemory`, dan `lingva`.
- **ONNX NMT lokal (100% offline)**: `Helsinki-NLP/opus-mt-en-id` (bawaan) dan `Ik45/nllb-en-id-finetuned` (atau model seq2seq ONNX kustom) lewat ONNX Runtime.
- **LLM (free tier cloud atau Ollama lokal)**: `gemini` (Google AI Studio), `groq`, `openrouter`, `openai` (endpoint kompatibel OpenAI), dan `ollama`.

## Arsitektur 4 Tahap

1. **Ekstraksi Tata Letak Hibrida (`pdfium-render` + `DocLayout-YOLO`)**
   Pdfium mengekstrak kotak batas karakter, posisi baseline asli (`origin_y`), flag font bawaan (tebal, miring, monospace, sans-serif), warna RGB, gambar, garis vektor tabel, dan sudut rotasi glyph. Jika aktif, DocLayout-YOLO (ONNX 1024px) menandai area semantik (judul, tabel, gambar, keterangan, header/footer, rumus) lalu dilepas dari RAM sebelum terjemahan dimulai.
2. **Klasifikasi, Proteksi, dan Masking**
   Blok kode, running header/footer, halaman Daftar Isi (baik yang memakai *dot leader* maupun modern tanpa titik-titik), sampul penuh, rumus terisolasi, label gambar pendek, serta teks vertikal/miring dilindungi agar tidak tersentuh. Di dalam paragraf yang diterjemahkan, rentang monospace inline, URL, alamat IP, dan path file disembunyikan sebagai token `ZXC{n}`, sementara istilah teknis diproses dalam satu lintasan Aho-Corasick (`GLS{n}Q`).
3. **Terjemahan Berbasis Cache SQLite**
   Mesin ONNX offline berjalan per kalimat dengan KV-cache *zero-copy*. Mesin cloud dan LLM berjalan dalam mode paragraf (hingga 2.400 karakter per panggilan) dengan konkurensi terkontrol dan backoff HTTP 429/5xx. Awalan bullet dilepas sementara sebelum dikirim ke NMT lalu dipasang kembali agar tidak hilang, ligatur PDF (`fi`, `fl`, `ff`) dinormalisasi, dan judul `ALL-CAPS` dikapitalisasi sebelum unmasking istilah glosarium. Hasil disimpan di `~/.pdftrans/cache.db` memakai hash BLAKE3.
4. **Penulisan Ulang PDF di Tempat (`lopdf` + `subsetter`)**
   Stream asli halaman dibungkus dalam `q ... Q` agar sisa transformasi `cm` atau clipping path tidak mengganggu teks baru. Operator teks asli di area terjemahan dihapus (termasuk pemrosesan rekursif aman-siklus di `/Subtype /Form` XObject dan pemisahan array `TJ` lintas kolom memakai mode render tak terlihat `3 Tr`). Teks terjemahan di-reflow ke kotak aslinya dengan font TrueType Type0/Identity-H yang di-subset, objek yatim dibersihkan (`prune_objects` + `renumber_objects` + `compress`), dan file disimpan secara atomik dalam format XRef standar yang lolos `qpdf --check` tanpa peringatan serta mendukung pratinjau thumbnail file explorer Linux.

## Penanganan Tata Letak Universal

`pdftrans` menangani berbagai pola penerbitan PDF nyata secara geometris tanpa aturan khusus untuk buku tertentu:

- **Non-zero `CropBox` & area bleed**: Koordinat YOLO, perataan tengah/kanan, dan ambang header/footer dijangkarkan ke `CropBox` aktif, sementara teks *print slug* InDesign di luar `CropBox` otomatis diabaikan.
- **Auto-repair PDF bermasalah**: Membuang byte UTF-8 BOM di depan header `%PDF-` di memori secara otomatis, dan memakai `qpdf` (jika terpasang) saat tabel xref dokumen sumber rusak.
- **Tipografi & bullet legacy**: Memetakan glyph `ZapfDingbats`/`Wingdings`/`Webdings` ke simbol Unicode asli dengan fallback glyph di `font.rs`, mengenali heading sans/display berbobot Medium (`Weight500`) sebagai tebal, dan memisahkan baris berbeda warna RGB.
- **Kolom, daftar, dan perataan**: Deteksi otomatis gutter 2-kolom sempit (`>= 10pt`) saat `--no-yolo`, proteksi perataan kiri/tengah/kanan, pemisahan daftar bernomor (`1. `, `(2) `), *hanging indent* pada baris lanjutan daftar, serta fallback penskalaan vertikal untuk sel tabel rapat.
- **Proteksi halaman & glyph berotasi**: Teks miring/vertikal (label sumbu grafik, watermark diagonal) dan halaman berotasi (`/Rotate 90/180/270`) dibiarkan utuh di posisi aslinya.

## Kompilasi dari Sumber

Prasyarat: Linux `x86_64` (`glibc`), toolchain Rust (`cargo`, `rustc`), font Latin TrueType sistem (`fonts-noto` atau `fonts-liberation`), dan opsional linker `mold` (sudah dikonfigurasi di `.cargo/config.toml`; hapus file tersebut jika ingin memakai linker default `ld`).

```bash
# Build harian cepat (ThinLTO + mold)
cargo build --release

# Build distribusi ukuran minimum (Fat LTO + codegen-units=1 + strip)
cargo build --profile dist
```

## Panduan Penggunaan

### Perintah Dasar

```bash
# Mode bawaan (Google Translate gratis, heuristik geometris tanpa YOLO)
pdftrans translate buku.pdf

# Rentang halaman tertentu (berbasis 1) menjadi file PDF terpisah
pdftrans translate buku.pdf -p 59-68 --subset-output -o bab3.id.pdf

# Output bilingual: halaman [Asli, Terjemahan] berselang-seling untuk audit tata letak
pdftrans translate buku.pdf -p 59-68 --bilingual --subset-output -o bab3.bilingual.pdf

# Gabungkan daftar istilah teknis tambahan (.tsv, .txt, atau .toml, maksimal 16 MB)
pdftrans translate buku.pdf -g istilah_tambahan.tsv

# Aktifkan deteksi tata letak DocLayout-YOLO secara opsional (butuh `pdftrans setup --local`)
pdftrans translate buku.pdf --yolo
```

### Mesin Cloud Gratis (Tanpa API Key)

```bash
# Google Translate (failover otomatis antar endpoint publik)
pdftrans translate buku.pdf -e google

# Microsoft Edge / Bing Translate
pdftrans translate buku.pdf -e bing

# MyMemory API gratis (opsional: set MYMEMORY_EMAIL untuk kuota harian lebih besar)
pdftrans translate buku.pdf -e mymemory

# Lingva proxy open-source (bawaan https://lingva.ml)
pdftrans translate buku.pdf -e lingva --api-base https://lingva.ml
```

### Mesin LLM (Free Tier Cloud & Ollama Lokal)

Gunakan environment variable atau `~/.pdftrans/config.toml` alih-alih flag `--api-key` agar kunci tidak tercatat di riwayat shell:

```bash
# Google Gemini API (bawaan: gemini-2.5-flash)
export GEMINI_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e gemini

# Groq Cloud (bawaan: llama-3.3-70b-versatile)
export GROQ_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e groq

# OpenRouter (bawaan: meta-llama/llama-3.3-70b-instruct:free)
export OPENROUTER_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e openrouter -m google/gemma-3-27b-it:free

# Semua endpoint kompatibel OpenAI (OpenAI, DeepSeek, Cerebras, Together, vLLM)
export OPENAI_API_KEY="kunci-anda"
pdftrans translate buku.pdf -e openai --api-base https://api.openai.com/v1 -m gpt-4o-mini

# Ollama lokal (tanpa API key, bawaan: qwen2.5:7b)
pdftrans translate buku.pdf -e ollama -m qwen2.5:7b
```

Atur paralelisme HTTP dengan `--concurrency <N>` (bawaan: `3` untuk `google`/`bing`/`lingva`/`openai`, `2` untuk `mymemory`/`gemini`/`groq`/`openrouter`, dan `1` untuk `ollama`).

### Mesin ONNX Lokal (Offline)

```bash
# Model bawaan: Helsinki-NLP/opus-mt-en-id (~77M parameter)
pdftrans translate buku.pdf -e opus-mt -j 8

# Model akurasi lebih tinggi: Ik45/nllb-en-id-finetuned (~442M parameter, INT8 ONNX)
pdftrans translate buku.pdf -e nllb-en-id -p 62 --subset-output -o p62.nllb.pdf

# Direktori model ONNX kustom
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

## Konversi Model NLLB / M2M100 Kustom

`pdftrans setup --local` memasang `opus-mt-en-id` dan DocLayout-YOLO secara opsional. Untuk menambahkan `Ik45/nllb-en-id-finetuned` atau model seq2seq M2M100/NLLB lain dari Hugging Face (memerlukan Python 3 dengan `torch`, `transformers`, `onnx`, dan `onnxruntime`):

```bash
python3 scripts/convert_nllb_en_id.py \
  --src Ik45/nllb-en-id-finetuned \
  --out ~/.pdftrans/models/nllb-en-id-finetuned \
  --src-lang eng_Latn \
  --tgt-lang ind_Latn
```

Skrip ini mengekspor `encoder`, `decoder_init`, dan `decoder_with_past` dalam subproses terpisah, mengkuantisasi bobot `MatMul`, `Gemm`, dan `Gather` ke INT8 di memori, menulis `engine.toml`, lalu memverifikasi inferensi ONNX Runtime.

### Struktur Direktori Model Kustom (`engine.toml`)

Setiap direktori untuk `--model-dir` (atau `~/.pdftrans/models/<nama>/`) berisi:

- `config.json` (`decoder_start_token_id`, `eos_token_id`, `decoder_layers`)
- `tokenizer.json`
- `encoder_model_quantized.onnx`
- `decoder_model_quantized.onnx`
- `decoder_with_past_model_quantized.onnx` (opsional; mengaktifkan decoding KV-cache O(N))
- `engine.toml` (opsional; wajib jika model memakai token bahasa sumber/target eksplisit)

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
| Buku penuh (`--no-yolo`) | `google` | 418 halaman (3.711 blok diterjemahkan / 2.241 dilindungi) | 98,27 dtk | 0,95 dtk | 94,49 dtk | 2,74 dtk | Output terkompresi (~8,2 MB pada uji v1.1) |
| Bab 3 (2-vCPU + YOLO) | `opus-mt-en-id` | 10 halaman (hal. 59-68), 84 blok diterjemahkan / 51 dilindungi, 113 area YOLO | 115,25 dtk | 8,65 dtk | 102,12 dtk | 2,51 dtk | Warm cache: 11,67 - 12,48 dtk (terjemah 0,00 dtk) |
| Halaman tunggal (2-vCPU + YOLO) | `nllb-en-id-finetuned` | 1 halaman (hal. 62), 9 blok diterjemahkan / 2 dilindungi, 12 area YOLO | 24,93 dtk | 0,98 dtk | 12,01 dtk | 1,77 dtk | Di-cache per blok di SQLite |

## Format Glosarium

`pdftrans` menyertakan 589 entri istilah teknis bawaan (keamanan siber, jaringan, web, cloud, kriptografi, Linux, dan istilah pemrograman umum). Akronim huruf besar seluruhnya dan metode HTTP (`GET`, `POST`, `PUT`, `DELETE`, `API`, `DNS`, `IP`, `XSS`) dicocokkan secara *exact-case* agar kata huruf kecil biasa tetap diterjemahkan normal.

File glosarium eksternal lewat flag `-g` mendukung:

- **TSV / TXT**: `istilah_sumber<TAB>terjemahan_pilihan` per baris, atau satu kolom `istilah` untuk dipertahankan apa adanya. Baris berawalan `#` diabaikan.
- **TOML**: tabel `[terms]` dengan format yang sama seperti `~/.pdftrans/glossary.toml`.

Setiap perubahan glosarium otomatis mengubah tanda tangan BLAKE3 di kunci cache.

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

## Penanganan Sinyal dan Validasi Input

- **`SIGINT` (`Ctrl+C`) atau `SIGTERM` pertama**: mengaktifkan flag pembatalan kooperatif. Loop worker dan backoff HTTP berhenti bersih (dicek tiap 100 ms), blok yang sudah selesai tetap aman di `cache.db`, file sementara `.tmp` dihapus, dan proses keluar dengan kode `130`.
- **`SIGINT` / `SIGTERM` kedua**: keluar segera melalui `_exit(130)`.
- **Validasi input**: memastikan file input adalah file reguler tidak kosong dengan header `%PDF-` sebelum memuat Pdfium atau mesin terjemahan.

## Batasan

- **Hanya PDF digital murni**: `pdftrans` membutuhkan stream teks yang dapat dipilih (*selectable text*) dan tidak menjalankan OCR untuk PDF hasil foto/scan.
- **Gaya campuran di tengah kalimat**: satu blok paragraf memakai satu font dominan; penekanan *italic* atau **bold** parsial pada satu-dua kata di tengah kalimat tidak dipertahankan terpisah karena urutan kata berubah saat diterjemahkan.
- **Platform**: `pdftrans setup` mengunduh shared library untuk Linux `x86_64` (`glibc`). Platform lain perlu menyediakan `PDFIUM_LIB_PATH` dan `ORT_DYLIB_PATH` secara manual.
- **Endpoint gratis tidak resmi**: `google`, `bing`, dan `lingva` bergantung pada endpoint publik yang bisa membatasi batch besar; jaga `--concurrency` tetap konservatif (2 sampai 3) dan manfaatkan `cache.db` untuk melanjutkan proses.
- **Aksara RTL**: penyematan font dan reflow ditujukan untuk PDF teknis beraksara Latin (Inggris ke Indonesia).

## Uninstall

```bash
./uninstall.sh              # Hapus binary dan direktori ~/.pdftrans/
./uninstall.sh --keep-data  # Hapus binary saja, pertahankan model dan cache
./uninstall.sh -y           # Tanpa prompt konfirmasi
```
