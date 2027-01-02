mod cache;
mod config;
mod pdf;
mod signal;
mod translate;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use flate2::read::GzDecoder;
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tar::Archive;

use crate::cache::TranslationCache;
use crate::config::{resolve_fonts, AppPaths};
use crate::pdf::classifier::{classify_page, unmask_text};
use crate::pdf::extractor::HybridExtractor;
use crate::pdf::font::FontRegistry;
use crate::pdf::layout_ai::DocLayoutYolo;
use crate::pdf::writer::{write_translated_pdf, WriteOptions};
use crate::translate::cloud::{
    BingFreeTranslator, FailoverTranslator, GoogleFreeTranslator, LingvaTranslator,
    MyMemoryTranslator,
};
use crate::translate::llm::{GeminiLlmTranslator, OpenAiCompatTranslator};
use crate::translate::mock::MockTranslator;
use crate::translate::onnx::OnnxMarianTranslator;
use crate::translate::{translate_batch_with_cache, CompiledGlossary, Translator};

#[derive(Parser)]
#[command(
    name = "pdftrans",
    version,
    about = "Fast, lightweight, AI-layout-preserving local PDF translator in Rust"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Translate a PDF locally while preserving images, tables, vectors, diagrams, and code blocks
    Translate {
        /// Path to input PDF file
        input: PathBuf,

        /// Output PDF path (defaults to <input_stem>.id.pdf)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Specific 1-based page ranges to translate, e.g. "1-10,39,59-68"
        #[arg(short, long)]
        pages: Option<String>,

        /// Emit interleaved [Original, Translated] pages for layout/translation debugging
        #[arg(long)]
        bilingual: bool,

        /// When --pages is specified, output only the selected pages instead of the full PDF
        #[arg(long)]
        subset_output: bool,

        /// Merge an external technical wordlist/glossary (.tsv, .txt, or .toml)
        #[arg(short, long)]
        glossary: Option<PathBuf>,

        /// Enable optional DocLayout-YOLO ONNX layout detection (requires `pdftrans setup --local`)
        #[arg(long)]
        yolo: bool,

        /// Legacy no-op flag kept for backward compatibility (YOLO is now off by default)
        #[arg(long, hide = true)]
        no_yolo: bool,

        /// Bypass SQLite translation cache
        #[arg(long)]
        no_cache: bool,

        /// Use fast mock translator (+20% length expansion) to test layout/reflow without NMT
        #[arg(long)]
        mock: bool,

        /// Translation engine: free cloud ("google", "bing", "auto", "mymemory", "lingva"), LLM ("gemini", "groq", "openrouter", "openai", "ollama"), or offline ("opus-mt", "nllb-en-id")
        #[arg(short = 'e', long)]
        engine: Option<String>,

        /// Path to a custom local ONNX seq2seq model directory (overrides --engine)
        #[arg(long)]
        model_dir: Option<PathBuf>,

        /// Model name override for LLM engines (e.g. "gemini-2.5-flash", "llama-3.3-70b-versatile", "qwen2.5:7b")
        #[arg(short = 'm', long)]
        model: Option<String>,

        /// API key override for cloud LLM engines (prefer env vars like GEMINI_API_KEY / GROQ_API_KEY)
        #[arg(long)]
        api_key: Option<String>,

        /// Custom API base URL for OpenAI-compatible endpoints, Ollama, or self-hosted Lingva
        #[arg(long)]
        api_base: Option<String>,

        /// Max concurrent HTTP requests for cloud/LLM engines
        #[arg(long)]
        concurrency: Option<usize>,

        /// Number of CPU threads for ONNX Runtime inference
        #[arg(short = 'j', long)]
        threads: Option<usize>,
    },

    /// Download libpdfium.so into ~/.pdftrans/ (add --local for offline ONNX & DocLayout-YOLO)
    Setup {
        /// Re-download assets even if they already exist
        #[arg(long)]
        force: bool,

        /// Also download libonnxruntime.so, opus-mt-en-id, and DocLayout-YOLO (~250 MB)
        #[arg(long)]
        local: bool,
    },

    /// Inspect extracted layout blocks, YOLO regions, classifications, and masked placeholders
    Inspect {
        /// Path to input PDF file
        input: PathBuf,

        /// 1-based page ranges to inspect, e.g. "59-68"
        #[arg(short, long, default_value = "1")]
        pages: String,

        /// Enable optional DocLayout-YOLO during inspection (requires `pdftrans setup --local`)
        #[arg(long)]
        yolo: bool,

        /// Legacy no-op flag kept for backward compatibility (YOLO is now off by default)
        #[arg(long, hide = true)]
        no_yolo: bool,
    },

    /// Manage the local SQLite translation cache (~/.pdftrans/cache.db)
    Cache {
        /// Clear all cached translations
        #[arg(long)]
        clear: bool,
    },
}

fn main() {
    signal::install_handlers();
    if let Err(err) = run() {
        if signal::is_cancelled_err(&err) {
            eprintln!("[pdftrans] Stopped safely. Any completed blocks remain saved in SQLite cache.");
            std::process::exit(130);
        }
        eprintln!("Error: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let paths = AppPaths::resolve()?;
    paths.ensure_dirs()?;

    match cli.command {
        Commands::Translate {
            input,
            output,
            pages,
            bilingual,
            subset_output,
            glossary,
            yolo,
            no_yolo,
            no_cache,
            mock,
            engine,
            model_dir,
            model,
            api_key,
            api_base,
            concurrency,
            threads,
        } => cmd_translate(
            &paths,
            &input,
            output,
            pages.as_deref(),
            bilingual,
            subset_output,
            glossary.as_deref(),
            yolo && !no_yolo,
            no_cache,
            mock,
            engine.as_deref(),
            model_dir.as_deref(),
            model.as_deref(),
            api_key.as_deref(),
            api_base.as_deref(),
            concurrency,
            threads,
        ),
        Commands::Setup { force, local } => cmd_setup(&paths, force, local),
        Commands::Inspect {
            input,
            pages,
            yolo,
            no_yolo,
        } => cmd_inspect(&paths, &input, &pages, yolo && !no_yolo),
        Commands::Cache { clear } => cmd_cache(&paths, clear),
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_translate(
    paths: &AppPaths,
    input: &Path,
    output: Option<PathBuf>,
    pages_spec: Option<&str>,
    bilingual: bool,
    subset_output: bool,
    extra_glossary: Option<&Path>,
    use_yolo: bool,
    no_cache: bool,
    mock: bool,
    engine: Option<&str>,
    custom_model_dir: Option<&Path>,
    llm_model: Option<&str>,
    api_key: Option<&str>,
    api_base: Option<&str>,
    concurrency: Option<usize>,
    threads: Option<usize>,
) -> Result<()> {
    let t0 = Instant::now();
    validate_input_pdf(input)?;

    let mut cfg = paths.load_or_init_config()?;
    if let Some(t) = threads {
        cfg.intra_threads = t.max(1);
    }
    let mut glossary = paths.load_or_init_glossary()?;
    if let Some(gpath) = extra_glossary {
        let added = glossary.merge_file(gpath)?;
        println!("Loaded {} external glossary terms from {}", added, gpath.display());
    }
    let compiled_glossary = CompiledGlossary::compile(&glossary);

    let font_paths = resolve_fonts(&cfg)?;
    let mut font_registry = FontRegistry::load(&font_paths)?;

    let out_path = output.unwrap_or_else(|| {
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("translated");
        let suffix = if bilingual { "bilingual" } else { &cfg.target_lang };
        input.with_file_name(format!("{stem}.{suffix}.pdf"))
    });

    // 1. Optional DocLayout-YOLO ONNX layout detector (opt-in via --yolo)
    let yolo = if !use_yolo {
        None
    } else {
        let yolo_path = paths.yolo_model_path();
        if yolo_path.exists() {
            println!("Loading DocLayout-YOLO ONNX ({} threads)...", cfg.intra_threads);
            match DocLayoutYolo::load(&yolo_path, &paths.ort_lib_path(), cfg.intra_threads) {
                Ok(detector) => Some(detector),
                Err(e) => {
                    eprintln!("Warning: could not load DocLayout-YOLO ({e}); falling back to vector heuristics.");
                    None
                }
            }
        } else {
            eprintln!(
                "Warning: --yolo requested but DocLayout-YOLO model not found at {}. Run `pdftrans setup --local` first; continuing with geometric heuristics.",
                yolo_path.display()
            );
            None
        }
    };

    // 2. Hybrid PDF extraction via Pdfium (+ DocLayout-YOLO)
    let t_extract = Instant::now();
    let extractor = HybridExtractor::new(&paths.pdfium_lib_path())?;
    let total_pages = extractor.page_count(input)?;
    let page_indices = match pages_spec {
        Some(spec) => parse_page_ranges(spec, total_pages)?,
        None => (0..total_pages).collect(),
    };
    if page_indices.is_empty() {
        return Err(anyhow!(
            "No valid pages selected (document has {total_pages} pages)"
        ));
    }

    println!(
        "Extracting layout for {} / {} pages via Pdfium{}...",
        page_indices.len(),
        total_pages,
        if yolo.is_some() { " + DocLayout-YOLO" } else { "" }
    );
    let mut layouts = extractor.extract_pages(input, &page_indices, yolo.as_ref())?;
    // Drop YOLO and Pdfium handles before translation & lopdf writing to keep peak RAM low
    drop(yolo);
    drop(extractor);
    let extract_secs = t_extract.elapsed().as_secs_f64();

    // 3. Classify blocks & mask inline code/URLs
    let mut total_blocks = 0usize;
    let mut translatable_blocks = 0usize;
    let mut total_yolo_regions = 0usize;
    for layout in &mut layouts {
        total_yolo_regions += layout.yolo_regions.len();
        classify_page(layout, &glossary);
        total_blocks += layout.blocks.len();
        translatable_blocks += layout.blocks.iter().filter(|b| b.translate).count();
    }
    println!(
        "Extracted in {:.2}s: {} blocks ({} translatable, {} protected), {} YOLO regions, {} glossary terms.",
        extract_secs,
        total_blocks,
        translatable_blocks,
        total_blocks - translatable_blocks,
        total_yolo_regions,
        compiled_glossary.term_count()
    );

    signal::check_cancelled()?;

    // 4. Select translator backend (mock, free cloud, LLM, or offline ONNX) + SQLite cache
    let eff_model = llm_model.or(cfg.llm_model.as_deref());
    let eff_base = api_base.or(cfg.api_base.as_deref());
    let translator: Box<dyn Translator> = if mock {
        Box::new(MockTranslator)
    } else if let Some(dir) = custom_model_dir {
        let resolved_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("custom-onnx")
            .to_string();
        println!(
            "Loading offline ONNX model '{}' from {} ({} threads)...",
            resolved_name,
            dir.display(),
            cfg.intra_threads
        );
        let tr = OnnxMarianTranslator::load(
            &resolved_name,
            dir,
            &paths.ort_lib_path(),
            cfg.intra_threads,
        )?;
        println!(
            "  Engine ready: {} parallel workers, zero-copy KV-cache={}",
            tr.worker_count(),
            tr.has_kv_cache()
        );
        Box::new(tr)
    } else {
        let requested = engine.unwrap_or(&cfg.model_name);
        match requested.to_ascii_lowercase().as_str() {
            "google" | "google-free" | "gtx" => {
                let c = concurrency.unwrap_or(3);
                println!("Using free cloud engine: Google Translate (concurrency={c}, zero local NMT RAM).");
                Box::new(GoogleFreeTranslator::new(&cfg.source_lang, &cfg.target_lang, c))
            }
            "bing" | "edge" | "bing-free" => {
                let c = concurrency.unwrap_or(3);
                println!("Using free cloud engine: Microsoft Edge / Bing Translate (concurrency={c}).");
                Box::new(BingFreeTranslator::new(&cfg.source_lang, &cfg.target_lang, c))
            }
            "auto" | "auto-cloud" => {
                let c = concurrency.unwrap_or(3);
                println!("Using auto cloud engine: Google Translate -> Bing Edge failover (concurrency={c}).");
                Box::new(FailoverTranslator::new(
                    "auto-cloud",
                    Box::new(GoogleFreeTranslator::new(&cfg.source_lang, &cfg.target_lang, c)),
                    Box::new(BingFreeTranslator::new(&cfg.source_lang, &cfg.target_lang, c)),
                ))
            }
            "mymemory" | "mymemory-free" => {
                let c = concurrency.unwrap_or(2);
                println!("Using free cloud engine: MyMemory API (concurrency={c}).");
                Box::new(MyMemoryTranslator::new(&cfg.source_lang, &cfg.target_lang, c))
            }
            "lingva" | "lingva-free" => {
                let c = concurrency.unwrap_or(3);
                let tr = LingvaTranslator::new(eff_base, &cfg.source_lang, &cfg.target_lang, c)?;
                println!("Using free cloud engine: Lingva Translate (concurrency={c}).");
                Box::new(tr)
            }
            "gemini" => {
                let c = concurrency.unwrap_or(2);
                let key = api_key.or(cfg.gemini_api_key.as_deref());
                let tr = GeminiLlmTranslator::new(
                    eff_model,
                    key,
                    eff_base,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    c,
                )?;
                println!("Using LLM engine: {} (concurrency={c}, paragraph mode).", tr.model_id());
                Box::new(tr)
            }
            "groq" => {
                let c = concurrency.unwrap_or(2);
                let key = api_key.or(cfg.groq_api_key.as_deref());
                let tr = OpenAiCompatTranslator::new(
                    "groq",
                    "https://api.groq.com/openai/v1",
                    "llama-3.3-70b-versatile",
                    Some("GROQ_API_KEY"),
                    true,
                    eff_model,
                    key,
                    eff_base,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    c,
                )?;
                println!("Using LLM engine: {} (concurrency={c}, paragraph mode).", tr.model_id());
                Box::new(tr)
            }
            "openrouter" => {
                let c = concurrency.unwrap_or(2);
                let key = api_key.or(cfg.openrouter_api_key.as_deref());
                let tr = OpenAiCompatTranslator::new(
                    "openrouter",
                    "https://openrouter.ai/api/v1",
                    "meta-llama/llama-3.3-70b-instruct:free",
                    Some("OPENROUTER_API_KEY"),
                    true,
                    eff_model,
                    key,
                    eff_base,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    c,
                )?;
                println!("Using LLM engine: {} (concurrency={c}, paragraph mode).", tr.model_id());
                Box::new(tr)
            }
            "openai" | "openai-compat" => {
                let c = concurrency.unwrap_or(3);
                let key = api_key.or(cfg.openai_api_key.as_deref());
                let tr = OpenAiCompatTranslator::new(
                    "openai",
                    "https://api.openai.com/v1",
                    "gpt-4o-mini",
                    Some("OPENAI_API_KEY"),
                    eff_base.is_none(),
                    eff_model,
                    key,
                    eff_base,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    c,
                )?;
                println!("Using LLM engine: {} (concurrency={c}, paragraph mode).", tr.model_id());
                Box::new(tr)
            }
            "ollama" => {
                let c = concurrency.unwrap_or(1);
                let tr = OpenAiCompatTranslator::new(
                    "ollama",
                    "http://localhost:11434/v1",
                    "qwen2.5:7b",
                    None,
                    false,
                    eff_model,
                    api_key,
                    eff_base,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    c,
                )?;
                println!("Using local LLM engine: {} (concurrency={c}, paragraph mode).", tr.model_id());
                Box::new(tr)
            }
            _ => {
                let canonical = match requested.to_ascii_lowercase().as_str() {
                    "opus" | "opus-mt" | "opus-mt-en-id" => "opus-mt-en-id".to_string(),
                    "nllb" | "nllb-en-id" | "nllb-en-id-finetuned" | "ik45" => {
                        "nllb-en-id-finetuned".to_string()
                    }
                    _ => requested.to_string(),
                };
                let model_dir = paths.model_dir(&canonical)?;
                println!(
                    "Loading offline ONNX model '{}' from {} ({} threads)...",
                    canonical,
                    model_dir.display(),
                    cfg.intra_threads
                );
                let tr = OnnxMarianTranslator::load(
                    &canonical,
                    &model_dir,
                    &paths.ort_lib_path(),
                    cfg.intra_threads,
                )?;
                println!(
                    "  Engine ready: {} parallel workers, zero-copy KV-cache={}",
                    tr.worker_count(),
                    tr.has_kv_cache()
                );
                Box::new(tr)
            }
        }
    };

    let cache = if no_cache {
        None
    } else {
        Some(TranslationCache::open(&paths.cache_db)?)
    };

    // 5. Translate blocks in parallel across ONNX worker pool with progress bar
    let t_trans = Instant::now();
    let pb = ProgressBar::new(translatable_blocks as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "[{elapsed_precise}] {bar:36.cyan/blue} {pos}/{len} blocks ({eta})",
        )?
        .progress_chars("##-"),
    );

    let tasks: Vec<(usize, usize, String, Vec<String>)> = layouts
        .iter()
        .enumerate()
        .flat_map(|(pi, l)| {
            l.blocks.iter().enumerate().filter_map(move |(bi, b)| {
                if b.translate {
                    Some((pi, bi, b.masked_text.clone(), b.placeholders.clone()))
                } else {
                    None
                }
            })
        })
        .collect();

    // Deduplicate identical masked blocks before HTTP/engine dispatch while preserving page order
    // so blocks on the same page stay grouped inside the same batch.
    let mut unique_texts: Vec<String> = Vec::with_capacity(tasks.len());
    let mut unique_groups: Vec<Vec<(usize, usize, Vec<String>)>> = Vec::with_capacity(tasks.len());
    let mut seen_masked: HashMap<String, usize> = HashMap::with_capacity(tasks.len());
    for (pi, bi, masked, placeholders) in tasks {
        if let Some(&uidx) = seen_masked.get(&masked) {
            unique_groups[uidx].push((pi, bi, placeholders));
        } else {
            let uidx = unique_texts.len();
            seen_masked.insert(masked.clone(), uidx);
            unique_texts.push(masked);
            unique_groups.push(vec![(pi, bi, placeholders)]);
        }
    }
    let dup_saved = translatable_blocks.saturating_sub(unique_texts.len());
    if dup_saved > 0 {
        println!(
            "  Deduplicated {dup_saved} repeated block(s) ({} unique to translate).",
            unique_texts.len()
        );
    }

    // Partition unique blocks into engine-aware batches (respecting max_batch_items & max_batch_chars)
    let max_items = translator.max_batch_items().max(1);
    let max_chars = translator.max_batch_chars();
    let mut batches: Vec<Vec<usize>> = Vec::new();
    if max_items > 1 && max_chars > 0 {
        let mut cur_batch: Vec<usize> = Vec::new();
        let mut cur_chars = 0usize;
        for (uidx, text) in unique_texts.iter().enumerate() {
            let tlen = text.len();
            if !cur_batch.is_empty()
                && (cur_batch.len() >= max_items || cur_chars + tlen > max_chars)
            {
                batches.push(std::mem::take(&mut cur_batch));
                cur_chars = 0;
            }
            cur_batch.push(uidx);
            cur_chars += tlen;
        }
        if !cur_batch.is_empty() {
            batches.push(cur_batch);
        }
    } else {
        batches.extend((0..unique_texts.len()).map(|uidx| vec![uidx]));
    }

    let run_tasks = || -> Vec<Result<(usize, usize, String)>> {
        batches
            .par_iter()
            .flat_map(|batch_indices| {
                let total_blocks: usize = batch_indices
                    .iter()
                    .map(|&uidx| unique_groups[uidx].len())
                    .sum();
                if signal::is_cancelled() {
                    return (0..total_blocks)
                        .map(|_| Err(anyhow!(signal::CancelledError)))
                        .collect::<Vec<_>>();
                }
                let batch_refs: Vec<&str> = batch_indices
                    .iter()
                    .map(|&uidx| unique_texts[uidx].as_str())
                    .collect();
                let batch_results = translate_batch_with_cache(
                    translator.as_ref(),
                    cache.as_ref(),
                    &cfg.source_lang,
                    &cfg.target_lang,
                    &compiled_glossary,
                    &batch_refs,
                );
                let mut out = Vec::with_capacity(total_blocks);
                for (&uidx, res) in batch_indices.iter().zip(batch_results.into_iter()) {
                    let group = &unique_groups[uidx];
                    match res {
                        Ok(raw_translated) => {
                            for (pi, bi, placeholders) in group {
                                let unmasked = unmask_text(&raw_translated, placeholders);
                                pb.inc(1);
                                out.push(Ok((*pi, *bi, unmasked)));
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for _ in group {
                                pb.inc(1);
                                out.push(Err(anyhow!("{msg}")));
                            }
                        }
                    }
                }
                out
            })
            .collect()
    };

    // For network-bound cloud/LLM engines, size a local rayon pool to match --concurrency
    // so 4-6 concurrent HTTP requests still run even on 2-core machines.
    let cloud_pool_threads = if translator.prefers_paragraph_mode() {
        concurrency.unwrap_or(4).clamp(1, 6)
    } else {
        0
    };
    let results: Vec<Result<(usize, usize, String)>> = if cloud_pool_threads > 0 {
        match rayon::ThreadPoolBuilder::new()
            .num_threads(cloud_pool_threads)
            .build()
        {
            Ok(pool) => pool.install(run_tasks),
            Err(_) => run_tasks(),
        }
    } else {
        run_tasks()
    };

    if signal::is_cancelled() {
        pb.finish_and_clear();
        return Err(anyhow!(signal::CancelledError));
    }

    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut first_err: Option<anyhow::Error> = None;
    for res in results {
        match res {
            Ok((pi, bi, text)) => {
                layouts[pi].blocks[bi].translated_text = Some(text);
                succeeded += 1;
            }
            Err(e) => {
                failed += 1;
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if failed > 0 && succeeded == 0 {
        pb.finish_and_clear();
        return Err(first_err.unwrap_or_else(|| anyhow!("All translation blocks failed")));
    }
    if failed > 0 {
        eprintln!(
            "Warning: {failed} / {translatable_blocks} block(s) failed and kept original text (first error: {}). Re-run to retry only failed blocks via cache.",
            first_err.as_ref().map(|e| e.to_string()).unwrap_or_default()
        );
    }
    pb.finish_with_message("Translation complete");
    signal::check_cancelled()?;
    let trans_secs = t_trans.elapsed().as_secs_f64();
    println!(
        "Translated {} blocks in {:.2}s ({:.2} blocks/s).",
        translatable_blocks,
        trans_secs,
        translatable_blocks as f64 / trans_secs.max(0.001)
    );

    // 6. In-place PDF content-stream rewriting + recursive Form XObject stripping
    let t_write = Instant::now();
    println!("Rewriting PDF content streams in-place -> {}", out_path.display());
    write_translated_pdf(
        input,
        &out_path,
        &layouts,
        &mut font_registry,
        &WriteOptions {
            bilingual,
            keep_only_selected_pages: subset_output && pages_spec.is_some(),
            min_font_scale: cfg.min_font_scale,
        },
    )?;
    let write_secs = t_write.elapsed().as_secs_f64();

    println!(
        "Done in {:.2}s (extract {:.2}s | translate {:.2}s | write {:.2}s) -> {} ({})",
        t0.elapsed().as_secs_f64(),
        extract_secs,
        trans_secs,
        write_secs,
        out_path.display(),
        if bilingual { "bilingual debug mode" } else { "monolingual" }
    );
    Ok(())
}

fn cmd_inspect(paths: &AppPaths, input: &Path, pages_spec: &str, use_yolo: bool) -> Result<()> {
    validate_input_pdf(input)?;
    let cfg = paths.load_or_init_config()?;
    let glossary = paths.load_or_init_glossary()?;
    let yolo = if !use_yolo || !paths.yolo_model_path().exists() {
        None
    } else {
        DocLayoutYolo::load(&paths.yolo_model_path(), &paths.ort_lib_path(), cfg.intra_threads).ok()
    };

    let extractor = HybridExtractor::new(&paths.pdfium_lib_path())?;
    let total_pages = extractor.page_count(input)?;
    let page_indices = parse_page_ranges(pages_spec, total_pages)?;
    let mut layouts = extractor.extract_pages(input, &page_indices, yolo.as_ref())?;

    for layout in &mut layouts {
        classify_page(layout, &glossary);
        println!(
            "=== Page {} ({:.0}x{:.0} pt, {} images, {} YOLO regions, {} blocks) ===",
            layout.page_index + 1,
            layout.width,
            layout.height,
            layout.image_rects.len(),
            layout.yolo_regions.len(),
            layout.blocks.len()
        );
        for b in &layout.blocks {
            let preview_owned: String;
            let preview = if b.translate {
                b.masked_text.as_str()
            } else {
                preview_owned = b
                    .lines
                    .first()
                    .map(|l| l.plain_text())
                    .unwrap_or_default();
                preview_owned.as_str()
            };
            let short: String = preview.chars().take(85).collect();
            println!(
                "  #{:<2} [{:?} | yolo={:?}] tr={:<5} {:?} {:.1}pt ({:.0},{:.0})..({:.0},{:.0}) | {}",
                b.id,
                b.kind,
                b.yolo_class,
                b.translate,
                b.dominant_font,
                b.font_size,
                b.rect.x0,
                b.rect.y0,
                b.rect.x1,
                b.rect.y1,
                short
            );
        }
    }
    Ok(())
}

fn cmd_cache(paths: &AppPaths, clear: bool) -> Result<()> {
    let cache = TranslationCache::open(&paths.cache_db)?;
    if clear {
        cache.clear()?;
        println!("Cleared cache at {}", paths.cache_db.display());
    } else {
        let count = cache.count()?;
        let size = fs::metadata(&paths.cache_db).map(|m| m.len()).unwrap_or(0);
        println!(
            "Cache: {} entries ({:.2} MB) at {}",
            count,
            size as f64 / (1024.0 * 1024.0),
            paths.cache_db.display()
        );
    }
    Ok(())
}

fn cmd_setup(paths: &AppPaths, force: bool, local: bool) -> Result<()> {
    let _cfg = paths.load_or_init_config()?;
    let _ = paths.load_or_init_glossary()?;

    let http = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(180))
        .build();
    println!("Setting up pdftrans in {}...", paths.root.display());

    // 1. Download libpdfium.so (Linux x86_64 glibc) atomically
    let pdfium_dst = paths.pdfium_lib_path();
    if force || !pdfium_dst.exists() {
        signal::check_cancelled()?;
        println!("Downloading libpdfium.so...");
        let url = "https://github.com/bblanchon/pdfium-binaries/releases/latest/download/pdfium-linux-x64.tgz";
        let resp = http.get(url).call().context("Failed to download pdfium")?;
        let gz = GzDecoder::new(resp.into_reader());
        let mut archive = Archive::new(gz);
        let mut found = false;
        for entry in archive.entries()? {
            signal::check_cancelled()?;
            let mut entry = entry?;
            let path = entry.path()?.into_owned();
            if entry.header().entry_type().is_file()
                && entry.size() > 0
                && path.ends_with("libpdfium.so")
            {
                write_reader_atomic(&mut entry, &pdfium_dst)?;
                found = true;
                break;
            }
        }
        if !found {
            return Err(anyhow!("libpdfium.so was not found inside the downloaded archive"));
        }
        println!("  Saved {}", pdfium_dst.display());
    } else {
        println!("  libpdfium.so already exists (use --force to re-download)");
    }

    if !local {
        println!(
            "Cloud-ready setup complete! Run `pdftrans translate <file.pdf>` (default: Google Translate, zero local AI RAM)."
        );
        println!(
            "Tip: run `pdftrans setup --local` only if you want offline ONNX models or `--yolo` layout detection."
        );
        return Ok(());
    }

    // 2. Download libonnxruntime.so (Linux x86_64 glibc v1.32.0) atomically
    let ort_dst = paths.ort_lib_path();
    if force || !ort_dst.exists() {
        signal::check_cancelled()?;
        println!("Downloading libonnxruntime.so...");
        let url = "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz";
        let resp = http.get(url).call().context("Failed to download onnxruntime")?;
        let gz = GzDecoder::new(resp.into_reader());
        let mut archive = Archive::new(gz);
        for entry in archive.entries()? {
            signal::check_cancelled()?;
            let mut entry = entry?;
            let path = entry.path()?.into_owned();
            if entry.header().entry_type().is_file() && entry.size() > 0 {
                if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                    if fname.starts_with("libonnxruntime.so") {
                        let target = paths.lib_dir.join(fname);
                        write_reader_atomic(&mut entry, &target)?;
                    }
                }
            }
        }
        if !ort_dst.exists() {
            if let Ok(rd) = fs::read_dir(&paths.lib_dir) {
                for ent in rd.flatten() {
                    let name = ent.file_name().to_string_lossy().to_string();
                    if name.starts_with("libonnxruntime.so.") {
                        let mut src_f = File::open(ent.path())?;
                        write_reader_atomic(&mut src_f, &ort_dst)?;
                        break;
                    }
                }
            }
        }
        if !ort_dst.exists() {
            return Err(anyhow!("libonnxruntime.so was not found inside the downloaded archive"));
        }
        println!("  Saved {}", ort_dst.display());
    } else {
        println!("  libonnxruntime.so already exists");
    }

    // 3. Download quantized opus-mt-en-id ONNX models from HuggingFace
    let model_dir = paths.model_dir("opus-mt-en-id")?;
    fs::create_dir_all(&model_dir)?;
    let files = [
        ("config.json", "config.json"),
        ("tokenizer.json", "tokenizer.json"),
        (
            "onnx/encoder_model_quantized.onnx",
            "encoder_model_quantized.onnx",
        ),
        (
            "onnx/decoder_model_quantized.onnx",
            "decoder_model_quantized.onnx",
        ),
        (
            "onnx/decoder_with_past_model_quantized.onnx",
            "decoder_with_past_model_quantized.onnx",
        ),
    ];
    for (remote, local) in files {
        let dst = model_dir.join(local);
        if !force && dst.exists() {
            println!("  {} already exists", local);
            continue;
        }
        let url = format!("https://huggingface.co/Xenova/opus-mt-en-id/resolve/main/{remote}");
        println!("Downloading {local}...");
        download_to_file_atomic(&http, &url, &dst)?;
        println!("  Saved {}", dst.display());
    }

    // 4. Download DocLayout-YOLO ONNX (72 MB) for semantic layout detection
    let yolo_dst = paths.yolo_model_path();
    if let Some(parent) = yolo_dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if force || !yolo_dst.exists() {
        let url = "https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx/resolve/main/doclayout_yolo_docstructbench_imgsz1024.onnx";
        println!("Downloading doclayout_yolo_docstructbench_imgsz1024.onnx...");
        download_to_file_atomic(&http, url, &yolo_dst)?;
        println!("  Saved {}", yolo_dst.display());
    } else {
        println!("  doclayout_yolo_docstructbench_imgsz1024.onnx already exists");
    }

    println!("Setup complete! Ready to run `pdftrans translate <file.pdf>`.");
    Ok(())
}

/// Validates that `input` is an existing, non-empty regular file containing a `%PDF-` header.
fn validate_input_pdf(input: &Path) -> Result<()> {
    let meta = fs::metadata(input)
        .with_context(|| format!("Input PDF not found or unreadable: {}", input.display()))?;
    if !meta.is_file() {
        return Err(anyhow!(
            "Input path is not a regular file: {}",
            input.display()
        ));
    }
    if meta.len() == 0 {
        return Err(anyhow!("Input PDF file is empty (0 bytes): {}", input.display()));
    }
    let mut f = File::open(input)
        .with_context(|| format!("Failed to open input PDF: {}", input.display()))?;
    let mut header = [0u8; 1024];
    let n = f
        .read(&mut header)
        .with_context(|| format!("Failed to read header of {}", input.display()))?;
    if !header[..n].windows(5).any(|w| w == b"%PDF-") {
        return Err(anyhow!(
            "File does not appear to be a valid PDF (missing %PDF- header): {}",
            input.display()
        ));
    }
    Ok(())
}

/// Streams an HTTP download in 64 KiB chunks to a `.tmp` file with cooperative SIGINT checking,
/// deleting the partial temp file on cancel/error and atomically renaming on success.
fn write_reader_atomic<R: Read>(reader: &mut R, dst: &Path) -> Result<()> {
    signal::check_cancelled()?;
    let tmp_name = format!(
        ".{}.pdftrans.{}.tmp",
        dst.file_name().and_then(|s| s.to_str()).unwrap_or("asset"),
        std::process::id()
    );
    let tmp_path = dst.with_file_name(tmp_name);

    let copy_res: Result<()> = (|| {
        let mut out = File::create(&tmp_path)
            .with_context(|| format!("Failed to create temp file {}", tmp_path.display()))?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            signal::check_cancelled()?;
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
        }
        out.flush()?;
        Ok(())
    })();

    if let Err(e) = copy_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    fs::rename(&tmp_path, dst).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!("Failed to move {} -> {}", tmp_path.display(), dst.display())
    })?;
    Ok(())
}

fn download_to_file_atomic(http: &ureq::Agent, url: &str, dst: &Path) -> Result<()> {
    signal::check_cancelled()?;
    let resp = http
        .get(url)
        .call()
        .with_context(|| format!("Failed to download {url}"))?;
    let mut reader = resp.into_reader();
    write_reader_atomic(&mut reader, dst)
}

/// Parses 1-based page ranges like "1-5,39,59-68" into sorted, deduplicated 0-based indices.
fn parse_page_ranges(spec: &str, total_pages: usize) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let start: usize = a.trim().parse().context("Invalid start page")?;
            let end: usize = b.trim().parse().context("Invalid end page")?;
            if start == 0 || end < start {
                return Err(anyhow!("Invalid page range: {p}"));
            }
            if start > total_pages {
                return Err(anyhow!(
                    "Page range {p} starts beyond document length ({total_pages} pages)"
                ));
            }
            for pg in start..=end.min(total_pages) {
                out.push(pg - 1);
            }
        } else {
            let pg: usize = p.parse().context("Invalid page number")?;
            if pg == 0 || pg > total_pages {
                return Err(anyhow!("Page {pg} out of bounds (1..={total_pages})"));
            }
            out.push(pg - 1);
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::parse_page_ranges;

    #[test]
    fn parse_page_ranges_valid_and_invalid() {
        assert_eq!(parse_page_ranges("1,3-5,4", 10).unwrap(), vec![0, 2, 3, 4]);
        assert_eq!(parse_page_ranges("8-15", 10).unwrap(), vec![7, 8, 9]);
        assert!(parse_page_ranges("0", 10).is_err());
        assert!(parse_page_ranges("5-3", 10).is_err());
        assert!(parse_page_ranges("11", 10).is_err());
        assert!(parse_page_ranges("50-60", 10).is_err());
    }
}
