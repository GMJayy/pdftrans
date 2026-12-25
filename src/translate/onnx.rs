use crate::pdf::layout_ai::shared_ort_env;
use crate::signal::check_cancelled;
use crate::translate::Translator;
use anyhow::{anyhow, Result};
use ndarray::{Array2, Array3, Array4};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, TensorRef};
use serde::Deserialize;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use tokenizers::Tokenizer;

const NUM_DECODER_LAYERS: usize = 6;

#[derive(Debug, Deserialize)]
struct ModelConfig {
    decoder_start_token_id: i64,
    eos_token_id: i64,
    pad_token_id: Option<i64>,
    decoder_layers: Option<usize>,
    model_type: Option<String>,
}

/// Optional `engine.toml` manifest inside a model directory for custom offline ONNX engines
/// (e.g. NLLB / M2M100 models that require `src_lang_token_id` and `forced_bos_token_id`).
#[derive(Debug, Deserialize, Default)]
struct EngineManifest {
    src_lang_token: Option<String>,
    tgt_lang_token: Option<String>,
    src_lang_token_id: Option<i64>,
    forced_bos_token_id: Option<i64>,
    max_new_tokens: Option<usize>,
}

struct WorkerSessions {
    encoder: Session,
    decoder_init: Session,
    decoder_past: Option<Session>,
}

struct KvNames {
    past_dec_k: Vec<String>,
    past_dec_v: Vec<String>,
    past_enc_k: Vec<String>,
    past_enc_v: Vec<String>,
    pres_dec_k: Vec<String>,
    pres_dec_v: Vec<String>,
    pres_enc_k: Vec<String>,
    pres_enc_v: Vec<String>,
}

impl KvNames {
    fn new(num_layers: usize) -> Self {
        Self {
            past_dec_k: (0..num_layers)
                .map(|i| format!("past_key_values.{i}.decoder.key"))
                .collect(),
            past_dec_v: (0..num_layers)
                .map(|i| format!("past_key_values.{i}.decoder.value"))
                .collect(),
            past_enc_k: (0..num_layers)
                .map(|i| format!("past_key_values.{i}.encoder.key"))
                .collect(),
            past_enc_v: (0..num_layers)
                .map(|i| format!("past_key_values.{i}.encoder.value"))
                .collect(),
            pres_dec_k: (0..num_layers)
                .map(|i| format!("present.{i}.decoder.key"))
                .collect(),
            pres_dec_v: (0..num_layers)
                .map(|i| format!("present.{i}.decoder.value"))
                .collect(),
            pres_enc_k: (0..num_layers)
                .map(|i| format!("present.{i}.encoder.key"))
                .collect(),
            pres_enc_v: (0..num_layers)
                .map(|i| format!("present.{i}.encoder.value"))
                .collect(),
        }
    }
}

pub struct OnnxMarianTranslator {
    model_name: String,
    _env: Arc<Environment>,
    tokenizer: Tokenizer,
    workers: Vec<Mutex<WorkerSessions>>,
    next_worker: AtomicUsize,
    decoder_start_token_id: i64,
    eos_token_id: i64,
    pad_token_id: i64,
    src_lang_token_id: Option<i64>,
    forced_bos_token_id: Option<i64>,
    num_layers: usize,
    kv_names: KvNames,
    max_new_tokens: usize,
}

impl OnnxMarianTranslator {
    pub fn load(
        model_name: &str,
        model_dir: &Path,
        ort_lib_path: &Path,
        total_threads: usize,
    ) -> Result<Self> {
        let env = shared_ort_env(ort_lib_path)?;

        let cfg_path = model_dir.join("config.json");
        let tok_path = model_dir.join("tokenizer.json");
        let enc_path = model_dir.join("encoder_model_quantized.onnx");
        let dec_path = model_dir.join("decoder_model_quantized.onnx");
        let dec_past_path = model_dir.join("decoder_with_past_model_quantized.onnx");

        for p in [&cfg_path, &tok_path, &enc_path, &dec_path] {
            if !p.exists() {
                return Err(anyhow!(
                    "Missing model file {}. Run `pdftrans setup` to download opus-mt-en-id.",
                    p.display()
                ));
            }
        }

        let cfg_raw = fs::read_to_string(&cfg_path)?;
        let cfg: ModelConfig = serde_json::from_str(&cfg_raw)?;
        let num_layers = cfg.decoder_layers.unwrap_or(NUM_DECODER_LAYERS).clamp(1, 32);

        let tok_raw = fs::read_to_string(&tok_path)?;
        let mut tok_json: serde_json::Value = serde_json::from_str(&tok_raw)?;
        if let Some(norm) = tok_json.get("normalizer") {
            if norm.get("type").and_then(|v| v.as_str()) == Some("Precompiled")
                && norm
                    .get("precompiled_charsmap")
                    .map(|v| v.is_null())
                    .unwrap_or(false)
            {
                tok_json["normalizer"] = serde_json::Value::Null;
            }
        }
        let tok_bytes = serde_json::to_vec(&tok_json)?;
        let tokenizer = Tokenizer::from_bytes(&tok_bytes)
            .map_err(|e| anyhow!("Failed to load tokenizer {}: {e}", tok_path.display()))?;

        // Load optional engine.toml manifest (or auto-detect NLLB/M2M100 language tokens)
        let manifest_path = model_dir.join("engine.toml");
        let manifest: EngineManifest = if manifest_path.exists() {
            let raw = fs::read_to_string(&manifest_path)?;
            toml::from_str(&raw)
                .map_err(|e| anyhow!("Invalid engine.toml in {}: {e}", manifest_path.display()))?
        } else {
            EngineManifest::default()
        };

        let is_m2m = cfg.model_type.as_deref() == Some("m2m_100");
        let src_lang_token_id = manifest
            .src_lang_token_id
            .or_else(|| {
                manifest
                    .src_lang_token
                    .as_deref()
                    .and_then(|t| tokenizer.token_to_id(t).map(|id| id as i64))
            })
            .or_else(|| {
                if is_m2m {
                    tokenizer.token_to_id("eng_Latn").map(|id| id as i64)
                } else {
                    None
                }
            });
        let forced_bos_token_id = manifest
            .forced_bos_token_id
            .or_else(|| {
                manifest
                    .tgt_lang_token
                    .as_deref()
                    .and_then(|t| tokenizer.token_to_id(t).map(|id| id as i64))
            })
            .or_else(|| {
                if is_m2m {
                    tokenizer.token_to_id("ind_Latn").map(|id| id as i64)
                } else {
                    None
                }
            });

        // Cap worker instances at 2 for deeper 12-layer models (e.g. NLLB 442M/600M) to keep RAM lean
        let max_workers = if num_layers >= 10 { 2 } else { 4 };
        let num_workers = total_threads.clamp(1, max_workers);
        let threads_per_worker = (total_threads / num_workers).max(1);
        let has_kv_cache = dec_past_path.exists();

        let mut workers = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let encoder = Session::builder(&env)
                .map_err(|e| anyhow!("Session builder error: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("Opt level error: {e}"))?
                .with_intra_threads(threads_per_worker)
                .map_err(|e| anyhow!("Thread config error: {e}"))?
                .commit_from_file(&enc_path)
                .map_err(|e| anyhow!("Failed to load encoder {}: {e}", enc_path.display()))?;

            let decoder_init = Session::builder(&env)
                .map_err(|e| anyhow!("Session builder error: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("Opt level error: {e}"))?
                .with_intra_threads(threads_per_worker)
                .map_err(|e| anyhow!("Thread config error: {e}"))?
                .commit_from_file(&dec_path)
                .map_err(|e| anyhow!("Failed to load decoder {}: {e}", dec_path.display()))?;

            let decoder_past = if has_kv_cache {
                Some(
                    Session::builder(&env)
                        .map_err(|e| anyhow!("Session builder error: {e}"))?
                        .with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow!("Opt level error: {e}"))?
                        .with_intra_threads(threads_per_worker)
                        .map_err(|e| anyhow!("Thread config error: {e}"))?
                        .commit_from_file(&dec_past_path)
                        .map_err(|e| {
                            anyhow!("Failed to load KV decoder {}: {e}", dec_past_path.display())
                        })?,
                )
            } else {
                None
            };

            workers.push(Mutex::new(WorkerSessions {
                encoder,
                decoder_init,
                decoder_past,
            }));
        }

        Ok(Self {
            model_name: model_name.to_string(),
            _env: env,
            tokenizer,
            workers,
            next_worker: AtomicUsize::new(0),
            decoder_start_token_id: cfg.decoder_start_token_id,
            eos_token_id: cfg.eos_token_id,
            pad_token_id: cfg.pad_token_id.unwrap_or(cfg.decoder_start_token_id),
            src_lang_token_id,
            forced_bos_token_id,
            num_layers,
            kv_names: KvNames::new(num_layers),
            max_new_tokens: manifest.max_new_tokens.unwrap_or(384).clamp(32, 1024),
        })
    }

    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    pub fn has_kv_cache(&self) -> bool {
        self.workers
            .first()
            .and_then(|w| w.lock().ok().map(|g| g.decoder_past.is_some()))
            .unwrap_or(false)
    }

    /// Acquires an idle worker immediately via `try_lock()` to prevent head-of-line blocking,
    /// falling back to round-robin blocking lock only when all workers are busy.
    fn acquire_worker(&self) -> Result<MutexGuard<'_, WorkerSessions>> {
        let n = self.workers.len();
        if n == 0 {
            return Err(anyhow!("No ONNX worker sessions initialized"));
        }
        let start = self.next_worker.fetch_add(1, Ordering::Relaxed) % n;
        for offset in 0..n {
            if let Ok(guard) = self.workers[(start + offset) % n].try_lock() {
                return Ok(guard);
            }
        }
        self.workers[start]
            .lock()
            .map_err(|_| anyhow!("ONNX worker mutex poisoned"))
    }

    /// Picks next token with period-1 AND period-2/3 n-gram repetition suppression so
    /// MarianMT cannot get trapped in oscillating token loops.
    #[inline]
    fn pick_next_token(&self, logits_slice: &[f32], generated: &[u32]) -> i64 {
        let mut best_id: i64 = self.eos_token_id;
        let mut best_score = f32::NEG_INFINITY;
        let gl = generated.len();

        // Period-1 guard (A A -> penalize A)
        let repeat1 = if gl >= 2 && generated[gl - 1] == generated[gl - 2] {
            Some(generated[gl - 1] as i64)
        } else {
            None
        };
        // Period-2 guard (A B A -> penalize B)
        let repeat2 = if gl >= 3 && generated[gl - 1] == generated[gl - 3] {
            Some(generated[gl - 2] as i64)
        } else {
            None
        };
        // Period-3 guard (A B C A B -> penalize C)
        let repeat3 = if gl >= 5
            && generated[gl - 1] == generated[gl - 4]
            && generated[gl - 2] == generated[gl - 5]
        {
            Some(generated[gl - 3] as i64)
        } else {
            None
        };

        for (v, &raw_score) in logits_slice.iter().enumerate() {
            if !raw_score.is_finite() {
                continue;
            }
            let vid = v as i64;
            if vid == self.pad_token_id
                || (vid == self.decoder_start_token_id
                    && self.decoder_start_token_id != self.eos_token_id)
            {
                continue;
            }
            let mut score = raw_score;
            if Some(vid) == repeat1 {
                score -= 6.0;
            } else if Some(vid) == repeat2 || Some(vid) == repeat3 {
                score -= 4.5;
            }
            if score > best_score {
                best_score = score;
                best_id = vid;
            }
        }
        best_id
    }
}

fn extract_array4(val: &DynValue) -> Result<Array4<f32>> {
    let view = val
        .try_extract_array::<f32>()
        .map_err(|e| anyhow!("Failed to extract KV tensor: {e}"))?;
    let s = view.shape();
    if s.len() != 4 {
        return Err(anyhow!("Unexpected KV tensor rank {} (expected 4)", s.len()));
    }
    if let Some(slice) = view.as_slice() {
        Ok(Array4::from_shape_vec((s[0], s[1], s[2], s[3]), slice.to_vec())?)
    } else {
        Ok(Array4::from_shape_vec(
            (s[0], s[1], s[2], s[3]),
            view.iter().copied().collect(),
        )?)
    }
}

impl Translator for OnnxMarianTranslator {
    fn model_id(&self) -> &str {
        &self.model_name
    }

    fn translate_sentence(&self, text: &str) -> Result<String> {
        check_cancelled()?;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }

        let encoding = self
            .tokenizer
            .encode(trimmed, true)
            .map_err(|e| anyhow!("Tokenizer encode error: {e}"))?;

        let mut input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        if input_ids.is_empty() {
            return Ok(String::new());
        }
        if let Some(src_id) = self.src_lang_token_id {
            if input_ids.first() != Some(&src_id) {
                input_ids.insert(0, src_id);
            }
            if input_ids.last() != Some(&self.eos_token_id) {
                input_ids.push(self.eos_token_id);
            }
        }
        if input_ids.len() > 480 {
            input_ids.truncate(479);
            input_ids.push(self.eos_token_id);
        }
        let seq_len = input_ids.len();
        let attention_mask = vec![1i64; seq_len];
        let enc_ids_arr = Array2::from_shape_vec((1, seq_len), input_ids)?;
        let enc_mask_arr = Array2::from_shape_vec((1, seq_len), attention_mask)?;

        let mut worker = self.acquire_worker()?;
        check_cancelled()?;

        // 2. Run Encoder
        let hidden_states: Array3<f32> = {
            let t_ids = TensorRef::from_array_view(enc_ids_arr.view())
                .map_err(|e| anyhow!("Tensor view error: {e}"))?;
            let t_mask = TensorRef::from_array_view(enc_mask_arr.view())
                .map_err(|e| anyhow!("Tensor view error: {e}"))?;
            let outputs = worker
                .encoder
                .run(ort::inputs![
                    "input_ids" => t_ids,
                    "attention_mask" => t_mask,
                ])
                .map_err(|e| anyhow!("Encoder error: {e}"))?;
            if outputs.len() == 0 {
                return Err(anyhow!("Encoder returned empty outputs"));
            }
            let view = outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| anyhow!("Extract encoder output error: {e}"))?;
            let shape = view.shape();
            if shape.len() != 3 {
                return Err(anyhow!(
                    "Unexpected encoder output rank {} (expected 3)",
                    shape.len()
                ));
            }
            if let Some(slice) = view.as_slice() {
                Array3::from_shape_vec((shape[0], shape[1], shape[2]), slice.to_vec())?
            } else {
                Array3::from_shape_vec(
                    (shape[0], shape[1], shape[2]),
                    view.iter().copied().collect(),
                )?
            }
        };

        let max_steps = (seq_len * 2 + 20).min(self.max_new_tokens);
        let mut generated: Vec<u32> = Vec::new();

        if worker.decoder_past.is_some() {
            // === ZERO-COPY O(N) KV-CACHE DECODING ===
            let init_tokens = match self.forced_bos_token_id {
                Some(bos) => vec![self.decoder_start_token_id, bos],
                None => vec![self.decoder_start_token_id],
            };
            let dec0 = Array2::from_shape_vec((1, init_tokens.len()), init_tokens)?;
            let t_dec0 = TensorRef::from_array_view(dec0.view())
                .map_err(|e| anyhow!("Tensor view error: {e}"))?;
            let t_mask = TensorRef::from_array_view(enc_mask_arr.view())
                .map_err(|e| anyhow!("Tensor view error: {e}"))?;
            let t_hidden = TensorRef::from_array_view(hidden_states.view())
                .map_err(|e| anyhow!("Tensor view error: {e}"))?;

            let out0 = worker
                .decoder_init
                .run(ort::inputs![
                    "input_ids" => t_dec0,
                    "encoder_attention_mask" => t_mask,
                    "encoder_hidden_states" => t_hidden,
                ])
                .map_err(|e| anyhow!("Decoder init error: {e}"))?;

            let first_token = {
                let logits_val = out0
                    .get("logits")
                    .ok_or_else(|| anyhow!("Decoder init missing 'logits' output"))?;
                let logits = logits_val
                    .try_extract_array::<f32>()
                    .map_err(|e| anyhow!("Logits extract error: {e}"))?;
                let shape = logits.shape();
                if shape.len() != 3 || shape[1] == 0 || shape[2] == 0 {
                    return Err(anyhow!("Unexpected decoder_init logits shape: {shape:?}"));
                }
                let vocab = shape[2];
                let last_pos = shape[1] - 1;
                if let Some(slice) = logits.as_slice() {
                    let start = last_pos * vocab;
                    self.pick_next_token(&slice[start..start + vocab], &generated)
                } else {
                    let row: Vec<f32> = (0..vocab).map(|v| logits[[0, last_pos, v]]).collect();
                    self.pick_next_token(&row, &generated)
                }
            };

            if first_token != self.eos_token_id {
                generated.push(first_token as u32);

                let mut dec_k: Vec<Array4<f32>> = Vec::with_capacity(self.num_layers);
                let mut dec_v: Vec<Array4<f32>> = Vec::with_capacity(self.num_layers);
                let mut enc_k: Vec<Array4<f32>> = Vec::with_capacity(self.num_layers);
                let mut enc_v: Vec<Array4<f32>> = Vec::with_capacity(self.num_layers);

                for i in 0..self.num_layers {
                    let dk = out0
                        .get(self.kv_names.pres_dec_k[i].as_str())
                        .ok_or_else(|| anyhow!("Missing {}", self.kv_names.pres_dec_k[i]))?;
                    let dv = out0
                        .get(self.kv_names.pres_dec_v[i].as_str())
                        .ok_or_else(|| anyhow!("Missing {}", self.kv_names.pres_dec_v[i]))?;
                    let ek = out0
                        .get(self.kv_names.pres_enc_k[i].as_str())
                        .ok_or_else(|| anyhow!("Missing {}", self.kv_names.pres_enc_k[i]))?;
                    let ev = out0
                        .get(self.kv_names.pres_enc_v[i].as_str())
                        .ok_or_else(|| anyhow!("Missing {}", self.kv_names.pres_enc_v[i]))?;
                    dec_k.push(extract_array4(dk)?);
                    dec_v.push(extract_array4(dv)?);
                    enc_k.push(extract_array4(ek)?);
                    enc_v.push(extract_array4(ev)?);
                }
                drop(out0);

                let Some(dec_past) = worker.decoder_past.as_mut() else {
                    return Err(anyhow!("KV decoder missing"));
                };
                let mut cur_tok = first_token;
                let mut arr_id = Array2::<i64>::zeros((1, 1));

                for _step in 1..max_steps {
                    check_cancelled()?;
                    arr_id[[0, 0]] = cur_tok;

                    let mut feed: Vec<(&str, SessionInputValue<'_>)> =
                        Vec::with_capacity(2 + self.num_layers * 4);
                    feed.push((
                        "input_ids",
                        TensorRef::from_array_view(arr_id.view())
                            .map_err(|e| anyhow!("Tensor view error: {e}"))?
                            .into(),
                    ));
                    feed.push((
                        "encoder_attention_mask",
                        TensorRef::from_array_view(enc_mask_arr.view())
                            .map_err(|e| anyhow!("Tensor view error: {e}"))?
                            .into(),
                    ));

                    for i in 0..self.num_layers {
                        feed.push((
                            self.kv_names.past_dec_k[i].as_str(),
                            TensorRef::from_array_view(dec_k[i].view())
                                .map_err(|e| anyhow!("KV view error: {e}"))?
                                .into(),
                        ));
                        feed.push((
                            self.kv_names.past_dec_v[i].as_str(),
                            TensorRef::from_array_view(dec_v[i].view())
                                .map_err(|e| anyhow!("KV view error: {e}"))?
                                .into(),
                        ));
                        feed.push((
                            self.kv_names.past_enc_k[i].as_str(),
                            TensorRef::from_array_view(enc_k[i].view())
                                .map_err(|e| anyhow!("KV view error: {e}"))?
                                .into(),
                        ));
                        feed.push((
                            self.kv_names.past_enc_v[i].as_str(),
                            TensorRef::from_array_view(enc_v[i].view())
                                .map_err(|e| anyhow!("KV view error: {e}"))?
                                .into(),
                        ));
                    }

                    let out = dec_past
                        .run(feed)
                        .map_err(|e| anyhow!("Decoder KV step error: {e}"))?;

                    let next_tok = {
                        let logits_val = out
                            .get("logits")
                            .ok_or_else(|| anyhow!("KV decoder missing 'logits' output"))?;
                        let logits = logits_val
                            .try_extract_array::<f32>()
                            .map_err(|e| anyhow!("Logits extract error: {e}"))?;
                        let shape = logits.shape();
                        if shape.len() != 3 || shape[1] == 0 || shape[2] == 0 {
                            return Err(anyhow!("Unexpected KV decoder logits shape: {shape:?}"));
                        }
                        let vocab = shape[2];
                        let last_pos = shape[1] - 1;
                        if let Some(slice) = logits.as_slice() {
                            let start = last_pos * vocab;
                            self.pick_next_token(&slice[start..start + vocab], &generated)
                        } else {
                            let row: Vec<f32> =
                                (0..vocab).map(|v| logits[[0, last_pos, v]]).collect();
                            self.pick_next_token(&row, &generated)
                        }
                    };

                    if next_tok == self.eos_token_id {
                        break;
                    }

                    for i in 0..self.num_layers {
                        let dk = out
                            .get(self.kv_names.pres_dec_k[i].as_str())
                            .ok_or_else(|| anyhow!("Missing {}", self.kv_names.pres_dec_k[i]))?;
                        let dv = out
                            .get(self.kv_names.pres_dec_v[i].as_str())
                            .ok_or_else(|| anyhow!("Missing {}", self.kv_names.pres_dec_v[i]))?;
                        dec_k[i] = extract_array4(dk)?;
                        dec_v[i] = extract_array4(dv)?;
                    }

                    generated.push(next_tok as u32);
                    cur_tok = next_tok;
                }
            }
        } else {
            // Fallback O(N^2) decoding when decoder_with_past_model_quantized.onnx is absent
            let mut decoder_ids: Vec<i64> = match self.forced_bos_token_id {
                Some(bos) => vec![self.decoder_start_token_id, bos],
                None => vec![self.decoder_start_token_id],
            };
            for _step in 0..max_steps {
                check_cancelled()?;
                let dec_len = decoder_ids.len();
                let dec_arr = Array2::from_shape_vec((1, dec_len), decoder_ids.clone())?;
                let t_dec = TensorRef::from_array_view(dec_arr.view())
                    .map_err(|e| anyhow!("Tensor view error: {e}"))?;
                let t_mask = TensorRef::from_array_view(enc_mask_arr.view())
                    .map_err(|e| anyhow!("Tensor view error: {e}"))?;
                let t_hidden = TensorRef::from_array_view(hidden_states.view())
                    .map_err(|e| anyhow!("Tensor view error: {e}"))?;

                let outputs = worker
                    .decoder_init
                    .run(ort::inputs![
                        "input_ids" => t_dec,
                        "encoder_attention_mask" => t_mask,
                        "encoder_hidden_states" => t_hidden,
                    ])
                    .map_err(|e| anyhow!("Decoder error: {e}"))?;

                if outputs.len() == 0 {
                    return Err(anyhow!("Decoder returned empty outputs"));
                }
                let logits = outputs[0]
                    .try_extract_array::<f32>()
                    .map_err(|e| anyhow!("Extract logits error: {e}"))?;
                if logits.shape().len() != 3 || logits.shape()[1] < dec_len {
                    return Err(anyhow!("Unexpected decoder logits shape {:?}", logits.shape()));
                }
                let vocab_size = logits.shape()[2];
                let last_t = dec_len - 1;
                let mut slice = Vec::with_capacity(vocab_size);
                for v in 0..vocab_size {
                    slice.push(logits[[0, last_t, v]]);
                }
                let best_id = self.pick_next_token(&slice, &generated);
                if best_id == self.eos_token_id {
                    break;
                }
                decoder_ids.push(best_id);
                generated.push(best_id as u32);
            }
        }

        let decoded = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("Tokenizer decode error: {e}"))?;

        Ok(decoded.trim().to_string())
    }
}
