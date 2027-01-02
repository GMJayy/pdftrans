pub mod cloud;
pub mod llm;
pub mod mock;
pub mod onnx;

use crate::cache::TranslationCache;
use crate::config::Glossary;
use crate::signal::check_cancelled;
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use anyhow::{anyhow, Result};
use regex::{Captures, Regex};
use std::collections::HashSet;
use std::sync::OnceLock;

pub trait Translator: Send + Sync {
    fn model_id(&self) -> &str;
    fn translate_sentence(&self, text: &str) -> Result<String>;
    /// Cloud NMT and LLM engines translate full paragraphs more accurately and with fewer HTTP calls.
    fn prefers_paragraph_mode(&self) -> bool {
        false
    }
    /// LLM engines produce more natural output when glossary terms are passed as prompt hints
    /// instead of opaque `GLS{n}Q` placeholder tokens.
    fn prefers_prompt_glossary(&self) -> bool {
        false
    }
    /// Maximum number of blocks this engine can translate in a single batched call.
    fn max_batch_items(&self) -> usize {
        1
    }
    /// Approximate character budget per batched request (0 disables multi-block batching).
    fn max_batch_chars(&self) -> usize {
        0
    }
    /// Translates multiple independent blocks in a single call.
    /// Engines that do not override this fall back sequentially to `translate_sentence`.
    fn translate_batch(&self, items: &[&str]) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            check_cancelled()?;
            out.push(self.translate_sentence(item)?);
        }
        Ok(out)
    }
    /// Translates a single block with optional matched glossary prompt hints (used by LLMs).
    fn translate_sentence_with_glossary(
        &self,
        text: &str,
        _glossary_hint: Option<&str>,
    ) -> Result<String> {
        self.translate_sentence(text)
    }
    /// Translates multiple blocks with optional matched glossary prompt hints (used by LLMs).
    fn translate_batch_with_glossary(
        &self,
        items: &[&str],
        _glossary_hint: Option<&str>,
    ) -> Result<Vec<String>> {
        self.translate_batch(items)
    }
}

/// Pre-compiled O(N) Aho-Corasick automaton for fast technical glossary masking.
pub struct CompiledGlossary {
    ac: Option<AhoCorasick>,
    replacements: Vec<(String, String, bool)>, // (src, dst, require_exact_case)
    sig: String,
}

impl CompiledGlossary {
    pub fn compile(glossary: &Glossary) -> Self {
        let sig = glossary.signature();
        if glossary.terms.is_empty() {
            return Self {
                ac: None,
                replacements: Vec::new(),
                sig,
            };
        }
        let mut entries: Vec<(String, String, bool)> = glossary
            .terms
            .iter()
            .filter(|(k, _)| k.len() >= 2)
            .map(|(k, v)| {
                // Require exact-case match for ALL-UPPERCASE acronyms/HTTP verbs (e.g. GET, POST,
                // PUT, DELETE, OPTIONS, HEAD, IP, DNS, API, REST, PATCH) so ordinary lowercase
                // English words ("get", "post", "put", "delete", "options", "head", "rest") are
                // never falsely masked.
                let exact_case = k.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
                (k.clone(), v.clone(), exact_case)
            })
            .collect();
        entries.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let patterns: Vec<&str> = entries.iter().map(|(k, _, _)| k.as_str()).collect();
        let ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .ascii_case_insensitive(true)
            .build(&patterns)
            .ok();

        Self {
            ac,
            replacements: entries,
            sig,
        }
    }

    pub fn term_count(&self) -> usize {
        self.replacements.len()
    }

    pub fn signature(&self) -> &str {
        &self.sig
    }

    pub fn mask(&self, text: &str) -> (String, Vec<String>) {
        let Some(ref ac) = self.ac else {
            return (text.to_string(), Vec::new());
        };

        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len() + 32);
        let mut tokens: Vec<String> = Vec::new();
        let mut last_end = 0usize;

        for mat in ac.find_iter(text) {
            let start = mat.start();
            let end = mat.end();

            // Strict word boundaries so "IP" doesn't match inside "script" or "zip"
            let left_ok = start == 0 || !is_word_byte(bytes[start - 1]);
            let right_ok = end == bytes.len() || !is_word_byte(bytes[end]);
            if !left_ok || !right_ok {
                continue;
            }

            let (ref src, ref dst, exact_case) = self.replacements[mat.pattern().as_usize()];
            if exact_case && &text[start..end] != src.as_str() {
                continue;
            }

            out.push_str(&text[last_end..start]);
            let idx = tokens.len();
            let restore_val = if src.eq_ignore_ascii_case(dst) {
                text[start..end].to_string()
            } else {
                dst.clone()
            };
            tokens.push(restore_val);
            out.push_str(&format!("GLS{idx}Q"));
            last_end = end;
        }

        if tokens.is_empty() {
            return (text.to_string(), Vec::new());
        }
        out.push_str(&text[last_end..]);
        (out, tokens)
    }

    /// Scans `texts` in O(N) and returns a compact newline-separated list of ONLY the glossary
    /// terms that actually appear in this block/batch, for LLM prompt hints.
    pub fn extract_prompt_hints(&self, texts: &[&str]) -> Option<String> {
        let ac = self.ac.as_ref()?;
        let mut seen: HashSet<usize> = HashSet::new();
        let mut lines: Vec<String> = Vec::new();

        for &text in texts {
            let bytes = text.as_bytes();
            for mat in ac.find_iter(text) {
                let start = mat.start();
                let end = mat.end();
                let left_ok = start == 0 || !is_word_byte(bytes[start - 1]);
                let right_ok = end == bytes.len() || !is_word_byte(bytes[end]);
                if !left_ok || !right_ok {
                    continue;
                }
                let pat_idx = mat.pattern().as_usize();
                let (ref src, ref dst, exact_case) = self.replacements[pat_idx];
                if exact_case && &text[start..end] != src.as_str() {
                    continue;
                }
                if seen.insert(pat_idx) {
                    if src.eq_ignore_ascii_case(dst) {
                        lines.push(format!("- {src} (keep verbatim)"));
                    } else {
                        lines.push(format!("- {src} -> {dst}"));
                    }
                    if lines.len() >= 40 {
                        return Some(lines.join("\n"));
                    }
                }
            }
        }

        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn sentence_split_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Non-backtracking linear-time sentence boundary matcher
    RE.get_or_init(|| Regex::new(r#"[.!?]["'\)\]]?\s+"#).unwrap())
}

fn unmask_gls_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Matches GLS0Q, gls0q, GLS 0Q, or GLS0 (if NMT dropped trailing Q) in a single O(N) pass
    RE.get_or_init(|| Regex::new(r"(?i)\bGLS\s*(\d+)(?:\s*Q)?\b").unwrap())
}

fn zxc_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bZXC\s*(\d+)\b").unwrap())
}

fn placeholder_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(?:ZXC\d+|GLS\d+Q)\b").unwrap())
}

/// Verifies that every `ZXC{n}` and `GLS{n}Q` placeholder token present in `source`
/// survived translation intact in `translated`, preventing corrupted outputs from being cached.
pub fn placeholders_intact(source: &str, translated: &str) -> bool {
    if source.contains("ZXC") {
        let expected_zxc: HashSet<&str> = zxc_token_regex()
            .captures_iter(source)
            .filter_map(|c| c.get(1).map(|m| m.as_str()))
            .collect();
        if !expected_zxc.is_empty() {
            let found_zxc: HashSet<&str> = zxc_token_regex()
                .captures_iter(translated)
                .filter_map(|c| c.get(1).map(|m| m.as_str()))
                .collect();
            if !expected_zxc.is_subset(&found_zxc) {
                return false;
            }
        }
    }

    if source.contains("GLS") {
        let expected_gls: HashSet<&str> = unmask_gls_regex()
            .captures_iter(source)
            .filter_map(|c| c.get(1).map(|m| m.as_str()))
            .collect();
        if !expected_gls.is_empty() {
            let found_gls: HashSet<&str> = unmask_gls_regex()
                .captures_iter(translated)
                .filter_map(|c| c.get(1).map(|m| m.as_str()))
                .collect();
            if !expected_gls.is_subset(&found_gls) {
                return false;
            }
        }
    }

    true
}

/// Checks if a text block is an ALL-CAPS heading while ignoring `ZXC{n}` / `GLS{n}Q` placeholders
/// so short sentences containing uppercase placeholders are never falsely treated as ALL-CAPS.
fn is_all_caps_heading(text: &str) -> bool {
    let stripped = placeholder_token_regex().replace_all(text, "");
    let mut total_alpha = 0usize;
    let mut upper_alpha = 0usize;
    for c in stripped.chars() {
        if c.is_alphabetic() {
            total_alpha += 1;
            if c.is_uppercase() {
                upper_alpha += 1;
            }
        }
    }
    total_alpha >= 4 && upper_alpha * 10 >= total_alpha * 9
}

/// Converts an ALL-CAPS heading to sentence-case for NMT while keeping `ZXC{n}` and `GLS{n}Q`
/// placeholder tokens verbatim in uppercase.
fn lowercase_preserving_placeholders(text: &str) -> String {
    let re = placeholder_token_regex();
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for m in re.find_iter(text) {
        out.push_str(&text[last..m.start()].to_lowercase());
        out.push_str(m.as_str());
        last = m.end();
    }
    out.push_str(&text[last..].to_lowercase());

    // Capitalize the first alphabetic character (Unicode-safe) if it is not inside a placeholder
    let mut chars = out.chars();
    if let Some(first) = chars.next() {
        let mut cap = String::with_capacity(out.len());
        for c in first.to_uppercase() {
            cap.push(c);
        }
        cap.push_str(chars.as_str());
        cap
    } else {
        out
    }
}

/// Normalizes typographic punctuation so cache keys and NMT tokenization stay 100% consistent.
pub fn normalize_input_text(text: &str) -> String {
    text.replace('\u{2019}', "'")
        .replace('\u{2018}', "'")
        .replace('\u{201c}', "\"")
        .replace('\u{201d}', "\"")
        .replace('\u{2026}', "...")
        .replace('\u{00a0}', " ")
        .replace('\u{fb00}', "ff")
        .replace('\u{fb01}', "fi")
        .replace('\u{fb02}', "fl")
        .replace('\u{fb03}', "ffi")
        .replace('\u{fb04}', "ffl")
}

/// Splits a paragraph into manageable sentences so NMT stays fast and accurate.
pub fn split_sentences(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.len() <= 220 || !trimmed.bytes().any(|b| matches!(b, b'.' | b'!' | b'?')) {
        return vec![trimmed.to_string()];
    }

    let re = sentence_split_regex();
    let mut sentences = Vec::new();
    let mut start = 0usize;

    for m in re.find_iter(trimmed) {
        let end = m.end();
        let seg = trimmed[start..end].trim();
        let lower = seg.to_lowercase();
        let is_abbrev = lower.ends_with("e.g.")
            || lower.ends_with("i.e.")
            || lower.ends_with("vs.")
            || lower.ends_with("fig.")
            || lower.ends_with("ch.")
            || lower.ends_with("etc.")
            || lower.ends_with("dr.")
            || lower.ends_with("mr.")
            || lower.ends_with("ms.")
            || lower.ends_with("no.");
        if !is_abbrev && seg.len() >= 18 {
            sentences.push(seg.to_string());
            start = end;
        }
    }
    let tail = trimmed[start..].trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }

    if sentences.is_empty() {
        vec![trimmed.to_string()]
    } else {
        sentences
    }
}

/// Translates a masked block with SQLite caching (using normalized key + glossary signature)
/// and O(N) Aho-Corasick glossary preservation.
fn split_leading_bullet(s: &str) -> (&str, &str) {
    for prefix in ["• ", "▪ ", "▸ ", "○ ", "◆ ", "❖ "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return (prefix, rest);
        }
    }
    ("", s)
}

struct PreparedBlock {
    norm: String,
    bullet_prefix: String,
    is_all_caps: bool,
    glossary_tokens: Vec<String>,
    prepped: String,
}

fn prepare_block_from_norm(
    norm: String,
    glossary: &CompiledGlossary,
    use_gls_masking: bool,
) -> PreparedBlock {
    // Strip leading bullet marker before NMT so engines never drop or corrupt it
    let (bullet_prefix, body_norm) = split_leading_bullet(&norm);
    let bullet_prefix = bullet_prefix.to_string();

    // Detect ALL-CAPS headings before glossary masking (ignoring ZXC placeholders),
    // then mask glossary terms on the original casing for NMT engines so exact-case acronyms
    // (HTTP, GET, XSS) still match before lowercasing non-placeholder text.
    let is_all_caps = is_all_caps_heading(body_norm);
    let (masked_raw, glossary_tokens) = if use_gls_masking {
        glossary.mask(body_norm)
    } else {
        (body_norm.to_string(), Vec::new())
    };
    let prepped = if is_all_caps {
        lowercase_preserving_placeholders(&masked_raw)
    } else {
        masked_raw
    };

    PreparedBlock {
        norm,
        bullet_prefix,
        is_all_caps,
        glossary_tokens,
        prepped,
    }
}

fn finalize_block(raw_translated: &str, prep: &PreparedBlock) -> String {
    let mut joined = raw_translated.trim().to_string();
    if prep.is_all_caps {
        joined = joined.to_uppercase();
    }
    let mut restored = unmask_glossary_terms(&joined, &prep.glossary_tokens);
    if !prep.bullet_prefix.is_empty() {
        restored = format!("{}{restored}", prep.bullet_prefix);
    }
    restored
}

/// Returns `(finalized_text, placeholders_ok)`. Callers only persist to SQLite cache when
/// `placeholders_ok` is `true`, avoiding permanent cache poisoning on dropped tokens.
fn translate_prepared_single(
    translator: &dyn Translator,
    prep: &PreparedBlock,
    glossary: &CompiledGlossary,
) -> Result<(String, bool)> {
    let use_prompt_glossary = translator.prefers_prompt_glossary();
    let hint = if use_prompt_glossary {
        glossary.extract_prompt_hints(&[prep.prepped.as_str()])
    } else {
        None
    };

    let sentences = if translator.prefers_paragraph_mode() && prep.prepped.len() <= 2400 {
        vec![prep.prepped.clone()]
    } else {
        split_sentences(&prep.prepped)
    };
    let mut translated_parts = Vec::with_capacity(sentences.len());

    for sent in sentences {
        check_cancelled()?;
        let out = if use_prompt_glossary {
            translator.translate_sentence_with_glossary(&sent, hint.as_deref())?
        } else {
            translator.translate_sentence(&sent)?
        };
        translated_parts.push(out.trim().to_string());
    }

    let raw_joined = translated_parts.join(" ");
    let intact = placeholders_intact(&prep.prepped, &raw_joined);
    Ok((finalize_block(&raw_joined, prep), intact))
}

pub fn translate_with_cache(
    translator: &dyn Translator,
    cache: Option<&TranslationCache>,
    src_lang: &str,
    dst_lang: &str,
    glossary: &CompiledGlossary,
    text: &str,
) -> Result<String> {
    // Normalize FIRST so cache lookup and cache insertion always hash the exact same string.
    let clean_text = normalize_input_text(text);
    let model = translator.model_id();
    let gsig = glossary.signature();
    if let Some(c) = cache {
        if let Ok(Some(hit)) = c.get(model, src_lang, dst_lang, gsig, &clean_text) {
            return Ok(hit);
        }
    }

    let use_gls_masking = !translator.prefers_prompt_glossary();
    let prep = prepare_block_from_norm(clean_text, glossary, use_gls_masking);
    let (restored, intact) = translate_prepared_single(translator, &prep, glossary)?;

    if intact {
        if let Some(c) = cache {
            let _ = c.put(model, src_lang, dst_lang, gsig, &prep.norm, &restored);
        }
    }

    Ok(restored)
}

/// Translates a batch of blocks with SQLite cache lookup, batched engine dispatch for eligible
/// misses, placeholder integrity validation (with single-item retry on corruption), automatic
/// per-item fallback on batch errors/mismatches, and a single transactional `put_batch` write.
pub fn translate_batch_with_cache(
    translator: &dyn Translator,
    cache: Option<&TranslationCache>,
    src_lang: &str,
    dst_lang: &str,
    glossary: &CompiledGlossary,
    texts: &[&str],
) -> Vec<Result<String>> {
    if texts.is_empty() {
        return Vec::new();
    }
    if texts.len() == 1 || translator.max_batch_items() <= 1 {
        return texts
            .iter()
            .map(|t| translate_with_cache(translator, cache, src_lang, dst_lang, glossary, t))
            .collect();
    }

    let model = translator.model_id();
    let gsig = glossary.signature();
    let use_prompt_glossary = translator.prefers_prompt_glossary();
    let use_gls_masking = !use_prompt_glossary;

    let mut results: Vec<Option<Result<String>>> = (0..texts.len()).map(|_| None).collect();
    let mut batchable: Vec<(usize, PreparedBlock)> = Vec::new();
    let mut oversized: Vec<(usize, PreparedBlock)> = Vec::new();

    for (idx, text) in texts.iter().enumerate() {
        let clean_text = normalize_input_text(text);
        if let Some(c) = cache {
            if let Ok(Some(hit)) = c.get(model, src_lang, dst_lang, gsig, &clean_text) {
                results[idx] = Some(Ok(hit));
                continue;
            }
        }
        let prep = prepare_block_from_norm(clean_text, glossary, use_gls_masking);
        if translator.prefers_paragraph_mode() && prep.prepped.len() <= 2400 {
            batchable.push((idx, prep));
        } else {
            oversized.push((idx, prep));
        }
    }

    let mut to_cache: Vec<(String, String)> = Vec::new();

    if batchable.len() == 1 {
        let (idx, prep) = batchable.remove(0);
        match translate_prepared_single(translator, &prep, glossary) {
            Ok((restored, intact)) => {
                if intact {
                    to_cache.push((prep.norm, restored.clone()));
                }
                results[idx] = Some(Ok(restored));
            }
            Err(e) => results[idx] = Some(Err(e)),
        }
    } else if batchable.len() > 1 {
        let batch_inputs: Vec<&str> = batchable.iter().map(|(_, p)| p.prepped.as_str()).collect();
        let batch_hint = if use_prompt_glossary {
            glossary.extract_prompt_hints(&batch_inputs)
        } else {
            None
        };
        let batch_res = if use_prompt_glossary {
            translator.translate_batch_with_glossary(&batch_inputs, batch_hint.as_deref())
        } else {
            translator.translate_batch(&batch_inputs)
        };

        match batch_res {
            Ok(outputs) if outputs.len() == batchable.len() => {
                for ((idx, prep), raw_out) in batchable.into_iter().zip(outputs.into_iter()) {
                    if placeholders_intact(&prep.prepped, &raw_out) {
                        let restored = finalize_block(&raw_out, &prep);
                        to_cache.push((prep.norm, restored.clone()));
                        results[idx] = Some(Ok(restored));
                    } else {
                        // Retry corrupted item individually once; only cache if retry preserves placeholders
                        match translate_prepared_single(translator, &prep, glossary) {
                            Ok((retried, intact)) => {
                                if intact {
                                    to_cache.push((prep.norm, retried.clone()));
                                }
                                results[idx] = Some(Ok(retried));
                            }
                            Err(_) => {
                                let restored = finalize_block(&raw_out, &prep);
                                results[idx] = Some(Ok(restored));
                            }
                        }
                    }
                }
            }
            _ => {
                // Automatic per-item fallback if batch request fails or returns mismatched count
                for (idx, prep) in batchable {
                    match translate_prepared_single(translator, &prep, glossary) {
                        Ok((restored, intact)) => {
                            if intact {
                                to_cache.push((prep.norm, restored.clone()));
                            }
                            results[idx] = Some(Ok(restored));
                        }
                        Err(e) => results[idx] = Some(Err(e)),
                    }
                }
            }
        }
    }

    for (idx, prep) in oversized {
        match translate_prepared_single(translator, &prep, glossary) {
            Ok((restored, intact)) => {
                if intact {
                    to_cache.push((prep.norm, restored.clone()));
                }
                results[idx] = Some(Ok(restored));
            }
            Err(e) => results[idx] = Some(Err(e)),
        }
    }

    if let Some(c) = cache {
        if !to_cache.is_empty() {
            let rows: Vec<(&str, &str, &str, &str, &str, &str)> = to_cache
                .iter()
                .map(|(src, dst)| (model, src_lang, dst_lang, gsig, src.as_str(), dst.as_str()))
                .collect();
            let _ = c.put_batch(&rows);
        }
    }

    results
        .into_iter()
        .map(|r| r.unwrap_or_else(|| Err(anyhow!("Missing batch translation result"))))
        .collect()
}

pub fn unmask_glossary_terms(text: &str, tokens: &[String]) -> String {
    if tokens.is_empty()
        || (!text.contains("GLS") && !text.contains("gls") && !text.contains("Gls"))
    {
        return text.to_string();
    }
    unmask_gls_regex()
        .replace_all(text, |caps: &Captures| {
            if let Some(idx) = caps.get(1).and_then(|m| m.as_str().parse::<usize>().ok()) {
                if let Some(dst) = tokens.get(idx) {
                    return dst.clone();
                }
            }
            caps[0].to_string()
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::mock::MockTranslator;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct CountingBatchTranslator {
        batch_calls: AtomicUsize,
        single_calls: AtomicUsize,
        fail_batch: bool,
    }

    impl CountingBatchTranslator {
        fn new(fail_batch: bool) -> Self {
            Self {
                batch_calls: AtomicUsize::new(0),
                single_calls: AtomicUsize::new(0),
                fail_batch,
            }
        }
    }

    impl Translator for CountingBatchTranslator {
        fn model_id(&self) -> &str {
            "counting-batch-mock"
        }
        fn prefers_paragraph_mode(&self) -> bool {
            true
        }
        fn max_batch_items(&self) -> usize {
            8
        }
        fn max_batch_chars(&self) -> usize {
            4000
        }
        fn translate_sentence(&self, text: &str) -> Result<String> {
            self.single_calls.fetch_add(1, Ordering::SeqCst);
            Ok(format!("[S] {text}"))
        }
        fn translate_batch(&self, items: &[&str]) -> Result<Vec<String>> {
            self.batch_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_batch {
                return Err(anyhow!("simulated batch failure"));
            }
            Ok(items.iter().map(|t| format!("[B] {t}")).collect())
        }
    }

    struct PromptGlossaryMock {
        seen_inputs: Mutex<Vec<String>>,
        seen_hints: Mutex<Vec<Option<String>>>,
    }

    impl PromptGlossaryMock {
        fn new() -> Self {
            Self {
                seen_inputs: Mutex::new(Vec::new()),
                seen_hints: Mutex::new(Vec::new()),
            }
        }
    }

    impl Translator for PromptGlossaryMock {
        fn model_id(&self) -> &str {
            "prompt-glossary-mock"
        }
        fn prefers_paragraph_mode(&self) -> bool {
            true
        }
        fn prefers_prompt_glossary(&self) -> bool {
            true
        }
        fn max_batch_items(&self) -> usize {
            8
        }
        fn max_batch_chars(&self) -> usize {
            4000
        }
        fn translate_sentence(&self, text: &str) -> Result<String> {
            Ok(text.to_string())
        }
        fn translate_batch_with_glossary(
            &self,
            items: &[&str],
            glossary_hint: Option<&str>,
        ) -> Result<Vec<String>> {
            self.seen_inputs
                .lock()
                .unwrap()
                .extend(items.iter().map(|s| s.to_string()));
            self.seen_hints
                .lock()
                .unwrap()
                .push(glossary_hint.map(|s| s.to_string()));
            Ok(items.iter().map(|s| format!("[LLM] {s}")).collect())
        }
    }

    struct DroppingPlaceholderTranslator {
        single_calls: AtomicUsize,
        fix_on_single: bool,
    }

    impl Translator for DroppingPlaceholderTranslator {
        fn model_id(&self) -> &str {
            "dropping-placeholder-mock"
        }
        fn prefers_paragraph_mode(&self) -> bool {
            true
        }
        fn max_batch_items(&self) -> usize {
            8
        }
        fn max_batch_chars(&self) -> usize {
            4000
        }
        fn translate_sentence(&self, text: &str) -> Result<String> {
            self.single_calls.fetch_add(1, Ordering::SeqCst);
            if self.fix_on_single {
                Ok(format!("Fixed: {text}"))
            } else {
                Ok("Corrupted output without token".to_string())
            }
        }
        fn translate_batch(&self, items: &[&str]) -> Result<Vec<String>> {
            Ok(items
                .iter()
                .map(|_| "Batch dropped token".to_string())
                .collect())
        }
    }

    #[test]
    fn exact_case_acronyms_do_not_mask_common_words() {
        let cg = CompiledGlossary::compile(&Glossary::default());
        let (masked, tokens) = cg.mask("You can get a POST request or post a comment.");
        assert_eq!(tokens, vec!["POST"]);
        assert!(masked.contains("You can get a GLS0Q request or post a comment."));
        assert_eq!(
            unmask_glossary_terms(&masked, &tokens),
            "You can get a POST request or post a comment."
        );
    }

    #[test]
    fn unmask_handles_dropped_q_and_double_digits() {
        let tokens: Vec<String> = (0..12).map(|i| format!("TERM{i}")).collect();
        let out = unmask_glossary_terms("A GLS10Q B GLS1 C gls11q D GLS 2Q", &tokens);
        assert_eq!(out, "A TERM10 B TERM1 C TERM11 D TERM2");
    }

    #[test]
    fn all_caps_heading_preserves_exact_case_acronyms_and_zxc_placeholders() {
        let cg = CompiledGlossary::compile(&Glossary::default());
        let input = "HTTP GET REQUESTS WITH ZXC0 AND XSS";
        assert!(is_all_caps_heading(input));
        let (masked, tokens) = cg.mask(input);
        assert!(tokens.contains(&"HTTP".to_string()));
        assert!(tokens.contains(&"GET".to_string()));
        assert!(tokens.contains(&"XSS".to_string()));

        let lowered = lowercase_preserving_placeholders(&masked);
        assert!(lowered.contains("GLS0Q"));
        assert!(lowered.contains("ZXC0"));
        assert!(lowered.contains("requests"));
    }

    #[test]
    fn zxc_placeholders_do_not_trigger_false_all_caps() {
        assert!(!is_all_caps_heading("Use ZXC0 and ZXC1"));
        assert!(!is_all_caps_heading("A ZXC0 ZXC1"));
        assert!(is_all_caps_heading("CHAPTER ONE OVERVIEW"));
    }

    #[test]
    fn placeholders_intact_detects_missing_zxc_and_gls() {
        assert!(placeholders_intact(
            "Visit ZXC0 for GLS0Q details.",
            "Kunjungi ZXC0 untuk detail GLS0Q."
        ));
        assert!(placeholders_intact(
            "Visit ZXC0 for GLS0Q details.",
            "Kunjungi zxc 0 untuk detail gls0."
        ));
        assert!(!placeholders_intact(
            "Visit ZXC0 and ZXC1.",
            "Kunjungi ZXC0 saja."
        ));
        assert!(!placeholders_intact(
            "Check GLS0Q header.",
            "Periksa header tersebut."
        ));
    }

    #[test]
    fn cache_hits_with_curly_apostrophe() {
        let tmp = PathBuf::from(format!("/tmp/pdftrans_test_curly_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let cache = TranslationCache::open(&tmp).unwrap();
        let cg = CompiledGlossary::compile(&Glossary::default());

        let t1 = translate_with_cache(
            &MockTranslator,
            Some(&cache),
            "en",
            "id",
            &cg,
            "It\u{2019}s a server.",
        )
        .unwrap();
        assert_eq!(cache.count().unwrap(), 1);
        let t2 = translate_with_cache(
            &MockTranslator,
            Some(&cache),
            "en",
            "id",
            &cg,
            "It\u{2019}s a server.",
        )
        .unwrap();
        assert_eq!(t1, t2);
        assert_eq!(cache.count().unwrap(), 1);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn batch_translate_uses_single_call_and_caches_atomically() {
        let tmp = PathBuf::from(format!(
            "/tmp/pdftrans_test_batch_mod_{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let cache = TranslationCache::open(&tmp).unwrap();
        let cg = CompiledGlossary::compile(&Glossary::default());
        let tr = CountingBatchTranslator::new(false);

        let inputs = ["• First HTTP item.", "Second server item.", "OVERVIEW TITLE"];
        let out = translate_batch_with_cache(&tr, Some(&cache), "en", "id", &cg, &inputs);
        assert_eq!(tr.batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(tr.single_calls.load(Ordering::SeqCst), 0);
        assert_eq!(out[0].as_ref().unwrap(), "• [B] First HTTP item.");
        assert_eq!(out[1].as_ref().unwrap(), "[B] Second server item.");
        assert_eq!(out[2].as_ref().unwrap(), "[B] OVERVIEW TITLE");
        assert_eq!(cache.count().unwrap(), 3);

        // Second call must be 100% cache hit
        let out2 = translate_batch_with_cache(&tr, Some(&cache), "en", "id", &cg, &inputs);
        assert_eq!(tr.batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(tr.single_calls.load(Ordering::SeqCst), 0);
        assert_eq!(out2[0].as_ref().unwrap(), out[0].as_ref().unwrap());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn batch_translate_falls_back_per_item_on_batch_error() {
        let cg = CompiledGlossary::compile(&Glossary::default());
        let tr = CountingBatchTranslator::new(true);

        let inputs = ["Alpha block.", "Beta block."];
        let out = translate_batch_with_cache(&tr, None, "en", "id", &cg, &inputs);
        assert_eq!(tr.batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(tr.single_calls.load(Ordering::SeqCst), 2);
        assert_eq!(out[0].as_ref().unwrap(), "[S] Alpha block.");
        assert_eq!(out[1].as_ref().unwrap(), "[S] Beta block.");
    }

    #[test]
    fn llm_prompt_glossary_skips_gls_masking_and_extracts_only_matched_terms() {
        let cg = CompiledGlossary::compile(&Glossary::default());
        let tr = PromptGlossaryMock::new();
        let inputs = [
            "Send an HTTP POST request to ZXC0.",
            "Prevent XSS vulnerabilities.",
        ];
        let out = translate_batch_with_cache(&tr, None, "en", "id", &cg, &inputs);
        assert_eq!(out.len(), 2);
        let seen = tr.seen_inputs.lock().unwrap();
        // LLM receives clean natural text without GLS0Q tokens
        assert!(!seen[0].contains("GLS"));
        assert!(seen[0].contains("HTTP POST"));
        assert!(seen[0].contains("ZXC0"));
        let hints = tr.seen_hints.lock().unwrap();
        let hint_text = hints[0].as_deref().unwrap();
        assert!(hint_text.contains("HTTP"));
        assert!(hint_text.contains("POST"));
        assert!(hint_text.contains("XSS"));
        assert!(!hint_text.contains("QUIC"));
    }

    #[test]
    fn corrupted_placeholder_triggers_retry_and_never_poisons_cache() {
        let tmp = PathBuf::from(format!(
            "/tmp/pdftrans_test_integrity_{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let cache = TranslationCache::open(&tmp).unwrap();
        let cg = CompiledGlossary::compile(&Glossary::default());

        // Case 1: batch drops ZXC0, single retry fixes it -> cached
        let tr_fix = DroppingPlaceholderTranslator {
            single_calls: AtomicUsize::new(0),
            fix_on_single: true,
        };
        let inputs = ["See ZXC0 here.", "Plain sentence with nothing special."];
        let out = translate_batch_with_cache(&tr_fix, Some(&cache), "en", "id", &cg, &inputs);
        assert_eq!(tr_fix.single_calls.load(Ordering::SeqCst), 1);
        assert!(out[0].as_ref().unwrap().contains("ZXC0"));
        assert_eq!(cache.count().unwrap(), 2);

        // Case 2: both batch and single drop ZXC0 -> returned but NOT cached
        cache.clear().unwrap();
        let tr_bad = DroppingPlaceholderTranslator {
            single_calls: AtomicUsize::new(0),
            fix_on_single: false,
        };
        let out2 = translate_batch_with_cache(&tr_bad, Some(&cache), "en", "id", &cg, &inputs);
        assert_eq!(tr_bad.single_calls.load(Ordering::SeqCst), 1);
        assert!(out2[0].is_ok());
        // Only the clean second block should be written to cache, not the corrupted ZXC0 block
        assert_eq!(cache.count().unwrap(), 1);

        let _ = std::fs::remove_file(&tmp);
    }
}
