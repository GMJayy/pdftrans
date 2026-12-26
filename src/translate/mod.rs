pub mod cloud;
pub mod llm;
pub mod mock;
pub mod onnx;

use crate::cache::TranslationCache;
use crate::config::Glossary;
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use anyhow::Result;
use regex::{Captures, Regex};
use std::sync::OnceLock;

pub trait Translator: Send + Sync {
    fn model_id(&self) -> &str;
    fn translate_sentence(&self, text: &str) -> Result<String>;
    /// Cloud NMT and LLM engines translate full paragraphs more accurately and with fewer HTTP calls.
    fn prefers_paragraph_mode(&self) -> bool {
        false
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

fn placeholder_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(?:ZXC\d+|GLS\d+Q)\b").unwrap())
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
    let norm = clean_text.as_str();

    let model = translator.model_id();
    let gsig = glossary.signature();
    if let Some(c) = cache {
        if let Ok(Some(hit)) = c.get(model, src_lang, dst_lang, gsig, norm) {
            return Ok(hit);
        }
    }

    // Strip leading bullet marker before NMT so engines never drop or corrupt it
    let (bullet_prefix, body_norm) = split_leading_bullet(norm);

    // Detect ALL-CAPS headings before glossary masking (ignoring ZXC placeholders),
    // then mask glossary terms on the original casing so exact-case acronyms (HTTP, GET, XSS)
    // still match before lowercasing non-placeholder text for NMT.
    let is_all_caps = is_all_caps_heading(body_norm);
    let (masked_raw, glossary_tokens) = glossary.mask(body_norm);
    let prepped = if is_all_caps {
        lowercase_preserving_placeholders(&masked_raw)
    } else {
        masked_raw
    };

    let sentences = if translator.prefers_paragraph_mode() && prepped.len() <= 2400 {
        vec![prepped]
    } else {
        split_sentences(&prepped)
    };
    let mut translated_parts = Vec::with_capacity(sentences.len());

    for sent in sentences {
        let out = translator.translate_sentence(&sent)?;
        translated_parts.push(out.trim().to_string());
    }

    let mut joined = translated_parts.join(" ");
    if is_all_caps {
        joined = joined.to_uppercase();
    }
    let mut restored = unmask_glossary_terms(&joined, &glossary_tokens);
    if !bullet_prefix.is_empty() {
        restored = format!("{bullet_prefix}{restored}");
    }

    if let Some(c) = cache {
        let _ = c.put(model, src_lang, dst_lang, gsig, norm, &restored);
    }

    Ok(restored)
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
}
