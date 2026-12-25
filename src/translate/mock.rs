use crate::translate::Translator;
use anyhow::Result;

/// Deterministic mock translator that simulates ~20% Indonesian text expansion
/// for instant layout/reflow stress-testing without running NMT inference.
pub struct MockTranslator;

impl Translator for MockTranslator {
    fn model_id(&self) -> &str {
        "mock-id-expand"
    }

    fn translate_sentence(&self, text: &str) -> Result<String> {
        Ok(format!("[ID] {text} (terjemahan simulasi)"))
    }
}
