use crate::signal::check_cancelled;
use crate::translate::Translator;
use anyhow::{anyhow, Context, Result};
use serde_json::Value;
use std::io::Read;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub const MAX_API_RESPONSE_BYTES: usize = 2 * 1024 * 1024; // 2 MiB OOM guard
pub const MAX_ERR_DETAIL_BYTES: usize = 1024; // 1 KiB cap for HTTP error snippets

/// Simple blocking semaphore to cap concurrent HTTP requests to free cloud endpoints
/// so Rayon's thread pool does not trigger HTTP 429 rate limits.
pub struct ConcurrencyGate {
    state: Mutex<usize>,
    cvar: Condvar,
}

pub struct GateGuard<'a> {
    gate: &'a ConcurrencyGate,
}

impl<'a> Drop for GateGuard<'a> {
    fn drop(&mut self) {
        if let Ok(mut avail) = self.gate.state.lock() {
            *avail += 1;
            self.gate.cvar.notify_one();
        }
    }
}

impl ConcurrencyGate {
    pub fn new(permits: usize) -> Self {
        Self {
            state: Mutex::new(permits.max(1)),
            cvar: Condvar::new(),
        }
    }

    pub fn acquire(&self) -> Result<GateGuard<'_>> {
        let mut avail = self
            .state
            .lock()
            .map_err(|_| anyhow!("ConcurrencyGate mutex poisoned"))?;
        loop {
            check_cancelled()?;
            if *avail > 0 {
                *avail -= 1;
                return Ok(GateGuard { gate: self });
            }
            let (guard, _) = self
                .cvar
                .wait_timeout(avail, Duration::from_millis(100))
                .map_err(|_| anyhow!("ConcurrencyGate mutex poisoned"))?;
            avail = guard;
        }
    }
}

/// Sleeps up to `dur` while checking `SIGINT`/`SIGTERM` every 100ms so Ctrl+C is always instant.
pub fn interruptible_sleep(dur: Duration) -> Result<()> {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        check_cancelled()?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(remaining.min(Duration::from_millis(100)));
    }
    check_cancelled()
}

/// Reads an HTTP response body with a strict upper byte limit to prevent OOM DoS.
pub fn read_response_bounded(resp: ureq::Response, max_bytes: usize) -> Result<String> {
    let mut reader = resp.into_reader().take((max_bytes + 1) as u64);
    let mut buf = Vec::new();
    reader
        .read_to_end(&mut buf)
        .context("Failed to read HTTP response body")?;
    if buf.len() > max_bytes {
        return Err(anyhow!(
            "HTTP response exceeded safety limit ({max_bytes} bytes)"
        ));
    }
    String::from_utf8(buf).context("HTTP response body is not valid UTF-8")
}

/// Reads a bounded error detail snippet and redacts any secret key if echoed by a server/proxy.
pub fn read_error_detail_safe(resp: ureq::Response, secret_key: Option<&str>) -> String {
    let mut reader = resp.into_reader().take(MAX_ERR_DETAIL_BYTES as u64);
    let mut buf = Vec::new();
    let _ = reader.read_to_end(&mut buf);
    let mut text = String::from_utf8_lossy(&buf).trim().to_string();
    if let Some(key) = secret_key {
        if !key.is_empty() {
            text = text.replace(key, "[REDACTED]");
        }
    }
    text
}

/// Validates `--api-base` URLs: requires `https://` for remote hosts, allowing `http://` only
/// for local loopback (`localhost`, `127.0.0.1`, `[::1]`) so API keys are never sent in cleartext.
pub fn validate_api_base_url(raw: &str, sends_api_key: bool) -> Result<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(anyhow!("Invalid --api-base URL: contains whitespace or control characters"));
    }
    if let Some(rest) = trimmed.strip_prefix("https://") {
        if rest.is_empty() {
            return Err(anyhow!("Invalid --api-base URL: missing host"));
        }
        return Ok(trimmed.to_string());
    }
    if let Some(rest) = trimmed.strip_prefix("http://") {
        let host_port = rest.split('/').next().unwrap_or("");
        let is_loopback = host_port.eq_ignore_ascii_case("localhost")
            || host_port.starts_with("localhost:")
            || host_port == "127.0.0.1"
            || host_port.starts_with("127.0.0.1:")
            || host_port == "[::1]"
            || host_port.starts_with("[::1]:");
        if sends_api_key && !is_loopback {
            return Err(anyhow!(
                "Refusing to send API key over cleartext http:// to non-loopback host '{host_port}'. Use https:// instead."
            ));
        }
        if host_port.is_empty() {
            return Err(anyhow!("Invalid --api-base URL: missing host"));
        }
        return Ok(trimmed.to_string());
    }
    Err(anyhow!(
        "Invalid --api-base URL '{trimmed}': scheme must be https:// (or http:// for localhost)"
    ))
}

/// RFC-3986 percent-encoding for URL query/path segments (zero external crate needed).
pub fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + input.len() / 4);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                const HEX: &[u8; 16] = b"0123456789ABCDEF";
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

pub fn build_http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(timeout_secs))
        .timeout_write(Duration::from_secs(30))
        .user_agent("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
        .build()
}

// ============================================================================
// 1. Google Translate Free (translate.googleapis.com/translate_a/single)
// ============================================================================

const GOOGLE_MAX_CHUNK_BYTES: usize = 3500;

/// Splits oversized text for Google Translate on sentence boundaries first,
/// falling back to word boundaries only when a single sentence exceeds `max_bytes`.
fn chunk_text_for_google(text: &str, max_bytes: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.len() <= max_bytes {
        return vec![trimmed.to_string()];
    }

    let mut chunks = Vec::new();
    let mut cur = String::new();

    for sent in crate::translate::split_sentences(trimmed) {
        if sent.len() > max_bytes {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            let mut word_buf = String::new();
            for word in sent.split_whitespace() {
                if !word_buf.is_empty() && word_buf.len() + 1 + word.len() > max_bytes {
                    chunks.push(std::mem::take(&mut word_buf));
                }
                if !word_buf.is_empty() {
                    word_buf.push(' ');
                }
                word_buf.push_str(word);
            }
            if !word_buf.is_empty() {
                chunks.push(word_buf);
            }
            continue;
        }

        if !cur.is_empty() && cur.len() + 1 + sent.len() > max_bytes {
            chunks.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(&sent);
    }

    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

pub struct GoogleFreeTranslator {
    src_lang: String,
    dst_lang: String,
    agent: ureq::Agent,
    gate: ConcurrencyGate,
    prefer_clients5: std::sync::atomic::AtomicBool,
}

impl GoogleFreeTranslator {
    pub fn new(src_lang: &str, dst_lang: &str, concurrency: usize) -> Self {
        Self {
            src_lang: src_lang.to_string(),
            dst_lang: dst_lang.to_string(),
            agent: build_http_agent(30),
            gate: ConcurrencyGate::new(concurrency.clamp(1, 6)),
            prefer_clients5: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn parse_response(body: &str) -> Result<String> {
        let json: Value = serde_json::from_str(body)
            .context("Failed to parse Google Translate JSON response")?;
        let segments = json
            .get(0)
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("Unexpected Google Translate JSON structure"))?;
        let mut out = String::new();
        for seg in segments {
            if let Some(part) = seg.get(0).and_then(|v| v.as_str()) {
                out.push_str(part);
            }
        }
        Ok(out.trim().to_string())
    }

    fn parse_clients5_response(body: &str, original: &str) -> Result<String> {
        let json: Value = serde_json::from_str(body)
            .context("Failed to parse Google clients5 JSON response")?;
        let mut out = String::new();
        match &json {
            Value::String(s) => out.push_str(s),
            Value::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        out.push_str(s);
                    } else if let Some(inner) = item.as_array() {
                        if let Some(s) = inner.first().and_then(|v| v.as_str()) {
                            out.push_str(s);
                        } else {
                            for seg in inner {
                                if let Some(s) = seg.as_array().and_then(|a| a.first()).and_then(|v| v.as_str()) {
                                    out.push_str(s);
                                }
                            }
                        }
                    }
                }
            }
            _ => return Err(anyhow!("Unexpected Google clients5 JSON structure")),
        }
        let cleaned = out.trim();
        if cleaned.is_empty() {
            // Symbol-only or control-only fragments can yield [""] from clients5; keep original.
            return Ok(original.to_string());
        }
        Ok(cleaned.to_string())
    }

    fn call_gtx(&self, trimmed: &str) -> std::result::Result<ureq::Response, ureq::Error> {
        if trimmed.len() <= 900 {
            let url = format!(
                "https://translate.googleapis.com/translate_a/single?client=gtx&sl={}&tl={}&dt=t&q={}",
                percent_encode(&self.src_lang),
                percent_encode(&self.dst_lang),
                percent_encode(trimmed),
            );
            self.agent.get(&url).call()
        } else {
            let url = format!(
                "https://translate.googleapis.com/translate_a/single?client=gtx&sl={}&tl={}&dt=t",
                percent_encode(&self.src_lang),
                percent_encode(&self.dst_lang),
            );
            let form_body = format!("q={}", percent_encode(trimmed));
            self.agent
                .post(&url)
                .set("Content-Type", "application/x-www-form-urlencoded; charset=UTF-8")
                .send_string(&form_body)
        }
    }

    fn call_clients5(&self, trimmed: &str) -> std::result::Result<ureq::Response, ureq::Error> {
        if trimmed.len() <= 900 {
            let url = format!(
                "https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl={}&tl={}&q={}",
                percent_encode(&self.src_lang),
                percent_encode(&self.dst_lang),
                percent_encode(trimmed),
            );
            self.agent.get(&url).call()
        } else {
            let url = format!(
                "https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl={}&tl={}",
                percent_encode(&self.src_lang),
                percent_encode(&self.dst_lang),
            );
            let form_body = format!("q={}", percent_encode(trimmed));
            self.agent
                .post(&url)
                .set("Content-Type", "application/x-www-form-urlencoded; charset=UTF-8")
                .send_string(&form_body)
        }
    }
}

impl Translator for GoogleFreeTranslator {
    fn model_id(&self) -> &str {
        "google-free"
    }

    fn prefers_paragraph_mode(&self) -> bool {
        true
    }

    fn max_batch_items(&self) -> usize {
        12
    }

    fn max_batch_chars(&self) -> usize {
        2800
    }

    fn translate_batch(&self, items: &[&str]) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            return Ok(vec![self.translate_sentence(items[0])?]);
        }
        if items
            .iter()
            .any(|s| s.trim().is_empty() || s.contains('\n') || s.contains('\r'))
        {
            return Err(anyhow!(
                "Google batch requires non-empty single-line items"
            ));
        }
        let joined = items
            .iter()
            .map(|s| s.trim())
            .collect::<Vec<_>>()
            .join("\n");
        if joined.len() > GOOGLE_MAX_CHUNK_BYTES {
            return Err(anyhow!("Google batch payload exceeds chunk limit"));
        }
        let translated = self.translate_sentence(&joined)?;
        let lines: Vec<String> = translated
            .split('\n')
            .map(|l| l.trim().to_string())
            .collect();
        if lines.len() != items.len() || lines.iter().any(|l| l.is_empty()) {
            return Err(anyhow!(
                "Google batch line count mismatch ({} vs {})",
                lines.len(),
                items.len()
            ));
        }
        Ok(lines)
    }

    fn translate_sentence(&self, text: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        // Google Translate POST supports large paragraphs (~4-5 KB); only chunk oversized
        // inputs at sentence boundaries so normal paragraphs go in a single HTTP request.
        if trimmed.len() > GOOGLE_MAX_CHUNK_BYTES {
            let chunks = chunk_text_for_google(trimmed, GOOGLE_MAX_CHUNK_BYTES);
            let mut parts = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                parts.push(self.translate_sentence(&chunk)?);
            }
            return Ok(parts.join(" "));
        }
        let _permit = self.gate.acquire()?;
        let mut last_err = None;

        for attempt in 0..5u32 {
            check_cancelled()?;
            let use_c5 = self
                .prefer_clients5
                .load(std::sync::atomic::Ordering::Relaxed);

            let res = if use_c5 {
                self.call_clients5(trimmed)
            } else {
                self.call_gtx(trimmed)
            };

            match res {
                Ok(resp) => {
                    let body = read_response_bounded(resp, MAX_API_RESPONSE_BYTES)?;
                    return if use_c5 {
                        Self::parse_clients5_response(&body, trimmed)
                    } else {
                        Self::parse_response(&body)
                    };
                }
                Err(ureq::Error::Status(code, resp)) if code == 429 || code == 403 || code >= 500 => {
                    // Fail over immediately from gtx -> clients5 on first rate-limit/block
                    if !use_c5 {
                        self.prefer_clients5
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                        last_err = Some(anyhow!("Google Translate (gtx) HTTP {code}"));
                        continue;
                    }
                    let wait = resp
                        .header("Retry-After")
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(|s| s.clamp(1, 30))
                        .unwrap_or(2u64.pow(attempt).min(16));
                    last_err = Some(anyhow!("Google Translate HTTP {code}"));
                    interruptible_sleep(Duration::from_secs(wait))?;
                }
                Err(ureq::Error::Transport(t)) => {
                    last_err = Some(anyhow!("Google Translate network error: {t}"));
                    interruptible_sleep(Duration::from_secs(2u64.pow(attempt).min(8)))?;
                }
                Err(e) => return Err(anyhow!("Google Translate error: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("Google Translate failed after retries")))
    }
}

// ============================================================================
// 2. Microsoft Edge / Bing Translate Free (zero API key, short-lived JWT)
// ============================================================================

pub struct BingFreeTranslator {
    src_lang: String,
    dst_lang: String,
    agent: ureq::Agent,
    gate: ConcurrencyGate,
    token_cache: Mutex<Option<(String, Instant)>>,
}

impl BingFreeTranslator {
    pub fn new(src_lang: &str, dst_lang: &str, concurrency: usize) -> Self {
        Self {
            src_lang: src_lang.to_string(),
            dst_lang: dst_lang.to_string(),
            agent: build_http_agent(30),
            gate: ConcurrencyGate::new(concurrency.clamp(1, 6)),
            token_cache: Mutex::new(None),
        }
    }

    fn get_token(&self, force_refresh: bool) -> Result<String> {
        let mut guard = self
            .token_cache
            .lock()
            .map_err(|_| anyhow!("Bing token mutex poisoned"))?;
        if !force_refresh {
            if let Some((ref tok, fetched_at)) = *guard {
                if fetched_at.elapsed() < Duration::from_secs(480) {
                    return Ok(tok.clone());
                }
            }
        }
        check_cancelled()?;
        let resp = self
            .agent
            .get("https://edge.microsoft.com/translate/auth")
            .call()
            .context("Failed to fetch Bing Edge translate auth token")?;
        let tok = read_response_bounded(resp, 16 * 1024)?.trim().to_string();
        if tok.is_empty() {
            return Err(anyhow!("Bing Edge translate auth returned empty token"));
        }
        *guard = Some((tok.clone(), Instant::now()));
        Ok(tok)
    }

    fn parse_batch_response(body: &str, expected: usize) -> Result<Vec<String>> {
        let json: Value =
            serde_json::from_str(body).context("Failed to parse Bing Translate JSON response")?;
        let arr = json
            .as_array()
            .ok_or_else(|| anyhow!("Unexpected Bing Translate JSON structure"))?;
        if arr.len() != expected {
            return Err(anyhow!(
                "Bing Translate batch count mismatch ({} vs {expected})",
                arr.len()
            ));
        }
        let mut out = Vec::with_capacity(expected);
        for item in arr {
            let text = item
                .get("translations")
                .and_then(|v| v.get(0))
                .and_then(|v| v.get("text"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .ok_or_else(|| anyhow!("Unexpected Bing Translate JSON item structure"))?;
            out.push(text);
        }
        Ok(out)
    }

    #[cfg(test)]
    fn parse_response(body: &str) -> Result<String> {
        let mut items = Self::parse_batch_response(body, 1)?;
        Ok(items.remove(0))
    }

    fn post_batch(&self, texts: &[&str]) -> Result<Vec<String>> {
        let _permit = self.gate.acquire()?;
        let url = format!(
            "https://api-edge.cognitive.microsofttranslator.com/translate?from={}&to={}&api-version=3.0",
            percent_encode(&self.src_lang),
            percent_encode(&self.dst_lang),
        );
        let payload: Value = Value::Array(
            texts
                .iter()
                .map(|t| serde_json::json!({ "Text": t.trim() }))
                .collect(),
        );
        let mut force_refresh = false;
        let mut last_err = None;

        for attempt in 0..4u32 {
            check_cancelled()?;
            let token = self.get_token(force_refresh)?;
            force_refresh = false;

            let res = self
                .agent
                .post(&url)
                .set("Authorization", &format!("Bearer {token}"))
                .set("Content-Type", "application/json")
                .send_string(&payload.to_string());

            match res {
                Ok(resp) => {
                    let body = read_response_bounded(resp, MAX_API_RESPONSE_BYTES)?;
                    return Self::parse_batch_response(&body, texts.len());
                }
                Err(ureq::Error::Status(401, _)) => {
                    force_refresh = true;
                    last_err = Some(anyhow!("Bing Translate token expired (HTTP 401)"));
                }
                Err(ureq::Error::Status(code, resp)) if code == 429 || code >= 500 => {
                    let wait = resp
                        .header("Retry-After")
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(|s| s.clamp(1, 30))
                        .unwrap_or(2u64.pow(attempt).min(16));
                    last_err = Some(anyhow!("Bing Translate HTTP {code}"));
                    interruptible_sleep(Duration::from_secs(wait))?;
                }
                Err(ureq::Error::Transport(t)) => {
                    last_err = Some(anyhow!("Bing Translate network error: {t}"));
                    interruptible_sleep(Duration::from_secs(2u64.pow(attempt).min(8)))?;
                }
                Err(e) => return Err(anyhow!("Bing Translate error: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("Bing Translate failed after retries")))
    }
}

impl Translator for BingFreeTranslator {
    fn model_id(&self) -> &str {
        "bing-free"
    }

    fn prefers_paragraph_mode(&self) -> bool {
        true
    }

    fn max_batch_items(&self) -> usize {
        32
    }

    fn max_batch_chars(&self) -> usize {
        8000
    }

    fn translate_sentence(&self, text: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let mut out = self.post_batch(&[trimmed])?;
        Ok(out.remove(0))
    }

    fn translate_batch(&self, items: &[&str]) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        self.post_batch(items)
    }
}

// ============================================================================
// 3. MyMemory Free API (api.mymemory.translated.net)
// ============================================================================

pub struct MyMemoryTranslator {
    src_lang: String,
    dst_lang: String,
    email: Option<String>,
    agent: ureq::Agent,
    gate: ConcurrencyGate,
}

impl MyMemoryTranslator {
    pub fn new(src_lang: &str, dst_lang: &str, concurrency: usize) -> Self {
        let email = std::env::var("MYMEMORY_EMAIL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            src_lang: src_lang.to_string(),
            dst_lang: dst_lang.to_string(),
            email,
            agent: build_http_agent(30),
            gate: ConcurrencyGate::new(concurrency.clamp(1, 3)),
        }
    }

    fn parse_response(body: &str) -> Result<String> {
        let json: Value =
            serde_json::from_str(body).context("Failed to parse MyMemory JSON response")?;
        let status = json
            .get("responseStatus")
            .and_then(|v| v.as_i64())
            .unwrap_or(200);
        let quota_finished = json
            .get("quotaFinished")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if status == 429 || quota_finished {
            return Err(anyhow!(
                "MyMemory daily free quota exceeded (set MYMEMORY_EMAIL env var for 50k chars/day or switch to -e google / -e bing)"
            ));
        }
        if status != 200 {
            let details = json
                .get("responseDetails")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown error");
            return Err(anyhow!("MyMemory error ({status}): {details}"));
        }
        let text = json
            .get("responseData")
            .and_then(|v| v.get("translatedText"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .ok_or_else(|| anyhow!("MyMemory response missing translatedText"))?;
        if text.to_ascii_uppercase().starts_with("MYMEMORY WARNING:") {
            return Err(anyhow!(
                "MyMemory daily free quota exceeded (set MYMEMORY_EMAIL env var for 50k chars/day or switch to -e google / -e bing)"
            ));
        }
        Ok(text)
    }
}

impl Translator for MyMemoryTranslator {
    fn model_id(&self) -> &str {
        "mymemory-free"
    }

    // MyMemory caps requests at 500 bytes, so keep sentence splitting enabled.
    fn prefers_paragraph_mode(&self) -> bool {
        false
    }

    fn translate_sentence(&self, text: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let _permit = self.gate.acquire()?;
        let mut url = format!(
            "https://api.mymemory.translated.net/get?q={}&langpair={}%7C{}",
            percent_encode(trimmed),
            percent_encode(&self.src_lang),
            percent_encode(&self.dst_lang),
        );
        if let Some(ref email) = self.email {
            url.push_str("&de=");
            url.push_str(&percent_encode(email));
        }

        let mut last_err = None;
        for attempt in 0..3u32 {
            check_cancelled()?;
            match self.agent.get(&url).call() {
                Ok(resp) => {
                    let body = read_response_bounded(resp, MAX_API_RESPONSE_BYTES)?;
                    return Self::parse_response(&body);
                }
                Err(ureq::Error::Status(code, resp)) if code == 429 || code >= 500 => {
                    let wait = resp
                        .header("Retry-After")
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(|s| s.clamp(1, 30))
                        .unwrap_or(2u64.pow(attempt).min(8));
                    last_err = Some(anyhow!("MyMemory HTTP {code}"));
                    interruptible_sleep(Duration::from_secs(wait))?;
                }
                Err(ureq::Error::Transport(t)) => {
                    last_err = Some(anyhow!("MyMemory network error: {t}"));
                    interruptible_sleep(Duration::from_secs(2u64.pow(attempt).min(8)))?;
                }
                Err(e) => return Err(anyhow!("MyMemory error: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("MyMemory failed after retries")))
    }
}

// ============================================================================
// 4. Lingva Translate (open-source proxy, configurable via --api-base)
// ============================================================================

pub struct LingvaTranslator {
    base_url: String,
    src_lang: String,
    dst_lang: String,
    agent: ureq::Agent,
    gate: ConcurrencyGate,
}

impl LingvaTranslator {
    pub fn new(
        base_url: Option<&str>,
        src_lang: &str,
        dst_lang: &str,
        concurrency: usize,
    ) -> Result<Self> {
        let base = validate_api_base_url(base_url.unwrap_or("https://lingva.ml"), false)?;
        Ok(Self {
            base_url: base,
            src_lang: src_lang.to_string(),
            dst_lang: dst_lang.to_string(),
            agent: build_http_agent(30),
            gate: ConcurrencyGate::new(concurrency.clamp(1, 4)),
        })
    }

    fn parse_response(body: &str) -> Result<String> {
        let json: Value =
            serde_json::from_str(body).context("Failed to parse Lingva JSON response")?;
        json.get("translation")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .ok_or_else(|| anyhow!("Lingva response missing 'translation' field"))
    }
}

impl Translator for LingvaTranslator {
    fn model_id(&self) -> &str {
        "lingva-free"
    }

    fn prefers_paragraph_mode(&self) -> bool {
        true
    }

    fn translate_sentence(&self, text: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let _permit = self.gate.acquire()?;
        let url = format!(
            "{}/api/v1/{}/{}/{}",
            self.base_url,
            percent_encode(&self.src_lang),
            percent_encode(&self.dst_lang),
            percent_encode(trimmed),
        );

        let mut last_err = None;
        for attempt in 0..3u32 {
            check_cancelled()?;
            match self.agent.get(&url).call() {
                Ok(resp) => {
                    let body = read_response_bounded(resp, MAX_API_RESPONSE_BYTES)?;
                    return Self::parse_response(&body);
                }
                Err(ureq::Error::Status(code, resp)) if code == 429 || code >= 500 => {
                    let wait = resp
                        .header("Retry-After")
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(|s| s.clamp(1, 30))
                        .unwrap_or(2u64.pow(attempt).min(8));
                    last_err = Some(anyhow!("Lingva HTTP {code}"));
                    interruptible_sleep(Duration::from_secs(wait))?;
                }
                Err(ureq::Error::Transport(t)) => {
                    last_err = Some(anyhow!("Lingva network error: {t}"));
                    interruptible_sleep(Duration::from_secs(2u64.pow(attempt).min(8)))?;
                }
                Err(e) => return Err(anyhow!("Lingva error: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("Lingva failed after retries")))
    }
}

// ============================================================================
// 5. Auto Failover Translator (primary -> fallback with sticky circuit breaker)
// ============================================================================

pub struct FailoverTranslator {
    model_id_name: String,
    primary: Box<dyn Translator>,
    fallback: Box<dyn Translator>,
    prefer_fallback: std::sync::atomic::AtomicBool,
    consecutive_primary_failures: std::sync::atomic::AtomicUsize,
}

impl FailoverTranslator {
    pub fn new(
        model_id: &str,
        primary: Box<dyn Translator>,
        fallback: Box<dyn Translator>,
    ) -> Self {
        Self {
            model_id_name: model_id.to_string(),
            primary,
            fallback,
            prefer_fallback: std::sync::atomic::AtomicBool::new(false),
            consecutive_primary_failures: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn record_primary_success(&self) {
        self.consecutive_primary_failures
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn record_primary_failure(&self) {
        let fails = self
            .consecutive_primary_failures
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        if fails >= 2 {
            self.prefer_fallback
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl Translator for FailoverTranslator {
    fn model_id(&self) -> &str {
        &self.model_id_name
    }

    fn prefers_paragraph_mode(&self) -> bool {
        self.primary.prefers_paragraph_mode() && self.fallback.prefers_paragraph_mode()
    }

    fn max_batch_items(&self) -> usize {
        self.primary
            .max_batch_items()
            .min(self.fallback.max_batch_items())
            .max(1)
    }

    fn max_batch_chars(&self) -> usize {
        let p = self.primary.max_batch_chars();
        let f = self.fallback.max_batch_chars();
        if p == 0 || f == 0 {
            0
        } else {
            p.min(f)
        }
    }

    fn translate_sentence(&self, text: &str) -> Result<String> {
        if self
            .prefer_fallback
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return match self.fallback.translate_sentence(text) {
                Ok(v) => Ok(v),
                Err(fb_err) => {
                    if crate::signal::is_cancelled() {
                        return Err(fb_err);
                    }
                    self.primary
                        .translate_sentence(text)
                        .map_err(|p_err| anyhow!("fallback failed ({fb_err}); primary failed ({p_err})"))
                }
            };
        }

        match self.primary.translate_sentence(text) {
            Ok(v) => {
                self.record_primary_success();
                Ok(v)
            }
            Err(primary_err) => {
                if crate::signal::is_cancelled() {
                    return Err(primary_err);
                }
                self.record_primary_failure();
                self.fallback
                    .translate_sentence(text)
                    .map_err(|fb_err| anyhow!("primary failed ({primary_err}); fallback failed ({fb_err})"))
            }
        }
    }

    fn translate_batch(&self, items: &[&str]) -> Result<Vec<String>> {
        if self
            .prefer_fallback
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return match self.fallback.translate_batch(items) {
                Ok(v) => Ok(v),
                Err(fb_err) => {
                    if crate::signal::is_cancelled() {
                        return Err(fb_err);
                    }
                    self.primary
                        .translate_batch(items)
                        .map_err(|p_err| anyhow!("fallback batch failed ({fb_err}); primary batch failed ({p_err})"))
                }
            };
        }

        match self.primary.translate_batch(items) {
            Ok(v) => {
                self.record_primary_success();
                Ok(v)
            }
            Err(primary_err) => {
                if crate::signal::is_cancelled() {
                    return Err(primary_err);
                }
                self.record_primary_failure();
                self.fallback
                    .translate_batch(items)
                    .map_err(|fb_err| anyhow!("primary batch failed ({primary_err}); fallback batch failed ({fb_err})"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_encode_preserves_unreserved_and_encodes_spaces_and_utf8() {
        assert_eq!(percent_encode("hello world"), "hello%20world");
        assert_eq!(percent_encode("a/b?c=1&d=2"), "a%2Fb%3Fc%3D1%26d%3D2");
        assert_eq!(percent_encode("ZXC0_GLS1Q-ok.tilde~"), "ZXC0_GLS1Q-ok.tilde~");
    }

    #[test]
    fn validate_api_base_blocks_cleartext_remote_key_and_bad_schemes() {
        assert!(validate_api_base_url("https://api.example.com/v1", true).is_ok());
        assert!(validate_api_base_url("http://localhost:11434/v1", true).is_ok());
        assert!(validate_api_base_url("http://127.0.0.1:8080/v1", true).is_ok());
        assert!(validate_api_base_url("http://evil.example.com/v1", true).is_err());
        assert!(validate_api_base_url("file:///etc/passwd", false).is_err());
    }

    #[test]
    fn google_chunking_keeps_normal_paragraphs_intact_and_splits_on_sentences() {
        let para = "This is a realistic technical paragraph explaining how HTTP smuggling works. ".repeat(15);
        assert!(para.len() > 900 && para.len() < GOOGLE_MAX_CHUNK_BYTES);
        let chunks = chunk_text_for_google(&para, GOOGLE_MAX_CHUNK_BYTES);
        assert_eq!(chunks.len(), 1);

        let long_doc = "First sentence explains the vulnerability clearly. Second sentence gives the mitigation details. ".repeat(50);
        assert!(long_doc.len() > GOOGLE_MAX_CHUNK_BYTES);
        let long_chunks = chunk_text_for_google(&long_doc, GOOGLE_MAX_CHUNK_BYTES);
        assert!(long_chunks.len() >= 2);
        for c in &long_chunks {
            assert!(c.len() <= GOOGLE_MAX_CHUNK_BYTES);
            assert!(c.ends_with('.'));
        }
    }

    #[test]
    fn google_parser_concatenates_multi_segment_response() {
        let sample = r#"[[["Halo dunia. ","Hello world. ",null,null,10],["Ini ZXC0.","This is ZXC0.",null,null,10]],null,"en"]"#;
        let parsed = GoogleFreeTranslator::parse_response(sample).unwrap();
        assert_eq!(parsed, "Halo dunia. Ini ZXC0.");
    }

    #[test]
    fn bing_parser_extracts_translation() {
        let sample = r#"[{"translations":[{"text":"Permintaan HTTP GLS0Q dikirim.","to":"id"}]}]"#;
        let parsed = BingFreeTranslator::parse_response(sample).unwrap();
        assert_eq!(parsed, "Permintaan HTTP GLS0Q dikirim.");
    }

    #[test]
    fn bing_batch_parser_extracts_all_items_and_rejects_mismatch() {
        let sample = r#"[
            {"translations":[{"text":"Blok pertama.","to":"id"}]},
            {"translations":[{"text":"Blok kedua ZXC0.","to":"id"}]}
        ]"#;
        let parsed = BingFreeTranslator::parse_batch_response(sample, 2).unwrap();
        assert_eq!(parsed, vec!["Blok pertama.", "Blok kedua ZXC0."]);
        assert!(BingFreeTranslator::parse_batch_response(sample, 3).is_err());
    }

    #[test]
    fn mymemory_and_lingva_parsers_work() {
        let mm = r#"{"responseData":{"translatedText":"Uji coba berhasil."},"responseStatus":200}"#;
        assert_eq!(MyMemoryTranslator::parse_response(mm).unwrap(), "Uji coba berhasil.");

        let mm_429 = r#"{"responseData":{"translatedText":""},"responseStatus":429}"#;
        assert!(MyMemoryTranslator::parse_response(mm_429).is_err());

        let lv = r#"{"translation":"Terjemahan Lingva ZXC0."}"#;
        assert_eq!(LingvaTranslator::parse_response(lv).unwrap(), "Terjemahan Lingva ZXC0.");
    }

    #[test]
    fn google_clients5_parses_strings_and_empty_fallback() {
        assert_eq!(
            GoogleFreeTranslator::parse_clients5_response(r#"["Halo dunia"]"#, "Hello world").unwrap(),
            "Halo dunia"
        );
        assert_eq!(
            GoogleFreeTranslator::parse_clients5_response(r#"[["Halo", "en"]]"#, "Hello").unwrap(),
            "Halo"
        );
        assert_eq!(
            GoogleFreeTranslator::parse_clients5_response(r#"[""]"#, "ZXC0").unwrap(),
            "ZXC0"
        );
    }

    #[test]
    fn mymemory_rejects_quota_finished_and_warning_text() {
        let qf = r#"{"responseStatus":200,"quotaFinished":true,"responseData":{"translatedText":"ok"}}"#;
        assert!(MyMemoryTranslator::parse_response(qf).is_err());

        let warn = r#"{"responseStatus":200,"quotaFinished":false,"responseData":{"translatedText":"MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY"}}"#;
        assert!(MyMemoryTranslator::parse_response(warn).is_err());
    }

    #[test]
    fn failover_translator_switches_to_fallback_and_sticks_after_repeated_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct StubTranslator {
            id: &'static str,
            fail: bool,
            calls: Arc<AtomicUsize>,
        }
        impl Translator for StubTranslator {
            fn model_id(&self) -> &str {
                self.id
            }
            fn prefers_paragraph_mode(&self) -> bool {
                true
            }
            fn max_batch_items(&self) -> usize {
                12
            }
            fn max_batch_chars(&self) -> usize {
                2800
            }
            fn translate_sentence(&self, text: &str) -> Result<String> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if self.fail {
                    Err(anyhow!("{} rate limited", self.id))
                } else {
                    Ok(format!("[{}] {text}", self.id))
                }
            }
        }

        let p_calls = Arc::new(AtomicUsize::new(0));
        let f_calls = Arc::new(AtomicUsize::new(0));
        let tr = FailoverTranslator::new(
            "auto-cloud",
            Box::new(StubTranslator {
                id: "primary",
                fail: true,
                calls: p_calls.clone(),
            }),
            Box::new(StubTranslator {
                id: "fallback",
                fail: false,
                calls: f_calls.clone(),
            }),
        );

        assert_eq!(tr.translate_sentence("one").unwrap(), "[fallback] one");
        assert_eq!(tr.translate_sentence("two").unwrap(), "[fallback] two");
        // After 2 consecutive failures, circuit breaker sticks to fallback without calling primary again
        assert_eq!(tr.translate_sentence("three").unwrap(), "[fallback] three");
        assert_eq!(p_calls.load(Ordering::SeqCst), 2);
        assert_eq!(f_calls.load(Ordering::SeqCst), 3);
    }

}
