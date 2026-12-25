use anyhow::{anyhow, Context, Result};
use rusqlite::{params, Connection};
use std::path::Path;
use std::sync::Mutex;

pub struct TranslationCache {
    conn: Mutex<Connection>,
}

impl TranslationCache {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("Failed to open cache database at {}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             CREATE TABLE IF NOT EXISTS translations (
                 hash TEXT PRIMARY KEY,
                 model TEXT NOT NULL,
                 src_lang TEXT NOT NULL,
                 dst_lang TEXT NOT NULL,
                 source_text TEXT NOT NULL,
                 translated_text TEXT NOT NULL,
                 created_at INTEGER NOT NULL DEFAULT (strftime('%s','now'))
             );",
        )
        .context("Failed to initialize SQLite cache schema")?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn key(
        model: &str,
        src_lang: &str,
        dst_lang: &str,
        glossary_sig: &str,
        source_text: &str,
    ) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(model.as_bytes());
        hasher.update(&[0]);
        hasher.update(src_lang.as_bytes());
        hasher.update(&[0]);
        hasher.update(dst_lang.as_bytes());
        hasher.update(&[0]);
        hasher.update(glossary_sig.as_bytes());
        hasher.update(&[0]);
        hasher.update(source_text.as_bytes());
        hasher.finalize().to_hex().to_string()
    }

    pub fn get(
        &self,
        model: &str,
        src_lang: &str,
        dst_lang: &str,
        glossary_sig: &str,
        source_text: &str,
    ) -> Result<Option<String>> {
        let k = Self::key(model, src_lang, dst_lang, glossary_sig, source_text);
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("Translation cache mutex poisoned"))?;
        let mut stmt = conn.prepare_cached(
            "SELECT translated_text FROM translations WHERE hash = ?1",
        )?;
        let mut rows = stmt.query(params![k])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row.get(0)?))
        } else {
            Ok(None)
        }
    }

    pub fn put(
        &self,
        model: &str,
        src_lang: &str,
        dst_lang: &str,
        glossary_sig: &str,
        source_text: &str,
        translated_text: &str,
    ) -> Result<()> {
        let k = Self::key(model, src_lang, dst_lang, glossary_sig, source_text);
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("Translation cache mutex poisoned"))?;
        conn.execute(
            "INSERT OR REPLACE INTO translations (hash, model, src_lang, dst_lang, source_text, translated_text)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![k, model, src_lang, dst_lang, source_text, translated_text],
        )?;
        Ok(())
    }

    pub fn count(&self) -> Result<i64> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("Translation cache mutex poisoned"))?;
        let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM translations", [], |r| r.get(0))?;
        Ok(cnt)
    }

    pub fn clear(&self) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow!("Translation cache mutex poisoned"))?;
        conn.execute("DELETE FROM translations", [])?;
        conn.execute("VACUUM", [])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn cache_roundtrip_and_glossary_isolation() {
        let tmp = PathBuf::from(format!("/tmp/pdftrans_test_cache_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let cache = TranslationCache::open(&tmp).unwrap();
        assert_eq!(cache.count().unwrap(), 0);

        cache
            .put("opus", "en", "id", "sig1", "Hello world", "Halo dunia")
            .unwrap();
        assert_eq!(
            cache.get("opus", "en", "id", "sig1", "Hello world").unwrap(),
            Some("Halo dunia".to_string())
        );
        // Different glossary signature must not collide
        assert_eq!(
            cache.get("opus", "en", "id", "sig2", "Hello world").unwrap(),
            None
        );
        assert_eq!(cache.count().unwrap(), 1);
        cache.clear().unwrap();
        assert_eq!(cache.count().unwrap(), 0);
        let _ = std::fs::remove_file(&tmp);
    }
}
