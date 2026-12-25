use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub model_name: String,
    pub source_lang: String,
    pub target_lang: String,
    pub intra_threads: usize,
    pub min_font_scale: f32,
    pub font_serif: Option<PathBuf>,
    pub font_serif_bold: Option<PathBuf>,
    pub font_serif_italic: Option<PathBuf>,
    pub font_sans: Option<PathBuf>,
    pub font_sans_bold: Option<PathBuf>,
    pub font_mono: Option<PathBuf>,
    #[serde(default)]
    pub llm_model: Option<String>,
    #[serde(default)]
    pub api_base: Option<String>,
    #[serde(default)]
    pub gemini_api_key: Option<String>,
    #[serde(default)]
    pub groq_api_key: Option<String>,
    #[serde(default)]
    pub openrouter_api_key: Option<String>,
    #[serde(default)]
    pub openai_api_key: Option<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            model_name: "opus-mt-en-id".to_string(),
            source_lang: "en".to_string(),
            target_lang: "id".to_string(),
            intra_threads: threads.min(8),
            min_font_scale: 0.68,
            font_serif: None,
            font_serif_bold: None,
            font_serif_italic: None,
            font_sans: None,
            font_sans_bold: None,
            font_mono: None,
            llm_model: None,
            api_base: None,
            gemini_api_key: None,
            groq_api_key: None,
            openrouter_api_key: None,
            openai_api_key: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Glossary {
    /// Terms kept verbatim or mapped to a preferred translation during translation.
    /// Key = English term (word-boundary matched), Value = kept/preferred form.
    pub terms: BTreeMap<String, String>,
}

impl Default for Glossary {
    fn default() -> Self {
        let mut terms = BTreeMap::new();

        // 400+ curated cybersecurity, networking, web, cloud, Linux, crypto & CS technical terms
        let keep_verbatim = [
            // === Bug Bounty, AppSec & Security Operations ===
            "Bug Bounty",
            "bug bounty",
            "Vulnerability Disclosure Program",
            "Responsible Disclosure",
            "Coordinated Vulnerability Disclosure",
            "Hall of Fame",
            "HackerOne",
            "Bugcrowd",
            "Synack",
            "Intigriti",
            "YesWeHack",
            "Open Bug Bounty",
            "Immunefi",
            "OWASP",
            "OWASP Top 10",
            "OWASP ZAP",
            "Burp Suite",
            "Burp Repeater",
            "Burp Intruder",
            "Burp Collaborator",
            "Burp Decoder",
            "Burp Proxy",
            "Mitmproxy",
            "Wireshark",
            "CyberChef",
            "Shodan",
            "Censys",
            "Wayback Machine",
            "DevTools",
            "Chrome DevTools",
            "GitHub",
            "GitLab",
            "Bitbucket",
            "triage",
            "triager",
            "triagers",
            "bounty",
            "bounties",
            "scope",
            "payload",
            "payloads",
            "exploit",
            "exploits",
            "exploitation",
            "zero-day",
            "0-day",
            "n-day",
            "clickjacking",
            "phishing",
            "spear-phishing",
            "malware",
            "ransomware",
            "spyware",
            "trojan",
            "rootkit",
            "keylogger",
            "backdoor",
            "botnet",
            "sandbox",
            "sandboxing",
            "fuzzing",
            "fuzzer",
            "fuzzers",
            "brute force",
            "brute-force",
            "credential stuffing",
            "password spraying",
            "reconnaissance",
            "recon",
            "enumeration",
            "footprinting",
            "fingerprinting",
            "banner grabbing",
            "port scanning",
            "pivoting",
            "lateral movement",
            "privilege escalation",
            "persistence",
            "exfiltration",
            "obfuscation",
            "deobfuscation",
            "reverse engineering",
            "static analysis",
            "dynamic analysis",
            "penetration testing",
            "pentest",
            "pentester",
            "red team",
            "blue team",
            "purple team",
            "threat modeling",
            "attack surface",
            "kill chain",
            "PoC",
            "proof of concept",
            "CVE",
            "CWE",
            "CVSS",
            "VDP",
            "OSINT",
            "SIEM",
            "SOC",
            "EDR",
            "XDR",
            "IOC",
            "MITRE ATT&CK",
            "SLA",
            "white-box",
            "black-box",
            "gray-box",
            // === Web Vulnerabilities ===
            "Cross-Site Scripting",
            "Stored XSS",
            "Reflected XSS",
            "DOM-based XSS",
            "Blind XSS",
            "Cross-Site Request Forgery",
            "Server-Side Request Forgery",
            "Blind SSRF",
            "Server-Side Template Injection",
            "Client-Side Template Injection",
            "SQL Injection",
            "Blind SQL Injection",
            "NoSQL Injection",
            "LDAP Injection",
            "Command Injection",
            "OS Command Injection",
            "Code Injection",
            "CRLF Injection",
            "Host Header Injection",
            "XML External Entity",
            "Insecure Direct Object Reference",
            "Broken Object Level Authorization",
            "Broken Function Level Authorization",
            "Broken Access Control",
            "Remote Code Execution",
            "Arbitrary Code Execution",
            "Local File Inclusion",
            "Remote File Inclusion",
            "Arbitrary File Read",
            "Arbitrary File Upload",
            "Open Redirect",
            "Race Condition",
            "TOCTOU",
            "HTTP Request Smuggling",
            "HTTP Response Splitting",
            "Cache Poisoning",
            "Web Cache Deception",
            "Path Traversal",
            "Directory Traversal",
            "Subdomain Takeover",
            "Account Takeover",
            "Prototype Pollution",
            "Insecure Deserialization",
            "Mass Assignment",
            "Business Logic",
            "Parameter Pollution",
            "Buffer Overflow",
            "Stack Overflow",
            "Heap Overflow",
            "Use-After-Free",
            "Format String",
            "Integer Overflow",
            "XSS",
            "CSRF",
            "XSRF",
            "SSRF",
            "IDOR",
            "BOLA",
            "BFLA",
            "RCE",
            "LFI",
            "RFI",
            "XXE",
            "SSTI",
            "CSTI",
            "SQLi",
            "NoSQL",
            "ATO",
            "MITM",
            "DoS",
            "DDoS",
            "ReDoS",
            // === HTTP Methods (exact-case uppercase protected) ===
            "GET",
            "POST",
            "PUT",
            "DELETE",
            "PATCH",
            "OPTIONS",
            "HEAD",
            "TRACE",
            "CONNECT",
            // === Networking, Protocols & Internet Internals ===
            "TCP/IP",
            "HTTP",
            "HTTPS",
            "HTTP/1.0",
            "HTTP/1.1",
            "HTTP/2",
            "HTTP/3",
            "QUIC",
            "DNS",
            "DNS lookup",
            "DNSSEC",
            "DoH",
            "DoT",
            "TLS",
            "SSL",
            "SSL/TLS",
            "mTLS",
            "SSH",
            "FTP",
            "SFTP",
            "SMTP",
            "IMAP",
            "POP3",
            "LDAP",
            "SMB",
            "RDP",
            "SNMP",
            "NTP",
            "TCP",
            "UDP",
            "IP",
            "IPv4",
            "IPv6",
            "IP address",
            "MAC address",
            "CIDR",
            "subnet",
            "subnetting",
            "URL",
            "URI",
            "URN",
            "WebSocket",
            "WebSockets",
            "WebRTC",
            "VPN",
            "NAT",
            "DHCP",
            "ARP",
            "ICMP",
            "BGP",
            "ASN",
            "WHOIS",
            "TTL",
            "CNAME",
            "MX record",
            "TXT record",
            "A record",
            "AAAA record",
            "PTR record",
            "NS record",
            "SOA record",
            "SRV record",
            "SPF",
            "DKIM",
            "DMARC",
            "nameserver",
            "nameservers",
            "resolver",
            "router",
            "routers",
            "gateway",
            "firewall",
            "proxy",
            "reverse proxy",
            "forward proxy",
            "load balancer",
            "CDN",
            "WAF",
            "IDS",
            "IPS",
            "ISP",
            "localhost",
            "loopback",
            "port",
            "ports",
            "socket",
            "sockets",
            "packet",
            "packets",
            "handshake",
            "TLS handshake",
            "TCP handshake",
            "three-way handshake",
            "keep-alive",
            // === Web Architecture, Headers, Cookies, Auth & Browser ===
            "browser",
            "browsers",
            "web server",
            "web servers",
            "server",
            "servers",
            "client",
            "clients",
            "endpoint",
            "endpoints",
            "subdomain",
            "subdomains",
            "domain",
            "domains",
            "TLD",
            "FQDN",
            "hostname",
            "hostnames",
            "query string",
            "query parameter",
            "query parameters",
            "header",
            "headers",
            "HTTP header",
            "HTTP headers",
            "HTTP request",
            "HTTP requests",
            "HTTP response",
            "HTTP responses",
            "status code",
            "status codes",
            "redirect",
            "redirects",
            "cookie",
            "cookies",
            "session",
            "sessions",
            "session ID",
            "session cookie",
            "session token",
            "token",
            "tokens",
            "access token",
            "refresh token",
            "bearer token",
            "API key",
            "API keys",
            "JWT",
            "JWS",
            "JWE",
            "JWK",
            "JWKS",
            "JSON Web Token",
            "JSON Web Tokens",
            "OAuth",
            "OAuth 2.0",
            "OIDC",
            "OpenID Connect",
            "SAML",
            "SSO",
            "MFA",
            "2FA",
            "OTP",
            "TOTP",
            "RBAC",
            "ABAC",
            "ACL",
            "IAM",
            "CORS",
            "CSP",
            "SOP",
            "Same-Origin Policy",
            "HSTS",
            "SameSite",
            "HttpOnly",
            "User-Agent",
            "Content-Type",
            "Content-Length",
            "Content-Security-Policy",
            "X-Frame-Options",
            "X-Forwarded-For",
            "X-Forwarded-Host",
            "Access-Control-Allow-Origin",
            "Access-Control-Allow-Credentials",
            "Set-Cookie",
            "Authorization",
            "Referer",
            "Origin",
            "iframe",
            "iframes",
            "DOM",
            "Shadow DOM",
            "HTML",
            "HTML5",
            "CSS",
            "JavaScript",
            "TypeScript",
            "Node.js",
            "React",
            "Angular",
            "Vue",
            "Next.js",
            "Svelte",
            "jQuery",
            "JSON",
            "XML",
            "YAML",
            "TOML",
            "CSV",
            "SVG",
            "AJAX",
            "REST",
            "REST API",
            "RESTful",
            "GraphQL",
            "SOAP",
            "RPC",
            "gRPC",
            "JSON-RPC",
            "API",
            "APIs",
            "SDK",
            "CLI",
            "GUI",
            "TUI",
            "cache",
            "caching",
            "wildcard",
            "rate limiting",
            "throttling",
            "webhook",
            "webhooks",
            "backend",
            "frontend",
            "full-stack",
            "middleware",
            "microservice",
            "microservices",
            "database",
            "databases",
            "ORM",
            "SQL",
            "MySQL",
            "PostgreSQL",
            "SQLite",
            "MongoDB",
            "Redis",
            "Elasticsearch",
            "Nginx",
            "Apache",
            "IIS",
            "Tomcat",
            "Cloudflare",
            "Akamai",
            "Fastly",
            "patch",
            "hotfix",
            // === Encoding & Cryptography ===
            "Base64",
            "base64",
            "base64url",
            "Base32",
            "hex",
            "UTF-8",
            "ASCII",
            "Unicode",
            "URL-encoding",
            "percent-encoding",
            "plaintext",
            "ciphertext",
            "checksum",
            "hash",
            "hashing",
            "salt",
            "salting",
            "HMAC",
            "HS256",
            "HS384",
            "HS512",
            "RS256",
            "RS384",
            "RS512",
            "ES256",
            "RSA",
            "ECDSA",
            "Ed25519",
            "AES",
            "AES-256",
            "ChaCha20",
            "SHA-1",
            "SHA-256",
            "SHA-512",
            "MD5",
            "bcrypt",
            "Argon2",
            "PBKDF2",
            "PKI",
            "X.509",
            "OCSP",
            "CRL",
            "signature",
            "private key",
            "public key",
            "symmetric key",
            "asymmetric key",
            "diffie-hellman",
            "nonce",
            "IV",
            // === Cloud, DevOps, Linux & Tools ===
            "AWS",
            "GCP",
            "Azure",
            "S3",
            "S3 bucket",
            "EC2",
            "Lambda",
            "Docker",
            "Dockerfile",
            "Kubernetes",
            "K8s",
            "Helm",
            "Terraform",
            "CI/CD",
            "DevOps",
            "DevSecOps",
            "Git",
            "Linux",
            "Ubuntu",
            "Debian",
            "Kali Linux",
            "Windows",
            "macOS",
            "Android",
            "iOS",
            "Bash",
            "PowerShell",
            "Python",
            "Rust",
            "Golang",
            "PHP",
            "Ruby",
            "Java",
            "C++",
            "cURL",
            "curl",
            "wget",
            "nmap",
            "Masscan",
            "ffuf",
            "Gobuster",
            "Feroxbuster",
            "Dirsearch",
            "Amass",
            "Subfinder",
            "Assetfinder",
            "httpx",
            "Nuclei",
            "SQLmap",
            "Nikto",
            "Metasploit",
            "John the Ripper",
            "Hashcat",
            "Hydra",
            "Netcat",
            "socat",
            "tcpdump",
            "dig",
            "nslookup",
            "traceroute",
            "regex",
            "cron",
            "daemon",
            "systemd",
            "kernel",
            "shell",
            "reverse shell",
            "bind shell",
            "web shell",
            "symlink",
            "chmod",
            "sudo",
            "root",
        ];

        for term in keep_verbatim {
            terms.insert(term.to_string(), term.to_string());
        }

        // Preferred natural Indonesian mappings for technical phrases that NMT often mangles literally
        let preferred_mappings = [
            ("home page", "halaman utama"),
            ("homepage", "halaman utama"),
            ("plain text", "teks biasa"),
            ("source code", "kode sumber"),
            ("command line", "baris perintah"),
            ("bug hunter", "pemburu bug"),
            ("bug hunters", "pemburu bug"),
            ("bug bounty hunter", "pemburu bug bounty"),
            ("bug bounty hunters", "pemburu bug bounty"),
            ("web application", "aplikasi web"),
            ("web applications", "aplikasi web"),
            ("server-side", "sisi server"),
            ("client-side", "sisi client"),
            ("third-party", "pihak ketiga"),
            ("open source", "open-source"),
            ("in scope", "dalam scope"),
            ("out of scope", "di luar scope"),
            ("brute-forcing", "brute-force"),
            ("response body", "body response"),
            ("request body", "body request"),
            ("request line", "baris request"),
            ("status line", "baris status"),
            ("log in", "login"),
            ("log out", "logout"),
        ];
        for (src, dst) in preferred_mappings {
            terms.insert(src.to_string(), dst.to_string());
        }

        Self { terms }
    }
}

impl Glossary {
    /// Stable cryptographic signature of this glossary (used to isolate SQLite cache entries).
    pub fn signature(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"glossary-v3:");
        for (k, v) in &self.terms {
            hasher.update(k.as_bytes());
            hasher.update(&[0]);
            hasher.update(v.as_bytes());
            hasher.update(&[1]);
        }
        let hex = hasher.finalize().to_hex();
        hex[..16].to_string()
    }

    /// Merge an external wordlist/glossary file (`.tsv`/`.txt` or `.toml`) into this glossary.
    /// TSV/TXT format: `source_term<TAB>preferred_translation` or single-column `term` (kept verbatim).
    pub fn merge_file(&mut self, path: &Path) -> Result<usize> {
        const MAX_GLOSSARY_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB OOM safeguard
        let meta = fs::metadata(path)
            .with_context(|| format!("Failed to inspect glossary file {}", path.display()))?;
        if !meta.is_file() {
            anyhow::bail!("Glossary path is not a regular file: {}", path.display());
        }
        if meta.len() > MAX_GLOSSARY_BYTES {
            anyhow::bail!(
                "Glossary file {} is too large ({:.1} MB, max 16 MB)",
                path.display(),
                meta.len() as f64 / (1024.0 * 1024.0)
            );
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read glossary file {}", path.display()))?;
        let mut added = 0usize;

        if path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("toml"))
            .unwrap_or(false)
        {
            let parsed: Glossary = toml::from_str(&raw)
                .with_context(|| format!("Invalid TOML glossary in {}", path.display()))?;
            for (k, v) in parsed.terms {
                self.terms.insert(k, v);
                added += 1;
            }
        } else {
            for line in raw.lines() {
                let l = line.trim();
                if l.is_empty() || l.starts_with('#') {
                    continue;
                }
                if let Some((src, dst)) = l.split_once('\t') {
                    let s = src.trim();
                    let d = dst.trim();
                    if !s.is_empty() && !d.is_empty() {
                        self.terms.insert(s.to_string(), d.to_string());
                        added += 1;
                    }
                } else {
                    self.terms.insert(l.to_string(), l.to_string());
                    added += 1;
                }
            }
        }
        Ok(added)
    }
}

#[derive(Debug, Clone)]
pub struct FontPaths {
    pub serif: PathBuf,
    pub serif_bold: PathBuf,
    pub serif_italic: PathBuf,
    pub sans: PathBuf,
    pub sans_bold: PathBuf,
    pub mono: PathBuf,
}

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub root: PathBuf,
    pub config_file: PathBuf,
    pub glossary_file: PathBuf,
    pub cache_db: PathBuf,
    pub lib_dir: PathBuf,
    pub models_dir: PathBuf,
}

impl AppPaths {
    pub fn resolve() -> Result<Self> {
        let root = if let Ok(custom) = std::env::var("PDFTRANS_HOME") {
            PathBuf::from(custom)
        } else {
            let home = std::env::var("HOME").context("HOME environment variable not set")?;
            PathBuf::from(home).join(".pdftrans")
        };

        Ok(Self {
            config_file: root.join("config.toml"),
            glossary_file: root.join("glossary.toml"),
            cache_db: root.join("cache.db"),
            lib_dir: root.join("lib"),
            models_dir: root.join("models"),
            root,
        })
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        fs::create_dir_all(&self.lib_dir)?;
        fs::create_dir_all(&self.models_dir)?;
        Ok(())
    }

    pub fn load_or_init_config(&self) -> Result<AppConfig> {
        self.ensure_dirs()?;
        if self.config_file.exists() {
            let raw = fs::read_to_string(&self.config_file)
                .with_context(|| format!("Failed to read {}", self.config_file.display()))?;
            let mut cfg: AppConfig = toml::from_str(&raw)
                .with_context(|| format!("Invalid TOML in {}", self.config_file.display()))?;
            cfg.intra_threads = cfg.intra_threads.max(1);
            cfg.min_font_scale = if cfg.min_font_scale.is_finite() {
                cfg.min_font_scale.clamp(0.45, 1.0)
            } else {
                0.68
            };
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let has_secret = cfg.gemini_api_key.is_some()
                    || cfg.groq_api_key.is_some()
                    || cfg.openrouter_api_key.is_some()
                    || cfg.openai_api_key.is_some();
                if has_secret {
                    if let Ok(meta) = fs::metadata(&self.config_file) {
                        if meta.permissions().mode() & 0o077 != 0 {
                            let _ = fs::set_permissions(
                                &self.config_file,
                                fs::Permissions::from_mode(0o600),
                            );
                        }
                    }
                }
            }
            Ok(cfg)
        } else {
            let cfg = AppConfig::default();
            let raw = toml::to_string_pretty(&cfg)?;
            fs::write(&self.config_file, raw)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&self.config_file, fs::Permissions::from_mode(0o600));
            }
            Ok(cfg)
        }
    }

    pub fn load_or_init_glossary(&self) -> Result<Glossary> {
        self.ensure_dirs()?;
        let mut g = Glossary::default();
        if self.glossary_file.exists() {
            let raw = fs::read_to_string(&self.glossary_file)
                .with_context(|| format!("Failed to read {}", self.glossary_file.display()))?;
            let user_g: Glossary = toml::from_str(&raw)
                .with_context(|| format!("Invalid TOML in {}", self.glossary_file.display()))?;
            for (k, v) in user_g.terms {
                g.terms.insert(k, v);
            }
        } else {
            let raw = toml::to_string_pretty(&g)?;
            fs::write(&self.glossary_file, raw)?;
        }
        Ok(g)
    }

    pub fn pdfium_lib_path(&self) -> PathBuf {
        if let Ok(p) = std::env::var("PDFIUM_LIB_PATH") {
            return PathBuf::from(p);
        }
        self.lib_dir.join("libpdfium.so")
    }

    pub fn ort_lib_path(&self) -> PathBuf {
        if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
            return PathBuf::from(p);
        }
        self.lib_dir.join("libonnxruntime.so")
    }

    pub fn model_dir(&self, model_name: &str) -> Result<PathBuf> {
        validate_model_name(model_name)?;
        Ok(self.models_dir.join(model_name))
    }

    pub fn yolo_model_path(&self) -> PathBuf {
        self.models_dir
            .join("doclayout-yolo")
            .join("doclayout_yolo_docstructbench_imgsz1024.onnx")
    }
}

fn find_first_existing(candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let p = Path::new(c);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

pub fn resolve_fonts(cfg: &AppConfig) -> Result<FontPaths> {
    let serif = cfg
        .font_serif
        .clone()
        .or_else(|| {
            find_first_existing(&[
                "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
                "/usr/share/fonts/noto/NotoSerif-Regular.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            ])
        })
        .context("No Latin Serif TTF font found (install fonts-noto or fonts-liberation, or set font_serif in ~/.pdftrans/config.toml)")?;

    let serif_bold = cfg
        .font_serif_bold
        .clone()
        .or_else(|| {
            find_first_existing(&[
                "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf",
                "/usr/share/fonts/noto/NotoSerif-Bold.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            ])
        })
        .unwrap_or_else(|| serif.clone());

    let serif_italic = cfg
        .font_serif_italic
        .clone()
        .or_else(|| {
            find_first_existing(&[
                "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf",
                "/usr/share/fonts/noto/NotoSerif-Italic.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
            ])
        })
        .unwrap_or_else(|| serif.clone());

    let sans = cfg
        .font_sans
        .clone()
        .or_else(|| {
            find_first_existing(&[
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ])
        })
        .unwrap_or_else(|| serif.clone());

    let sans_bold = cfg
        .font_sans_bold
        .clone()
        .or_else(|| {
            find_first_existing(&[
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ])
        })
        .unwrap_or_else(|| sans.clone());

    let mono = cfg
        .font_mono
        .clone()
        .or_else(|| {
            find_first_existing(&[
                "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
                "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            ])
        })
        .unwrap_or_else(|| sans.clone());

    Ok(FontPaths {
        serif,
        serif_bold,
        serif_italic,
        sans,
        sans_bold,
        mono,
    })
}

/// Validates that a model preset / folder name is a single safe path component
/// (prevents path traversal like `../../etc` or absolute path override via `-e`).
pub fn validate_model_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.starts_with('.')
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.chars().any(|c| c.is_control())
    {
        anyhow::bail!(
            "Invalid model name '{name}': must be a single folder name (use --model-dir for arbitrary paths)"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_model_name;

    #[test]
    fn validate_model_name_blocks_path_traversal() {
        assert!(validate_model_name("opus-mt-en-id").is_ok());
        assert!(validate_model_name("nllb-en-id-finetuned").is_ok());
        assert!(validate_model_name("../etc").is_err());
        assert!(validate_model_name("/tmp/evil").is_err());
        assert!(validate_model_name(".hidden").is_err());
        assert!(validate_model_name("foo/bar").is_err());
    }
}
