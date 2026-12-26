//! Strict environment sanitization and secret scrubbing for confined eval kernels (`R19`, `CS-54`).
//!
//! Confined kernels NEVER inherit the host process's environment. Instead, this module constructs a
//! minimal allowlist-only baseline and passes every caller-provided override through:
//! 1. Sandbox-protected variable rejection (`HOME`, `PATH`, `TMPDIR`, `OMS_EVAL_*`, ...).
//! 2. Code-loading / dynamic-linker / interpreter-preload hook rejection (`LD_*`, `DYLD_*`,
//!    `PYTHONSTARTUP`, `PYTHONPATH`, `NODE_OPTIONS`, ...).
//! 3. Secret / credential / token / cloud-auth name AND value scrubbing (`R19`).

use std::{collections::BTreeMap, fmt, path::Path};

use oms_confinement::{CHILD_LOCALE, default_search_path, system_variables};

/// Uppercase substrings that indicate a secret, credential, API key, or auth token variable name.
const SECRET_NAME_SUBSTRINGS: &[&str] = &[
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "PRIVATE_KEY",
    "SIGNING_KEY",
    "MASTER_KEY",
    "ENCRYPTION_KEY",
    "CLIENT_KEY",
    "AUTH_KEY",
    "CREDENTIAL",
    "CRED_",
    "BEARER",
    "COOKIE",
    "SESSION_KEY",
    "SESSION_ID",
    "DATABASE_URL",
    "DB_URL",
    "REDIS_URL",
    "MONGO_URI",
    "CONNECTION_STRING",
    "SENTRY_DSN",
    "WEBHOOK_URL",
    "SSH_AUTH_SOCK",
    "SSH_AGENT",
    "GPG_AGENT",
    "KUBECONFIG",
    "DOCKER_AUTH",
    "NETRC",
    "NPMRC",
    "PYPIRC",
    "AWS_SESSION",
    "AWS_SECRET",
    "AWS_ACCESS",
    "AZURE_CLIENT",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "XAI_",
    "OPENROUTER_",
    "GITHUB_",
    "GITLAB_",
    "GH_TOKEN",
    "STRIPE_",
    "TWILIO_",
    "SENDGRID_",
    "SLACK_",
    "BRAVE_API",
    "TAVILY_",
    "EXA_API",
    "PERPLEXITY_",
    "FIRECRAWL_",
    "KAGI_",
    "OMS_SECRET",
    "OMS_AUTH",
    "OMS_API",
];

/// Exact uppercase variable names always treated as secrets (`R19`).
const SECRET_EXACT_NAMES: &[&str] = &[
    "AUTHORIZATION",
    "PROXY_AUTHORIZATION",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NPM_TOKEN",
    "PYPI_TOKEN",
    "CARGO_REGISTRY_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "VAULT_TOKEN",
    "CONSUL_HTTP_TOKEN",
    "NOMAD_TOKEN",
];

/// High-confidence secret value prefixes scrubbed even if stored under an innocuous key name.
const SECRET_VALUE_PREFIXES: &[&str] = &[
    "sk-",
    "sk_live_",
    "sk_test_",
    "rk_live_",
    "rk_test_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxr-",
    "AKIA",
    "ASIA",
    "AIza",
    "Bearer ",
    "Basic ",
    "-----BEGIN ",
];

/// Returns `true` if `name` is a secret, credential, token, or provider/cloud auth variable (`R19`).
pub fn is_secret_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if SECRET_EXACT_NAMES.contains(&upper.as_str()) {
        return true;
    }
    if upper.ends_with("_KEY")
        || upper.ends_with("_AUTH")
        || upper.ends_with("_PASS")
        || upper.ends_with("_PWD")
        || upper.ends_with("_DSN")
        || upper.ends_with("_JWT")
    {
        return true;
    }
    SECRET_NAME_SUBSTRINGS
        .iter()
        .any(|needle| upper.contains(needle))
}

/// Returns `true` if `value` starts with or embeds a high-confidence credential marker (`R19`).
pub fn looks_like_secret_value(value: &str) -> bool {
    let trimmed = value.trim();
    if SECRET_VALUE_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
    {
        return true;
    }
    // Reject embedded URL credentials (`scheme://user:pass@host`) in environment values.
    if let Some((_, after_scheme)) = trimmed.split_once("://") {
        let authority = after_scheme
            .split(['/', '?', '#'])
            .next()
            .unwrap_or_default();
        if let Some((userinfo, _)) = authority.split_once('@') {
            if userinfo.contains(':') {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if `name` can trigger dynamic library injection, interpreter preload hooks,
/// or startup code execution.
pub fn is_code_loading_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || upper.starts_with("BASH_FUNC_")
        || upper.starts_with("GIT_CONFIG_")
    {
        return true;
    }
    matches!(
        upper.as_str(),
        "PYTHONSTARTUP"
            | "PYTHONPATH"
            | "PYTHONHOME"
            | "PYTHONINSPECT"
            | "PYTHONUSERBASE"
            | "PYTHONBREAKPOINT"
            | "PYTHONMALLOC"
            | "PYTHONDEVMODE"
            | "__PYVENV_LAUNCHER__"
            | "NODE_OPTIONS"
            | "NODE_PATH"
            | "NODE_EXTRA_CA_CERTS"
            | "NODE_REDIRECT_WARNINGS"
            | "BASH_ENV"
            | "ENV"
            | "ZDOTDIR"
            | "PROMPT_COMMAND"
            | "SHELLOPTS"
            | "BASHOPTS"
            | "GCONV_PATH"
            | "GETCONF_DIR"
            | "HOSTALIASES"
            | "LOCALDOMAIN"
            | "LOCPATH"
            | "MALLOC_TRACE"
            | "NLSPATH"
            | "RES_OPTIONS"
            | "RESOLV_HOST_CONF"
            | "LIBPATH"
            | "SHLIB_PATH"
            | "GLIBC_TUNABLES"
            | "OPENSSL_CONF"
            | "OPENSSL_ENGINES"
            | "OPENSSL_MODULES"
            | "SSL_CERT_FILE"
            | "SSL_CERT_DIR"
    )
}

/// Returns `true` if `name` controls core sandbox directories, locale, search path, or kernel guards.
pub fn is_sandbox_protected_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.starts_with("OMS_EVAL_")
        || matches!(
            upper.as_str(),
            "HOME"
                | "PATH"
                | "TMPDIR"
                | "TMP"
                | "TEMP"
                | "LANG"
                | "LC_ALL"
                | "PYTHONDONTWRITEBYTECODE"
                | "PYTHONUNBUFFERED"
                | "PYTHONIOENCODING"
                | "PYTHONNOUSERSITE"
        )
}

/// Sanitized environment ready for [`oms_confinement::ConfinementPolicy::with_allowed_env`].
///
/// Implements a redacted [`fmt::Debug`] so values can never leak into logs or error traces (`CS-54`).
#[derive(Clone, PartialEq, Eq)]
pub struct SanitizedEnv {
    entries: Vec<(String, String)>,
    scrubbed_keys: Vec<String>,
}

impl SanitizedEnv {
    /// Borrow the finalized `(key, value)` environment allowlist.
    pub fn entries(&self) -> &[(String, String)] {
        &self.entries
    }

    /// Consume and return the finalized `(key, value)` pairs.
    pub fn into_entries(self) -> Vec<(String, String)> {
        self.entries
    }

    /// Names (never values) of caller-supplied variables that were scrubbed or rejected.
    pub fn scrubbed_keys(&self) -> &[String] {
        &self.scrubbed_keys
    }
}

impl fmt::Debug for SanitizedEnv {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<&str> = self.entries.iter().map(|(key, _)| key.as_str()).collect();
        formatter
            .debug_struct("SanitizedEnv")
            .field("entry_keys", &keys)
            .field("scrubbed_keys", &self.scrubbed_keys)
            .finish()
    }
}

/// Parameters for constructing a minimal sanitized environment for a confined eval kernel.
#[derive(Debug, Clone, Copy)]
pub struct SanitizedEnvSpec<'spec> {
    pub workspace_dir: &'spec Path,
    pub private_temp_dir: &'spec Path,
    pub max_read_file_bytes: usize,
    pub max_output_bytes: usize,
}

/// Build an allowlist-first sanitized environment for a confined eval kernel subprocess.
///
/// Host environment variables are never copied wholesale; only deterministic locale, search path,
/// private sandbox directories, Python/Node safety flags, minimal non-secret OS variables, and
/// explicitly vetted non-secret `extra_env` pairs are admitted.
pub fn build_sanitized_env(
    spec: SanitizedEnvSpec<'_>,
    extra_env: &[(String, String)],
) -> SanitizedEnv {
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    let mut scrubbed_keys: Vec<String> = Vec::new();

    // Minimal OS-required system variables (e.g. SystemRoot on Windows, TMPDIR overridden below).
    for (key, value) in system_variables() {
        if !is_secret_env_name(&key)
            && !is_code_loading_env_name(&key)
            && !looks_like_secret_value(&value)
        {
            map.insert(key, value);
        }
    }

    let private_temp = spec.private_temp_dir.to_string_lossy().into_owned();
    let workspace = spec.workspace_dir.to_string_lossy().into_owned();

    // Deterministic baseline variables.
    map.insert("LANG".to_owned(), CHILD_LOCALE.to_owned());
    map.insert("LC_ALL".to_owned(), CHILD_LOCALE.to_owned());
    map.insert("PATH".to_owned(), default_search_path());
    map.insert("HOME".to_owned(), private_temp.clone());
    map.insert("TMPDIR".to_owned(), private_temp.clone());
    map.insert("TMP".to_owned(), private_temp.clone());
    map.insert("TEMP".to_owned(), private_temp);
    map.insert("NO_COLOR".to_owned(), "1".to_owned());
    map.insert("PYTHONDONTWRITEBYTECODE".to_owned(), "1".to_owned());
    map.insert("PYTHONUNBUFFERED".to_owned(), "1".to_owned());
    map.insert("PYTHONIOENCODING".to_owned(), "utf-8".to_owned());
    map.insert("PYTHONNOUSERSITE".to_owned(), "1".to_owned());
    // Point OpenSSL at `/dev/null` on Unix so confined interpreters (notably Node.js linked
    // against OpenSSL 3) do not abort during startup when OS confinement denies `/etc/ssl/openssl.cnf`
    // with `EACCES`. Caller-provided `OPENSSL_CONF` values remain scrubbed via `is_code_loading_env_name`.
    #[cfg(unix)]
    map.insert("OPENSSL_CONF".to_owned(), "/dev/null".to_owned());
    map.insert("OMS_EVAL_WORKSPACE".to_owned(), workspace);
    map.insert(
        "OMS_EVAL_MAX_READ_BYTES".to_owned(),
        spec.max_read_file_bytes.to_string(),
    );
    map.insert(
        "OMS_EVAL_MAX_OUTPUT_BYTES".to_owned(),
        spec.max_output_bytes.to_string(),
    );

    // Filter caller-supplied extras strictly; record only scrubbed key names.
    for (key, value) in extra_env {
        if key.is_empty()
            || key.contains('=')
            || key.contains('\0')
            || value.contains('\0')
            || is_sandbox_protected_env_name(key)
            || is_code_loading_env_name(key)
            || is_secret_env_name(key)
            || looks_like_secret_value(value)
        {
            if !key.is_empty() && !scrubbed_keys.iter().any(|existing| existing == key) {
                scrubbed_keys.push(key.clone());
            }
            continue;
        }
        map.insert(key.clone(), value.clone());
    }

    SanitizedEnv {
        entries: map.into_iter().collect(),
        scrubbed_keys,
    }
}
