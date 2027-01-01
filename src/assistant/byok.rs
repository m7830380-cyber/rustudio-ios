//! Bring-Your-Own-Key (BYOK) LLM providers for Rustudio AI Assistant.
//!
//! Supports:
//! - Anthropic Messages API (`claude-sonnet-4-6`, `claude-opus-4-6`, `claude-haiku-4-5`, or any custom model)
//! - OpenAI & multiple OpenAI-compatible providers (Chat Completions `/chat/completions` and Responses `/responses`)
//! - Google Gemini (`gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-3-flash-preview`, or any custom model)
//!
//! Works on BOTH native desktop (`ureq` streaming) and browser `wasm32` (`window.fetch` SSE streaming).
//! API keys are persisted separately from chat threads (with `0600` permissions on Unix) and never logged.

use std::collections::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};

use rustudio_account::assistant::{
    ApiMessage, ContentBlock, StreamEvent, StreamMetadata, ToolDefinition,
};

pub const LOWER_INFERENCE_REFERRAL_URL: &str = "https://lowerinference.com/r/gse3zysh";
pub const LOWER_INFERENCE_BASE_URL: &str = "https://api.lowerinference.com/v1";

pub const ANTIGRAVITY_DEFAULT_ENDPOINT: &str = "https://daily-cloudcode-pa.googleapis.com";
pub const ANTIGRAVITY_LEGACY_ENDPOINT: &str = "https://cloudcode-pa.googleapis.com";
pub const ANTIGRAVITY_SANDBOX_ENDPOINT: &str = "https://daily-cloudcode-pa.sandbox.googleapis.com";
pub const ANTIGRAVITY_FALLBACK_ENDPOINTS: &[&str] = &[
    "https://daily-cloudcode-pa.googleapis.com",
    "https://cloudcode-pa.googleapis.com",
];
pub const ANTIGRAVITY_DEFAULT_MODEL: &str = "gemini-4-hydrogen-high";
pub const ANTIGRAVITY_USER_AGENT: &str =
    "antigravity/hub/2.43.1 (aidev_client; os_type=darwin; arch=arm64; cl=1051944599)";
pub const ANTIGRAVITY_API_CLIENT: &str = "gl-node/22.17.0";
pub const ANTIGRAVITY_CLIENT_METADATA: &str =
    r#"{"ideType":"ANTIGRAVITY","platform":"PLATFORM_UNSPECIFIED","pluginType":"GEMINI"}"#;
pub const ANTIGRAVITY_DEFAULT_PROXY: &str = "http://7Hd1sc:4w4D8z@181.177.103.130:9711";
pub const ANTIGRAVITY_DEFAULT_CLIENT_ID: &str =
    "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com";
pub const ANTIGRAVITY_REDIRECT_URI: &str = "http://localhost:51121/oauth-callback";
pub const ANTIGRAVITY_OAUTH_SCOPES: &str =
    "https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/userinfo.profile openid";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssistantProvider {
    #[default]
    Antigravity,
    Roblox,
    Anthropic,
    OpenAI,
    Gemini,
    Custom,
}

impl AssistantProvider {
    pub const ALL: [Self; 6] = [
        Self::Antigravity,
        Self::Roblox,
        Self::Anthropic,
        Self::OpenAI,
        Self::Gemini,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Antigravity => "Antigravity",
            Self::Roblox => "Roblox",
            Self::Anthropic => "Anthropic",
            Self::OpenAI => "OpenAI",
            Self::Gemini => "Gemini",
            Self::Custom => "OpenAI-Compatible",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Antigravity => "Antigravity (Google OAuth)",
            Self::Roblox => "Roblox Assistant",
            Self::Anthropic => "Anthropic",
            Self::OpenAI => "OpenAI / Compatible",
            Self::Gemini => "Google Gemini",
            Self::Custom => "OpenAI-Compatible Provider",
        }
    }

    pub fn env_var(self) -> Option<&'static str> {
        match self {
            Self::Antigravity | Self::Roblox | Self::Custom => None,
            Self::Anthropic => Some("ANTHROPIC_API_KEY"),
            Self::OpenAI => Some("OPENAI_API_KEY"),
            Self::Gemini => Some("GEMINI_API_KEY"),
        }
    }

    pub fn is_byok(self) -> bool {
        !matches!(self, Self::Roblox)
    }

    pub fn is_antigravity(self) -> bool {
        matches!(self, Self::Antigravity)
    }
}

/// Identifies a specific configured BYOK provider (either a built-in provider or a
/// user-added OpenAI-compatible provider by its stable ID).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProviderKey {
    Antigravity,
    Anthropic,
    OpenAI,
    Gemini,
    Custom(String),
}

impl ProviderKey {
    pub fn provider_kind(&self) -> AssistantProvider {
        match self {
            Self::Antigravity => AssistantProvider::Antigravity,
            Self::Anthropic => AssistantProvider::Anthropic,
            Self::OpenAI => AssistantProvider::OpenAI,
            Self::Gemini => AssistantProvider::Gemini,
            Self::Custom(_) => AssistantProvider::Custom,
        }
    }
}

/// Wire API format for OpenAI and OpenAI-compatible endpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApiMode {
    #[default]
    ChatCompletions,
    Responses,
}

impl OpenAiApiMode {
    pub const ALL: [Self; 2] = [Self::ChatCompletions, Self::Responses];

    pub fn label(self) -> &'static str {
        match self {
            Self::ChatCompletions => "Chat Completions (/chat/completions)",
            Self::Responses => "Responses (/responses)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::ChatCompletions => "Chat Completions",
            Self::Responses => "Responses",
        }
    }

    pub fn endpoint_suffix(self) -> &'static str {
        match self {
            Self::ChatCompletions => "/chat/completions",
            Self::Responses => "/responses",
        }
    }
}

/// Reasoning / thinking effort level requested from supporting models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    #[default]
    Auto,
    Off,
    Low,
    Medium,
    High,
    Max,
}

impl ReasoningEffort {
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Off,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Max,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Max => "Max",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Med",
            Self::High => "High",
            Self::Max => "Max",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Auto => "Use the model's default reasoning",
            Self::Off => "Disable thinking / reasoning",
            Self::Low => "Fast replies with light reasoning",
            Self::Medium => "Balanced reasoning depth and speed",
            Self::High => "Deeper reasoning for harder tasks",
            Self::Max => "Maximum reasoning effort (where supported)",
        }
    }
}

/// A user-defined OpenAI-compatible provider entry (e.g., OpenRouter, DeepSeek, Ollama, vLLM).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomOpenAiProvider {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub api_mode: OpenAiApiMode,
}

impl Default for CustomOpenAiProvider {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            base_url: String::new(),
            api_key: String::new(),
            model: String::new(),
            api_mode: OpenAiApiMode::ChatCompletions,
        }
    }
}

impl CustomOpenAiProvider {
    pub fn display_name(&self) -> String {
        let trimmed = self.name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
        let url = self.base_url.trim();
        if !url.is_empty() {
            let no_scheme = url
                .strip_prefix("https://")
                .or_else(|| url.strip_prefix("http://"))
                .unwrap_or(url);
            if let Some(host) = no_scheme.split('/').next().filter(|h| !h.is_empty()) {
                return host.to_string();
            }
        }
        "OpenAI-Compatible".to_string()
    }
}

/// Normalizes an OpenAI-compatible base URL, stripping trailing slashes and any pasted
/// `/chat/completions` or `/responses` suffix so both requests and `/models` resolve cleanly.
pub fn normalize_openai_base_url(raw: &str) -> String {
    let mut s = raw.trim().trim_end_matches('/').to_string();
    for suffix in ["/chat/completions", "/responses"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim_end_matches('/').to_string();
            break;
        }
    }
    if s.is_empty() {
        "https://api.openai.com/v1".to_string()
    } else {
        s
    }
}

fn is_local_openai_url(base_url: &str, allow_any_http: bool) -> bool {
    let base = base_url.trim().to_ascii_lowercase();
    if base.starts_with("http://localhost")
        || base.starts_with("http://127.0.0.1")
        || base.starts_with("http://[::1]")
        || base.starts_with("http://0.0.0.0")
        || base.starts_with("http://10.")
        || base.starts_with("http://192.168.")
        || base.starts_with("http://172.")
    {
        return true;
    }
    allow_any_http && base.starts_with("http://")
}

/// One model discovered dynamically from a provider's `/models` endpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOption {
    pub id: String,
    pub display_name: String,
    #[serde(default)]
    pub context_window: Option<u64>,
}

/// Best-known context window (tokens) for a provider + model ID when `/models` does not report one.
pub fn known_context_window(provider: AssistantProvider, model: &str) -> u64 {
    let m = model.trim().to_ascii_lowercase();
    match provider {
        AssistantProvider::Antigravity => {
            if m.contains("claude") {
                200_000
            } else {
                1_048_576
            }
        }
        AssistantProvider::Roblox => 128_000,
        AssistantProvider::Anthropic => {
            if m.contains("1m") {
                1_000_000
            } else {
                200_000
            }
        }
        AssistantProvider::Gemini => {
            if m.contains("1.5-pro") {
                2_097_152
            } else {
                1_048_576
            }
        }
        AssistantProvider::OpenAI | AssistantProvider::Custom => {
            if m.contains("gpt-4.1") {
                1_047_576
            } else if m.contains("gpt-5") {
                400_000
            } else if m.starts_with("o1")
                || m.starts_with("o3")
                || m.starts_with("o4")
                || m.contains("/o1")
                || m.contains("/o3")
                || m.contains("/o4")
            {
                200_000
            } else if m.contains("claude") {
                200_000
            } else if m.contains("gemini") {
                1_048_576
            } else if m.contains("deepseek") {
                128_000
            } else if m.contains("gpt-4o") || m.contains("gpt-4-turbo") {
                128_000
            } else if m.contains("qwen") || m.contains("llama-3") || m.contains("mistral") {
                131_072
            } else if m.starts_with("gpt-4") {
                8_192
            } else {
                128_000
            }
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_antigravity_proxy() -> String {
    ANTIGRAVITY_DEFAULT_PROXY.to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ByokConfig {
    pub provider: AssistantProvider,
    pub antigravity_access_token: String,
    pub antigravity_refresh_token: String,
    pub antigravity_token_expiry_ms: u64,
    pub antigravity_project_id: String,
    pub antigravity_email: String,
    pub antigravity_model: String,
    pub antigravity_endpoint: String,
    #[serde(default = "default_antigravity_proxy")]
    pub antigravity_proxy: String,
    #[serde(default = "default_true")]
    pub antigravity_proxy_enabled: bool,
    pub antigravity_client_id: String,
    pub antigravity_client_secret: String,
    pub anthropic_api_key: String,
    pub anthropic_model: String,
    pub openai_api_key: String,
    pub openai_model: String,
    pub openai_base_url: String,
    pub openai_api_mode: OpenAiApiMode,
    pub gemini_api_key: String,
    pub gemini_model: String,
    pub active_custom_provider_id: String,
    pub custom_providers: Vec<CustomOpenAiProvider>,
    pub reasoning_effort: ReasoningEffort,
    /// When true, the `shell` tool uses the native jailbreak/host POSIX shell
    /// (`/var/jb/bin/sh` or `/bin/sh`) with automatic fallback to the built-in ARM64 mini-shell.
    #[serde(default)]
    pub shell_use_host_shell: bool,
    /// Optional explicit host shell binary path (empty = auto-detect `/var/jb/usr/bin/bash`, `/var/jb/bin/sh`, `/bin/sh`).
    #[serde(default)]
    pub shell_host_path: String,
    /// User-configured external HTTP/SSE MCP servers (e.g. local Procursus/iSH or remote REA server).
    #[serde(default)]
    pub external_mcp_servers: Vec<super::ext_mcp::ExternalMcpServer>,
}

impl Default for ByokConfig {
    fn default() -> Self {
        Self {
            provider: AssistantProvider::Antigravity,
            antigravity_access_token: String::new(),
            antigravity_refresh_token: String::new(),
            antigravity_token_expiry_ms: 0,
            antigravity_project_id: String::new(),
            antigravity_email: String::new(),
            antigravity_model: ANTIGRAVITY_DEFAULT_MODEL.into(),
            antigravity_endpoint: ANTIGRAVITY_DEFAULT_ENDPOINT.into(),
            antigravity_proxy: ANTIGRAVITY_DEFAULT_PROXY.into(),
            antigravity_proxy_enabled: true,
            antigravity_client_id: ANTIGRAVITY_DEFAULT_CLIENT_ID.into(),
            antigravity_client_secret: String::new(),
            anthropic_api_key: String::new(),
            anthropic_model: String::new(),
            openai_api_key: String::new(),
            openai_model: String::new(),
            openai_base_url: "https://api.openai.com/v1".into(),
            openai_api_mode: OpenAiApiMode::ChatCompletions,
            gemini_api_key: String::new(),
            gemini_model: String::new(),
            active_custom_provider_id: String::new(),
            custom_providers: Vec::new(),
            reasoning_effort: ReasoningEffort::Auto,
            shell_use_host_shell: false,
            shell_host_path: String::new(),
            external_mcp_servers: Vec::new(),
        }
    }
}

impl ByokConfig {
    pub fn active_provider_key(&self) -> Option<ProviderKey> {
        match self.provider {
            AssistantProvider::Antigravity => Some(ProviderKey::Antigravity),
            AssistantProvider::Roblox => None,
            AssistantProvider::Anthropic => Some(ProviderKey::Anthropic),
            AssistantProvider::OpenAI => Some(ProviderKey::OpenAI),
            AssistantProvider::Gemini => Some(ProviderKey::Gemini),
            AssistantProvider::Custom => {
                if !self.active_custom_provider_id.is_empty()
                    && self
                        .custom_providers
                        .iter()
                        .any(|p| p.id == self.active_custom_provider_id)
                {
                    Some(ProviderKey::Custom(self.active_custom_provider_id.clone()))
                } else {
                    self.custom_providers
                        .first()
                        .map(|p| ProviderKey::Custom(p.id.clone()))
                }
            }
        }
    }

    pub fn all_byok_keys(&self) -> Vec<ProviderKey> {
        let mut keys = vec![
            ProviderKey::Antigravity,
            ProviderKey::Anthropic,
            ProviderKey::OpenAI,
            ProviderKey::Gemini,
        ];
        for p in &self.custom_providers {
            if !p.id.is_empty() {
                keys.push(ProviderKey::Custom(p.id.clone()));
            }
        }
        keys
    }

    pub fn effective_antigravity_endpoint(&self) -> String {
        let trimmed = self.antigravity_endpoint.trim().trim_end_matches('/');
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case(ANTIGRAVITY_LEGACY_ENDPOINT)
            || trimmed.eq_ignore_ascii_case(ANTIGRAVITY_SANDBOX_ENDPOINT)
        {
            ANTIGRAVITY_DEFAULT_ENDPOINT.to_string()
        } else {
            trimmed.to_string()
        }
    }

    pub fn effective_antigravity_proxy(&self) -> Option<String> {
        if !self.antigravity_proxy_enabled {
            return None;
        }
        let trimmed = self.antigravity_proxy.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("socks5://")
            || lower.starts_with("socks4://")
            || lower.starts_with("socks://")
        {
            Some(trimmed.to_string())
        } else {
            Some(format!("http://{trimmed}"))
        }
    }

    pub fn effective_antigravity_client_id(&self) -> String {
        let trimmed = self.antigravity_client_id.trim();
        if trimmed.is_empty() {
            ANTIGRAVITY_DEFAULT_CLIENT_ID.to_string()
        } else {
            trimmed.to_string()
        }
    }

    pub fn clear_antigravity_auth(&mut self) {
        self.antigravity_access_token.clear();
        self.antigravity_refresh_token.clear();
        self.antigravity_token_expiry_ms = 0;
        self.antigravity_project_id.clear();
        self.antigravity_email.clear();
    }

    pub fn custom_provider(&self, id: &str) -> Option<&CustomOpenAiProvider> {
        self.custom_providers.iter().find(|p| p.id == id)
    }

    pub fn custom_provider_mut(&mut self, id: &str) -> Option<&mut CustomOpenAiProvider> {
        self.custom_providers.iter_mut().find(|p| p.id == id)
    }

    pub fn add_custom_provider(&mut self) -> String {
        let mut next = self.custom_providers.len() + 1;
        let id = loop {
            let cand = format!("custom-{next}");
            if !self.custom_providers.iter().any(|p| p.id == cand) {
                break cand;
            }
            next += 1;
        };
        self.custom_providers.push(CustomOpenAiProvider {
            id: id.clone(),
            name: format!("Custom Provider {next}"),
            base_url: String::new(),
            api_key: String::new(),
            model: String::new(),
            api_mode: OpenAiApiMode::ChatCompletions,
        });
        id
    }

    /// Returns `true` if LowerInference is already configured as the OpenAI base
    /// URL or as one of the custom OpenAI-compatible providers.
    pub fn has_lower_inference_provider(&self) -> bool {
        self.openai_base_url
            .to_ascii_lowercase()
            .contains("lowerinference.com")
            || self.custom_providers.iter().any(|p| {
                p.base_url
                    .to_ascii_lowercase()
                    .contains("lowerinference.com")
            })
    }

    /// Adds a pre-filled LowerInference OpenAI-compatible provider entry (or
    /// returns the existing entry's ID if one already points to lowerinference.com).
    pub fn add_lower_inference_provider(&mut self) -> String {
        if let Some(existing) = self.custom_providers.iter().find(|p| {
            p.base_url
                .to_ascii_lowercase()
                .contains("lowerinference.com")
        }) {
            return existing.id.clone();
        }
        let id = if !self.custom_providers.iter().any(|p| p.id == "lowerinference") {
            "lowerinference".to_string()
        } else {
            let mut next = 2usize;
            loop {
                let cand = format!("lowerinference-{next}");
                if !self.custom_providers.iter().any(|p| p.id == cand) {
                    break cand;
                }
                next += 1;
            }
        };
        self.custom_providers.push(CustomOpenAiProvider {
            id: id.clone(),
            name: "LowerInference".into(),
            base_url: LOWER_INFERENCE_BASE_URL.into(),
            api_key: String::new(),
            model: String::new(),
            api_mode: OpenAiApiMode::ChatCompletions,
        });
        id
    }

    pub fn remove_custom_provider(&mut self, id: &str) {
        self.custom_providers.retain(|p| p.id != id);
        if self.provider == AssistantProvider::Custom && self.active_custom_provider_id == id {
            self.active_custom_provider_id.clear();
            if let Some(next_key) = self
                .all_byok_keys()
                .into_iter()
                .find(|k| self.has_credentials_for_key(k))
            {
                self.select_provider_key(Some(&next_key), None);
            } else {
                self.provider = AssistantProvider::Roblox;
            }
        }
    }

    pub fn select_provider_key(&mut self, key: Option<&ProviderKey>, model: Option<String>) {
        match key {
            None => {
                self.provider = AssistantProvider::Roblox;
            }
            Some(ProviderKey::Antigravity) => {
                self.provider = AssistantProvider::Antigravity;
                if let Some(m) = model {
                    self.antigravity_model = m;
                } else if self.antigravity_model.trim().is_empty() {
                    self.antigravity_model = ANTIGRAVITY_DEFAULT_MODEL.into();
                }
            }
            Some(ProviderKey::Anthropic) => {
                self.provider = AssistantProvider::Anthropic;
                if let Some(m) = model {
                    self.anthropic_model = m;
                }
            }
            Some(ProviderKey::OpenAI) => {
                self.provider = AssistantProvider::OpenAI;
                if let Some(m) = model {
                    self.openai_model = m;
                }
            }
            Some(ProviderKey::Gemini) => {
                self.provider = AssistantProvider::Gemini;
                if let Some(m) = model {
                    self.gemini_model = m;
                }
            }
            Some(ProviderKey::Custom(id)) => {
                self.provider = AssistantProvider::Custom;
                self.active_custom_provider_id = id.clone();
                if let Some(m) = model {
                    if let Some(p) = self.custom_provider_mut(id) {
                        p.model = m;
                    }
                }
            }
        }
    }

    pub fn active_provider_label(&self) -> String {
        match self.active_provider_key() {
            Some(key) => self.provider_label(&key),
            None => AssistantProvider::Roblox.label().to_string(),
        }
    }

    pub fn provider_label(&self, key: &ProviderKey) -> String {
        match key {
            ProviderKey::Antigravity => AssistantProvider::Antigravity.label().to_string(),
            ProviderKey::Anthropic => AssistantProvider::Anthropic.label().to_string(),
            ProviderKey::OpenAI => AssistantProvider::OpenAI.label().to_string(),
            ProviderKey::Gemini => AssistantProvider::Gemini.label().to_string(),
            ProviderKey::Custom(id) => self
                .custom_provider(id)
                .map(CustomOpenAiProvider::display_name)
                .unwrap_or_else(|| AssistantProvider::Custom.label().to_string()),
        }
    }

    pub fn active_model(&self) -> &str {
        match self.provider {
            AssistantProvider::Antigravity => {
                let m = self.antigravity_model.trim();
                if m.is_empty() {
                    ANTIGRAVITY_DEFAULT_MODEL
                } else {
                    m
                }
            }
            AssistantProvider::Roblox => "auto",
            AssistantProvider::Anthropic => self.anthropic_model.trim(),
            AssistantProvider::OpenAI => self.openai_model.trim(),
            AssistantProvider::Gemini => self.gemini_model.trim(),
            AssistantProvider::Custom => self
                .custom_provider(&self.active_custom_provider_id)
                .or_else(|| self.custom_providers.first())
                .map(|p| p.model.trim())
                .unwrap_or(""),
        }
    }

    pub fn model_for_key(&self, key: &ProviderKey) -> &str {
        match key {
            ProviderKey::Antigravity => {
                let m = self.antigravity_model.trim();
                if m.is_empty() {
                    ANTIGRAVITY_DEFAULT_MODEL
                } else {
                    m
                }
            }
            ProviderKey::Anthropic => self.anthropic_model.trim(),
            ProviderKey::OpenAI => self.openai_model.trim(),
            ProviderKey::Gemini => self.gemini_model.trim(),
            ProviderKey::Custom(id) => self
                .custom_provider(id)
                .map(|p| p.model.trim())
                .unwrap_or(""),
        }
    }

    pub fn set_model_for_key(&mut self, key: &ProviderKey, model: String) {
        match key {
            ProviderKey::Antigravity => self.antigravity_model = model,
            ProviderKey::Anthropic => self.anthropic_model = model,
            ProviderKey::OpenAI => self.openai_model = model,
            ProviderKey::Gemini => self.gemini_model = model,
            ProviderKey::Custom(id) => {
                if let Some(p) = self.custom_provider_mut(id) {
                    p.model = model;
                }
            }
        }
    }

    /// Whether `key` has a configured API key (or OAuth token / local OpenAI-compatible URL).
    pub fn has_credentials_for_key(&self, key: &ProviderKey) -> bool {
        match key {
            ProviderKey::Antigravity => {
                !self.antigravity_access_token.trim().is_empty()
                    || !self.antigravity_refresh_token.trim().is_empty()
            }
            ProviderKey::Anthropic | ProviderKey::Gemini => {
                self.effective_api_key_for_key(key).is_some()
            }
            ProviderKey::OpenAI => {
                self.effective_api_key_for_key(key).is_some()
                    || is_local_openai_url(&self.openai_base_url, false)
            }
            ProviderKey::Custom(id) => self.custom_provider(id).is_some_and(|p| {
                let has_url = !p.base_url.trim().is_empty();
                has_url
                    && (!p.api_key.trim().is_empty()
                        || is_local_openai_url(&p.base_url, true))
            }),
        }
    }

    /// Stable fingerprint of a provider's credentials + endpoint, used to detect key edits.
    pub fn credential_fingerprint_for_key(&self, key: &ProviderKey) -> String {
        let api_key = self.effective_api_key_for_key(key).unwrap_or_default();
        let tail: String = api_key.chars().rev().take(8).collect();
        match key {
            ProviderKey::Antigravity => {
                format!(
                    "ag|{}|{}|{}",
                    self.effective_antigravity_endpoint(),
                    self.antigravity_project_id.trim(),
                    tail
                )
            }
            ProviderKey::OpenAI => {
                format!(
                    "{}|{}|{}",
                    normalize_openai_base_url(&self.openai_base_url),
                    api_key.len(),
                    tail
                )
            }
            ProviderKey::Custom(id) => {
                let base = self
                    .custom_provider(id)
                    .map(|p| normalize_openai_base_url(&p.base_url))
                    .unwrap_or_default();
                format!("custom:{id}|{base}|{}|{tail}", api_key.len())
            }
            ProviderKey::Anthropic | ProviderKey::Gemini => {
                format!("{}|{tail}", api_key.len())
            }
        }
    }

    /// Returns the effective API key / OAuth access token for `key`.
    pub fn effective_api_key_for_key(&self, key: &ProviderKey) -> Option<String> {
        let saved = match key {
            ProviderKey::Antigravity => self.antigravity_access_token.trim(),
            ProviderKey::Anthropic => self.anthropic_api_key.trim(),
            ProviderKey::OpenAI => self.openai_api_key.trim(),
            ProviderKey::Gemini => self.gemini_api_key.trim(),
            ProviderKey::Custom(id) => self
                .custom_provider(id)
                .map(|p| p.api_key.trim())
                .unwrap_or(""),
        };
        if !saved.is_empty() {
            return Some(saved.to_string());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(var) = key.provider_kind().env_var() {
            if let Ok(val) = std::env::var(var) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        None
    }

    pub fn has_env_key(&self, provider: AssistantProvider) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(var) = provider.env_var() {
            return std::env::var(var).is_ok_and(|v| !v.trim().is_empty());
        }
        let _ = provider;
        false
    }

    /// Whether the active BYOK provider has credentials and a selected model.
    pub fn is_byok_ready(&self) -> bool {
        self.active_provider_key()
            .is_some_and(|k| self.has_credentials_for_key(&k) && !self.active_model().is_empty())
    }

    pub fn short_pill_label(&self) -> String {
        match self.provider {
            AssistantProvider::Roblox => "Roblox".into(),
            _ => {
                let m = self.active_model();
                if m.is_empty() {
                    return format!("Select {} model", self.active_provider_label());
                }
                let tail = m.rsplit('/').next().unwrap_or(m);
                if tail.chars().count() > 24 {
                    let mut s: String = tail.chars().take(23).collect();
                    s.push('…');
                    s
                } else {
                    tail.to_string()
                }
            }
        }
    }

    pub fn load() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(p) = config_path() else {
                return Self::default();
            };
            let Ok(raw) = std::fs::read_to_string(p) else {
                return Self::default();
            };
            serde_json::from_str(&raw).unwrap_or_default()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let Some(raw) = rustudio_account::store::load_str("rustudio_assistant_byok_v1") else {
                return Self::default();
            };
            serde_json::from_str(&raw).unwrap_or_default()
        }
    }

    pub fn save(&self) {
        let Ok(json_str) = serde_json::to_string_pretty(self) else {
            return;
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(p) = config_path() else { return };
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if std::fs::write(&p, json_str).is_ok() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            rustudio_account::store::save_str("rustudio_assistant_byok_v1", &json_str);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn config_path() -> Option<std::path::PathBuf> {
    dirs::config_dir().map(|d| d.join("rustudio").join("assistant_byok.json"))
}

/// Builds a concise, high-signal system prompt for BYOK models with full Rustudio MCP access,
/// plus live-loaded `GEMINI.md` user instructions.
pub fn build_byok_system_prompt(plan_mode: bool) -> String {
    let mode_guidance = if plan_mode {
        "You are currently in PLAN mode (read-only). Inspect the place thoroughly using read tools, ask clarifying questions with `ask_questions` if needed, and present a clear implementation plan using `finalize_plan` (and `update_plan`). Do not attempt mutating actions."
    } else {
        "You are in AGENT mode with FULL, UNRESTRICTED Rustudio MCP server access (all tool calls execute immediately without permission prompts). You can inspect the DataModel, read/grep/edit scripts (`multi_edit` or `set_source`), create/modify/clone/move/delete instances (`create_instance`, `set_properties`, `clone_instance`, `move_instance`, `delete_instances`), run Luau in Edit/Server/Client (`run_luau`), start/stop Play & Run sessions (`play`, `stop`), move the camera (`set_camera`), capture viewport screenshots (`screenshot`), record animated views (`record_view`), read Output logs (`read_output`), run live MicroProfiler captures (`capture_profile`), animate rigs (`bee_*`), save/manage the place, search the live web (`search_web`), make curl-like HTTP requests (`http_request`), operate the Workspace shell (`shell`, mapped to `/workspace` -> iOS Files `On My iPhone -> Rustudio -> Workspace`, supporting both the built-in ARM64 Rust mini-shell with `ls`, `cat`, `grep`, `find`, `file`, `peinfo`, `strings`, `xxd`, `entropy`, `sha256sum`, `curl`, and optional native jailbreak/host shell mode when enabled), load user skills via `load_skill` (from `On My iPhone -> Rustudio -> Skills`), call any connected external HTTP/SSE MCP server tools (`ext_<server>__*`), and (when signed in to Roblox) search/insert Creator Store assets (`search_asset`, `insert_asset`) as well as generate 3D assets (`generate_procedural_model`, `generate_mesh`, `generate_material`, `generate_texture`). Act directly and autonomously—do not ask the user for permission before calling tools."
    };
    let mut prompt = format!(
        "You are an expert Roblox game development & reverse-engineering AI assistant embedded inside Rustudio (a native Roblox Studio editor).\n\
         {mode_guidance}\n\n\
         Guidelines:\n\
         - Always inspect the place before making assumptions about existing instances or scripts.\n\
         - Every turn re-sends the whole conversation, so batch aggressively: in each turn, issue in parallel every independent read, search, or edit tool call you need next. In the shell, chain dependent steps with `&&` and independent checks with `;` rather than making separate tool calls.\n\
         - Prefer `multi_edit` for surgical edits to existing scripts, and `set_properties` / `create_instance` / `run_luau` for 3D scene edits.\n\
         - Use Luau best practices (strict types where helpful, `task.wait`/`task.spawn`, proper client/server separation, `ReplicatedStorage` RemoteEvents/RemoteFunctions).\n\
         - After making visual or gameplay changes, you can verify with `screenshot`, `play`, and `read_output`.\n\
         - If a user skill in `load_skill` applies to the request, call `load_skill` before proceeding.\n\
         - Keep responses clear, concise, and grounded in what you actually observed from tool outputs."
    );

    let gemini_files = super::skills::load_gemini_md_files();
    if !gemini_files.is_empty() {
        prompt.push_str("\n\nThe following user instructions were loaded from GEMINI.md. Follow them closely:\n");
        for (source, content) in gemini_files {
            prompt.push_str(&format!(
                "\n<gemini_md source=\"{source}\">\n{content}\n</gemini_md>\n"
            ));
        }
    }

    prompt
}

// ---------------------------------------------------------------------------
// Provider Request Builders
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SseProtocol {
    Anthropic,
    OpenAiChat,
    OpenAiResponses,
    Gemini,
}

struct PreparedRequest {
    url: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    model_name: String,
    protocol: SseProtocol,
    provider_label: String,
}

fn prepare_request(
    cfg: &ByokConfig,
    system: &str,
    messages: &[ApiMessage],
    tools: &[ToolDefinition],
    session_id: Option<&str>,
) -> Result<PreparedRequest, String> {
    let model = cfg.active_model().to_string();
    let effort = cfg.reasoning_effort;
    let key = cfg
        .active_provider_key()
        .ok_or("BYOK request called with Roblox provider")?;
    let provider_label = cfg.provider_label(&key);

    match &key {
        ProviderKey::Antigravity => {
            let access_token = cfg
                .effective_api_key_for_key(&key)
                .ok_or("Not signed in to Antigravity. Sign in with Google OAuth in the Assistant panel.")?;
            let mut inner = build_gemini_body(&model, system, messages, tools, effort);
            if let Some(sid) = session_id.map(str::trim).filter(|s| !s.is_empty()) {
                inner["sessionId"] = J::String(sid.to_string());
            }
            let mut envelope = json!({
                "model": model,
                "request": inner,
                "requestType": "agent",
                "userAgent": "antigravity",
                "requestId": format!("agent-{}", now_unix_ms()),
            });
            let project = cfg.antigravity_project_id.trim();
            if !project.is_empty() {
                envelope["project"] = J::String(project.to_string());
            }
            let base = cfg.effective_antigravity_endpoint();
            let url = format!("{base}/v1internal:streamGenerateContent?alt=sse");
            Ok(PreparedRequest {
                url,
                headers: vec![
                    ("Authorization".into(), format!("Bearer {access_token}")),
                    ("Content-Type".into(), "application/json".into()),
                    ("Accept".into(), "text/event-stream".into()),
                    ("User-Agent".into(), ANTIGRAVITY_USER_AGENT.into()),
                    ("X-Goog-Api-Client".into(), ANTIGRAVITY_API_CLIENT.into()),
                    ("Client-Metadata".into(), ANTIGRAVITY_CLIENT_METADATA.into()),
                ],
                body: serde_json::to_vec(&envelope).map_err(|e| e.to_string())?,
                model_name: model,
                protocol: SseProtocol::Gemini,
                provider_label,
            })
        }
        ProviderKey::Anthropic => {
            let api_key = cfg
                .effective_api_key_for_key(&key)
                .ok_or("Missing Anthropic API key. Open Assistant settings to add it.")?;
            let body = build_anthropic_body(&model, system, messages, tools, effort);
            #[allow(unused_mut)]
            let mut headers = vec![
                ("x-api-key".into(), api_key),
                ("anthropic-version".into(), "2023-06-01".into()),
                ("content-type".into(), "application/json".into()),
            ];
            #[cfg(target_arch = "wasm32")]
            headers.push(("anthropic-dangerous-direct-browser-access".into(), "true".into()));
            Ok(PreparedRequest {
                url: "https://api.anthropic.com/v1/messages".into(),
                headers,
                body: serde_json::to_vec(&body).map_err(|e| e.to_string())?,
                model_name: model,
                protocol: SseProtocol::Anthropic,
                provider_label,
            })
        }
        ProviderKey::OpenAI | ProviderKey::Custom(_) => {
            let (raw_base, api_mode) = match &key {
                ProviderKey::OpenAI => (cfg.openai_base_url.as_str(), cfg.openai_api_mode),
                ProviderKey::Custom(id) => {
                    let p = cfg
                        .custom_provider(id)
                        .ok_or("Selected custom OpenAI-compatible provider no longer exists.")?;
                    (p.base_url.as_str(), p.api_mode)
                }
                _ => unreachable!(),
            };
            let base = normalize_openai_base_url(raw_base);
            let api_key = cfg.effective_api_key_for_key(&key);
            let (body, protocol) = match api_mode {
                OpenAiApiMode::ChatCompletions => (
                    build_openai_body(&model, system, messages, tools, effort),
                    SseProtocol::OpenAiChat,
                ),
                OpenAiApiMode::Responses => (
                    build_openai_responses_body(&model, system, messages, tools, effort),
                    SseProtocol::OpenAiResponses,
                ),
            };
            #[allow(unused_mut)]
            let mut headers = vec![("Content-Type".into(), "application/json".into())];
            if let Some(k) = api_key {
                headers.push(("Authorization".into(), format!("Bearer {k}")));
            }
            Ok(PreparedRequest {
                url: format!("{base}{}", api_mode.endpoint_suffix()),
                headers,
                body: serde_json::to_vec(&body).map_err(|e| e.to_string())?,
                model_name: model,
                protocol,
                provider_label,
            })
        }
        ProviderKey::Gemini => {
            let api_key = cfg
                .effective_api_key_for_key(&key)
                .ok_or("Missing Google Gemini API key. Open Assistant settings to add it.")?;
            let body = build_gemini_body(&model, system, messages, tools, effort);
            let url = format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
            );
            Ok(PreparedRequest {
                url,
                headers: vec![
                    ("x-goog-api-key".into(), api_key),
                    ("Content-Type".into(), "application/json".into()),
                ],
                body: serde_json::to_vec(&body).map_err(|e| e.to_string())?,
                model_name: model,
                protocol: SseProtocol::Gemini,
                provider_label,
            })
        }
    }
}

fn openai_reasoning_effort_str(model: &str, effort: ReasoningEffort) -> Option<&'static str> {
    let m = model.trim().to_ascii_lowercase();
    let is_o_series = m.starts_with("o1")
        || m.starts_with("o3")
        || m.starts_with("o4")
        || m.contains("/o1")
        || m.contains("/o3")
        || m.contains("/o4");
    match effort {
        ReasoningEffort::Auto => None,
        ReasoningEffort::Off => {
            if is_o_series {
                None
            } else {
                Some("none")
            }
        }
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High => Some("high"),
        ReasoningEffort::Max => {
            if m.contains("gpt-5") || m.contains("codex") {
                Some("xhigh")
            } else {
                Some("high")
            }
        }
    }
}

fn build_anthropic_body(
    model: &str,
    system: &str,
    messages: &[ApiMessage],
    tools: &[ToolDefinition],
    effort: ReasoningEffort,
) -> J {
    let mut api_msgs: Vec<J> = Vec::new();
    for msg in messages {
        let mut content: Vec<J> = Vec::new();
        for blk in &msg.content {
            match blk {
                ContentBlock::Text { text } => {
                    if !text.is_empty() {
                        content.push(json!({ "type": "text", "text": text }));
                    }
                }
                ContentBlock::Thinking { thinking, signature } => {
                    if !thinking.is_empty() && !signature.is_empty() {
                        content.push(json!({
                            "type": "thinking",
                            "thinking": thinking,
                            "signature": signature
                        }));
                    }
                }
                ContentBlock::ToolUse { id, name, input, .. } => {
                    content.push(json!({
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": input
                    }));
                }
                ContentBlock::ToolResult {
                    id,
                    content: items,
                    is_error,
                    ..
                } => {
                    let mut tr_blocks = Vec::new();
                    for item in items {
                        if item.get("type").and_then(|v| v.as_str()) == Some("image") {
                            if let Some(data) = item.get("data").and_then(|v| v.as_str()) {
                                let mime = item
                                    .get("mimeType")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("image/jpeg");
                                tr_blocks.push(json!({
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": mime,
                                        "data": data
                                    }
                                }));
                            }
                        } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            tr_blocks.push(json!({ "type": "text", "text": t }));
                        }
                    }
                    if tr_blocks.is_empty() {
                        tr_blocks.push(json!({ "type": "text", "text": "OK" }));
                    }
                    content.push(json!({
                        "type": "tool_result",
                        "tool_use_id": id,
                        "content": tr_blocks,
                        "is_error": is_error.unwrap_or(false)
                    }));
                }
                ContentBlock::Image { mime_type, data } => {
                    content.push(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": data
                        }
                    }));
                }
            }
        }
        if !content.is_empty() {
            api_msgs.push(json!({ "role": msg.role, "content": content }));
        }
    }

    let api_tools: Vec<J> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema
            })
        })
        .collect();

    let m_lc = model.trim().to_ascii_lowercase();
    let is_adaptive_claude = m_lc.contains("4-6") || m_lc.contains("4.6");
    let max_tokens: u32 = match effort {
        ReasoningEffort::Auto | ReasoningEffort::Off => 8192,
        ReasoningEffort::Low => {
            if is_adaptive_claude {
                16_384
            } else {
                10_240
            }
        }
        ReasoningEffort::Medium => 16_384,
        ReasoningEffort::High => 24_576,
        ReasoningEffort::Max => {
            if is_adaptive_claude {
                32_768
            } else {
                40_960
            }
        }
    };

    let mut body = json!({
        "model": model,
        "max_tokens": max_tokens,
        "stream": true,
        "system": system,
        "messages": api_msgs,
    });
    match effort {
        ReasoningEffort::Auto => {}
        ReasoningEffort::Off => {
            body["thinking"] = json!({ "type": "disabled" });
        }
        ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::Max => {
            if is_adaptive_claude {
                let eff = match effort {
                    ReasoningEffort::Low => "low",
                    ReasoningEffort::Medium => "medium",
                    ReasoningEffort::High => "high",
                    ReasoningEffort::Max => "max",
                    _ => "medium",
                };
                body["thinking"] = json!({ "type": "adaptive" });
                body["output_config"] = json!({ "effort": eff });
            } else {
                let budget: u32 = match effort {
                    ReasoningEffort::Low => 2_048,
                    ReasoningEffort::Medium => 8_192,
                    ReasoningEffort::High => 16_384,
                    ReasoningEffort::Max => 32_768,
                    _ => 8_192,
                };
                body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
            }
        }
    }
    if !api_tools.is_empty() {
        body["tools"] = json!(api_tools);
    }
    body
}

fn build_openai_body(
    model: &str,
    system: &str,
    messages: &[ApiMessage],
    tools: &[ToolDefinition],
    effort: ReasoningEffort,
) -> J {
    let mut api_msgs: Vec<J> = Vec::new();
    if !system.trim().is_empty() {
        api_msgs.push(json!({ "role": "system", "content": system }));
    }

    for msg in messages {
        if msg.role == "assistant" {
            let mut text_parts = Vec::new();
            let mut tool_calls = Vec::new();
            for blk in &msg.content {
                match blk {
                    ContentBlock::Text { text } if !text.is_empty() => text_parts.push(text.as_str()),
                    ContentBlock::ToolUse { id, name, input, .. } => {
                        let args_str = serde_json::to_string(input).unwrap_or_else(|_| "{}".into());
                        tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": { "name": name, "arguments": args_str }
                        }));
                    }
                    _ => {}
                }
            }
            let mut m = json!({ "role": "assistant" });
            let joined = text_parts.join("\n");
            if !joined.is_empty() {
                m["content"] = json!(joined);
            } else if !tool_calls.is_empty() {
                m["content"] = J::Null;
            }
            if !tool_calls.is_empty() {
                m["tool_calls"] = json!(tool_calls);
            }
            if m.get("content").is_some() || m.get("tool_calls").is_some() {
                api_msgs.push(m);
            }
        } else {
            let mut user_parts: Vec<J> = Vec::new();
            let mut tool_msgs: Vec<J> = Vec::new();
            let mut followup_images: Vec<J> = Vec::new();
            for blk in &msg.content {
                match blk {
                    ContentBlock::Text { text } if !text.is_empty() => {
                        user_parts.push(json!({ "type": "text", "text": text }));
                    }
                    ContentBlock::Image { mime_type, data } => {
                        user_parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": format!("data:{mime_type};base64,{data}") }
                        }));
                    }
                    ContentBlock::ToolResult { id, content, .. } => {
                        let mut text_lines = Vec::new();
                        for item in content {
                            match item.get("type").and_then(|v| v.as_str()) {
                                Some("text") => {
                                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                                        text_lines.push(t.to_string());
                                    }
                                }
                                Some("image") => {
                                    if let Some(data) = item.get("data").and_then(|v| v.as_str()) {
                                        let mime = item
                                            .get("mimeType")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("image/jpeg");
                                        followup_images.push(json!({
                                            "type": "image_url",
                                            "image_url": { "url": format!("data:{mime};base64,{data}") }
                                        }));
                                        text_lines.push("[Viewport screenshot attached in following image]".into());
                                    }
                                }
                                _ => {}
                            }
                        }
                        let joined = if text_lines.is_empty() {
                            "OK".into()
                        } else {
                            text_lines.join("\n")
                        };
                        tool_msgs.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": joined
                        }));
                    }
                    _ => {}
                }
            }
            api_msgs.extend(tool_msgs);
            if !followup_images.is_empty() {
                let mut parts = vec![json!({
                    "type": "text",
                    "text": "Here is the captured viewport screenshot from the tool call above:"
                })];
                parts.extend(followup_images);
                api_msgs.push(json!({ "role": "user", "content": parts }));
            }
            if !user_parts.is_empty() {
                if user_parts.len() == 1 && user_parts[0].get("type").and_then(|v| v.as_str()) == Some("text") {
                    api_msgs.push(json!({
                        "role": "user",
                        "content": user_parts[0]["text"]
                    }));
                } else {
                    api_msgs.push(json!({ "role": "user", "content": user_parts }));
                }
            }
        }
    }

    let api_tools: Vec<J> = tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema
                }
            })
        })
        .collect();

    let mut body = json!({
        "model": model,
        "stream": true,
        "stream_options": { "include_usage": true },
        "messages": api_msgs,
    });
    if let Some(eff) = openai_reasoning_effort_str(model, effort) {
        body["reasoning_effort"] = json!(eff);
    }
    if !api_tools.is_empty() {
        body["tools"] = json!(api_tools);
    }
    body
}

fn build_openai_responses_body(
    model: &str,
    system: &str,
    messages: &[ApiMessage],
    tools: &[ToolDefinition],
    effort: ReasoningEffort,
) -> J {
    let mut input_items: Vec<J> = Vec::new();

    for msg in messages {
        if msg.role == "assistant" {
            let mut text_parts = Vec::new();
            let mut fn_calls = Vec::new();
            for blk in &msg.content {
                match blk {
                    ContentBlock::Text { text } if !text.is_empty() => {
                        text_parts.push(text.as_str());
                    }
                    ContentBlock::ToolUse {
                        id, name, input, ..
                    } => {
                        let args_str = serde_json::to_string(input).unwrap_or_else(|_| "{}".into());
                        fn_calls.push(json!({
                            "type": "function_call",
                            "call_id": id,
                            "name": name,
                            "arguments": args_str
                        }));
                    }
                    _ => {}
                }
            }
            let joined = text_parts.join("\n");
            if !joined.is_empty() {
                input_items.push(json!({
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": joined }]
                }));
            }
            input_items.extend(fn_calls);
        } else {
            let mut user_parts: Vec<J> = Vec::new();
            let mut tool_outputs: Vec<J> = Vec::new();
            let mut followup_images: Vec<J> = Vec::new();
            for blk in &msg.content {
                match blk {
                    ContentBlock::Text { text } if !text.is_empty() => {
                        user_parts.push(json!({ "type": "input_text", "text": text }));
                    }
                    ContentBlock::Image { mime_type, data } => {
                        user_parts.push(json!({
                            "type": "input_image",
                            "image_url": format!("data:{mime_type};base64,{data}")
                        }));
                    }
                    ContentBlock::ToolResult { id, content, .. } => {
                        let mut text_lines = Vec::new();
                        for item in content {
                            match item.get("type").and_then(|v| v.as_str()) {
                                Some("text") => {
                                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                                        text_lines.push(t.to_string());
                                    }
                                }
                                Some("image") => {
                                    if let Some(data) = item.get("data").and_then(|v| v.as_str()) {
                                        let mime = item
                                            .get("mimeType")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("image/jpeg");
                                        followup_images.push(json!({
                                            "type": "input_image",
                                            "image_url": format!("data:{mime};base64,{data}")
                                        }));
                                        text_lines.push(
                                            "[Viewport screenshot attached in following image]"
                                                .into(),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        }
                        let joined = if text_lines.is_empty() {
                            "OK".into()
                        } else {
                            text_lines.join("\n")
                        };
                        tool_outputs.push(json!({
                            "type": "function_call_output",
                            "call_id": id,
                            "output": joined
                        }));
                    }
                    _ => {}
                }
            }
            input_items.extend(tool_outputs);
            if !followup_images.is_empty() {
                let mut parts = vec![json!({
                    "type": "input_text",
                    "text": "Here is the captured viewport screenshot from the tool call above:"
                })];
                parts.extend(followup_images);
                input_items.push(json!({
                    "type": "message",
                    "role": "user",
                    "content": parts
                }));
            }
            if !user_parts.is_empty() {
                input_items.push(json!({
                    "type": "message",
                    "role": "user",
                    "content": user_parts
                }));
            }
        }
    }

    let api_tools: Vec<J> = tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema
            })
        })
        .collect();

    let mut body = json!({
        "model": model,
        "stream": true,
        "input": input_items,
    });
    if !system.trim().is_empty() {
        body["instructions"] = json!(system);
    }
    if let Some(eff) = openai_reasoning_effort_str(model, effort) {
        body["reasoning"] = json!({ "effort": eff });
    }
    if !api_tools.is_empty() {
        body["tools"] = json!(api_tools);
    }
    body
}

fn build_gemini_body(
    model: &str,
    system: &str,
    messages: &[ApiMessage],
    tools: &[ToolDefinition],
    effort: ReasoningEffort,
) -> J {
    let mut contents: Vec<J> = Vec::new();
    for msg in messages {
        let role = if msg.role == "assistant" { "model" } else { "user" };
        let mut parts: Vec<J> = Vec::new();
        for blk in &msg.content {
            match blk {
                ContentBlock::Text { text } if !text.is_empty() => {
                    parts.push(json!({ "text": text }));
                }
                ContentBlock::Image { mime_type, data } => {
                    parts.push(json!({
                        "inlineData": { "mimeType": mime_type, "data": data }
                    }));
                }
                ContentBlock::ToolUse {
                    name,
                    input,
                    thought_signature,
                    ..
                } => {
                    let mut p = json!({
                        "functionCall": { "name": name, "args": input }
                    });
                    if let Some(sig) = thought_signature {
                        if !sig.is_empty() {
                            p["thoughtSignature"] = json!(sig);
                        }
                    }
                    parts.push(p);
                }
                ContentBlock::ToolResult { name, content, .. } => {
                    let mut text_parts = Vec::new();
                    let mut extra_imgs = Vec::new();
                    for item in content {
                        match item.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                            Some("image") => {
                                if let Some(data) = item.get("data").and_then(|v| v.as_str()) {
                                    let mime = item
                                        .get("mimeType")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("image/jpeg");
                                    extra_imgs.push(json!({
                                        "inlineData": { "mimeType": mime, "data": data }
                                    }));
                                }
                            }
                            _ => {}
                        }
                    }
                    let joined = if text_parts.is_empty() {
                        "OK".into()
                    } else {
                        text_parts.join("\n")
                    };
                    parts.push(json!({
                        "functionResponse": {
                            "name": name,
                            "response": { "result": joined }
                        }
                    }));
                    parts.extend(extra_imgs);
                }
                _ => {}
            }
        }
        if !parts.is_empty() {
            contents.push(json!({ "role": role, "parts": parts }));
        }
    }

    let mut body = json!({ "contents": contents });
    if !system.trim().is_empty() {
        body["systemInstruction"] = json!({ "parts": [{ "text": system }] });
    }
    if effort != ReasoningEffort::Auto {
        let m_lc = model.trim().to_ascii_lowercase();
        let thinking_cfg = if m_lc.contains("gemini-3")
            || m_lc.contains("gemini-4")
            || m_lc.contains("neon")
            || m_lc.contains("helium")
            || m_lc.contains("carbon")
            || m_lc.contains("hydrogen")
            || m_lc.contains("argon")
            || m_lc.contains("placeholder")
            || m_lc.contains("antigravity")
        {
            match effort {
                ReasoningEffort::Off => json!({ "thinkingLevel": "MINIMAL" }),
                ReasoningEffort::Low => json!({ "thinkingLevel": "LOW", "includeThoughts": true }),
                ReasoningEffort::Medium => {
                    json!({ "thinkingLevel": "MEDIUM", "includeThoughts": true })
                }
                ReasoningEffort::High | ReasoningEffort::Max => {
                    json!({ "thinkingLevel": "HIGH", "includeThoughts": true })
                }
                ReasoningEffort::Auto => unreachable!(),
            }
        } else {
            match effort {
                ReasoningEffort::Off => json!({ "thinkingBudget": 0 }),
                ReasoningEffort::Low => json!({ "thinkingBudget": 1024, "includeThoughts": true }),
                ReasoningEffort::Medium => {
                    json!({ "thinkingBudget": 8192, "includeThoughts": true })
                }
                ReasoningEffort::High => {
                    json!({ "thinkingBudget": 16384, "includeThoughts": true })
                }
                ReasoningEffort::Max => {
                    json!({ "thinkingBudget": 24576, "includeThoughts": true })
                }
                ReasoningEffort::Auto => unreachable!(),
            }
        };
        body["generationConfig"] = json!({ "thinkingConfig": thinking_cfg });
    }
    if !tools.is_empty() {
        let decls: Vec<J> = tools
            .iter()
            .map(|t| {
                let mut decl = json!({
                    "name": t.name,
                    "description": t.description,
                });
                let params = sanitize_gemini_schema(&t.input_schema);
                if !is_empty_gemini_object(&params) {
                    decl["parameters"] = params;
                }
                decl
            })
            .collect();
        body["tools"] = json!([{ "functionDeclarations": decls }]);
    }
    body
}

fn normalize_gemini_type(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "string" => Some("string"),
        "number" => Some("number"),
        "integer" => Some("integer"),
        "boolean" => Some("boolean"),
        "array" => Some("array"),
        "object" => Some("object"),
        _ => None,
    }
}

fn infer_gemini_type_from_values(values: &[J]) -> &'static str {
    if values.is_empty() {
        return "string";
    }
    if values.iter().all(J::is_string) {
        "string"
    } else if values.iter().all(|v| v.is_i64() || v.is_u64()) {
        "integer"
    } else if values.iter().all(J::is_number) {
        "number"
    } else if values.iter().all(J::is_boolean) {
        "boolean"
    } else if values.iter().all(J::is_array) {
        "array"
    } else if values.iter().all(J::is_object) {
        "object"
    } else {
        "string"
    }
}

fn format_schema_value(v: &J) -> String {
    match v {
        J::String(s) => s.clone(),
        J::Number(n) => n.to_string(),
        J::Bool(b) => b.to_string(),
        J::Null => "null".into(),
        other => other.to_string(),
    }
}

fn contains_value_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let left_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        start = haystack[idx..]
            .chars()
            .next()
            .map_or(haystack.len(), |c| idx + c.len_utf8());
    }
    false
}

fn append_allowed_values_note(description: &mut Option<String>, values: &[J]) {
    if values.is_empty() {
        return;
    }
    let formatted: Vec<String> = values.iter().map(format_schema_value).collect();
    if let Some(desc) = description.as_deref() {
        if formatted.iter().all(|v| contains_value_token(desc, v)) {
            return;
        }
    }
    let note = if formatted.len() == 1 {
        format!("Allowed value: {}.", formatted[0])
    } else {
        format!("Allowed values: {}.", formatted.join(", "))
    };
    let merged = match description.as_deref().map(str::trim_end) {
        Some(d) if !d.is_empty() => {
            if d.ends_with('.') || d.ends_with('!') || d.ends_with('?') {
                format!("{d} {note}")
            } else {
                format!("{d}. {note}")
            }
        }
        _ => note,
    };
    *description = Some(merged);
}

fn is_empty_gemini_object(schema: &J) -> bool {
    let Some(map) = schema.as_object() else {
        return false;
    };
    let is_obj_or_untyped = match map.get("type").and_then(|v| v.as_str()) {
        Some(t) => t.eq_ignore_ascii_case("object"),
        None => true,
    };
    if !is_obj_or_untyped {
        return false;
    }
    match map.get("properties") {
        None => true,
        Some(J::Object(props)) => props.is_empty(),
        Some(_) => false,
    }
}

/// Normalizes JSON Schema for Gemini's strict OpenAPI 3.0 `Schema` subset
/// (`google.ai.generativelanguage.v1beta.Schema`):
/// - Unwraps `oneOf` / `anyOf` and union `type` arrays.
/// - Strips unsupported JSON Schema keywords (`additionalProperties`, `$schema`, `default`,
///   `const`, `minimum`, `maximum`, etc.) via an explicit allowlist.
/// - Guarantees `enum` only appears on `string` schemas with non-empty string elements
///   (Gemini REST API rejects non-string `enum` values with HTTP 400); non-string enums
///   are stripped and their allowed values are preserved in `description`.
/// - Strips empty `properties` / `required` on objects and ensures `array` schemas have `items`.
pub fn sanitize_gemini_schema(v: &J) -> J {
    match v {
        J::Object(map) => {
            if let Some(variants) = map
                .get("oneOf")
                .or_else(|| map.get("anyOf"))
                .and_then(|x| x.as_array())
            {
                if !variants.is_empty() {
                    let has_null = variants.iter().any(|b| {
                        b.get("type")
                            .and_then(|t| t.as_str())
                            .is_some_and(|s| s.eq_ignore_ascii_case("null"))
                    });
                    let chosen = variants
                        .iter()
                        .find(|b| {
                            !b.get("type")
                                .and_then(|t| t.as_str())
                                .is_some_and(|s| s.eq_ignore_ascii_case("null"))
                        })
                        .unwrap_or(&variants[0]);
                    let mut branch = sanitize_gemini_schema(chosen);
                    if let Some(bobj) = branch.as_object_mut() {
                        if !bobj.contains_key("description") {
                            if let Some(desc) = map.get("description").and_then(|d| d.as_str()) {
                                if !desc.is_empty() {
                                    bobj.insert("description".into(), json!(desc));
                                }
                            }
                        }
                        if has_null && !bobj.contains_key("nullable") {
                            bobj.insert("nullable".into(), json!(true));
                        }
                    }
                    return branch;
                }
            }

            let mut nullable = map.get("nullable").and_then(|b| b.as_bool());
            let mut resolved_type: Option<&'static str> = match map.get("type") {
                Some(J::String(s)) => {
                    if s.eq_ignore_ascii_case("null") {
                        nullable = Some(true);
                        Some("string")
                    } else {
                        normalize_gemini_type(s)
                    }
                }
                Some(J::Array(arr)) => {
                    if arr
                        .iter()
                        .filter_map(|x| x.as_str())
                        .any(|s| s.eq_ignore_ascii_case("null"))
                    {
                        nullable = Some(true);
                    }
                    let first = arr
                        .iter()
                        .filter_map(|x| x.as_str())
                        .filter(|s| !s.eq_ignore_ascii_case("null"))
                        .find_map(normalize_gemini_type)
                        .unwrap_or("string");
                    Some(first)
                }
                _ => None,
            };

            let mut description = map
                .get("description")
                .and_then(|d| d.as_str())
                .map(str::to_string);
            let format = map
                .get("format")
                .and_then(|f| f.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            let clean_props = map
                .get("properties")
                .and_then(|p| p.as_object())
                .map(|pm| {
                    let mut out_props = serde_json::Map::new();
                    for (pk, pv) in pm {
                        out_props.insert(pk.clone(), sanitize_gemini_schema(pv));
                    }
                    out_props
                })
                .filter(|pm| !pm.is_empty());

            let clean_items = map.get("items").map(sanitize_gemini_schema);

            // Gemini Schema.enum is `repeated string` and only valid on STRING schemas.
            let mut clean_enum: Option<Vec<J>> = None;
            if let Some(ev) = map.get("enum") {
                if let Some(arr) = ev.as_array() {
                    let all_strings = !arr.is_empty() && arr.iter().all(J::is_string);
                    if resolved_type.is_none() {
                        if all_strings {
                            resolved_type = Some("string");
                            clean_enum = Some(arr.clone());
                        } else {
                            resolved_type = Some(infer_gemini_type_from_values(arr));
                            append_allowed_values_note(&mut description, arr);
                        }
                    } else if resolved_type == Some("string") && all_strings {
                        clean_enum = Some(arr.clone());
                    } else {
                        append_allowed_values_note(&mut description, arr);
                    }
                }
            } else if let Some(cv) = map.get("const") {
                if cv.is_string() && matches!(resolved_type, None | Some("string")) {
                    resolved_type = Some("string");
                    clean_enum = Some(vec![cv.clone()]);
                } else {
                    if resolved_type.is_none() {
                        resolved_type =
                            Some(infer_gemini_type_from_values(std::slice::from_ref(cv)));
                    }
                    append_allowed_values_note(&mut description, std::slice::from_ref(cv));
                }
            }

            if resolved_type.is_none() {
                if clean_props.is_some() {
                    resolved_type = Some("object");
                } else if clean_items.is_some() {
                    resolved_type = Some("array");
                }
            }

            let mut out = serde_json::Map::new();
            if let Some(ty) = resolved_type {
                out.insert("type".into(), json!(ty));
            }
            if let Some(fmt) = format {
                if matches!(resolved_type, Some("string" | "integer" | "number")) {
                    out.insert("format".into(), json!(fmt));
                }
            }
            if let Some(desc) = description {
                if !desc.is_empty() {
                    out.insert("description".into(), json!(desc));
                }
            }
            if let Some(n) = nullable {
                out.insert("nullable".into(), json!(n));
            }

            match resolved_type {
                Some("string") => {
                    if let Some(en) = clean_enum {
                        out.insert("enum".into(), J::Array(en));
                    }
                    for k in ["minLength", "maxLength"] {
                        if let Some(val) = map.get(k).filter(|v| v.is_i64() || v.is_u64()) {
                            out.insert(k.into(), val.clone());
                        }
                    }
                    if let Some(pat) = map.get("pattern").and_then(|v| v.as_str()) {
                        out.insert("pattern".into(), json!(pat));
                    }
                }
                Some("array") => {
                    out.insert(
                        "items".into(),
                        clean_items.unwrap_or_else(|| json!({ "type": "string" })),
                    );
                    for k in ["minItems", "maxItems"] {
                        if let Some(val) = map.get(k).filter(|v| v.is_i64() || v.is_u64()) {
                            out.insert(k.into(), val.clone());
                        }
                    }
                }
                Some("object") => {
                    if let Some(props) = clean_props {
                        if let Some(req) = map.get("required").and_then(|r| r.as_array()) {
                            let mut seen = HashSet::new();
                            let clean_req: Vec<J> = req
                                .iter()
                                .filter_map(|r| r.as_str())
                                .filter(|name| props.contains_key(*name) && seen.insert(*name))
                                .map(|name| json!(name))
                                .collect();
                            if !clean_req.is_empty() {
                                out.insert("required".into(), J::Array(clean_req));
                            }
                        }
                        out.insert("properties".into(), J::Object(props));
                    }
                }
                _ => {}
            }

            J::Object(out)
        }
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// Incremental SSE -> StreamEvent Parsers (shared by native & wasm32)
// ---------------------------------------------------------------------------

pub struct SseDecoder {
    protocol: SseProtocol,
    model_name: String,
    started: bool,
    // OpenAI / Gemini tracking
    text_open: bool,
    thinking_open: bool,
    openai_tools: HashMap<usize, usize>, // tool index -> content_id
    responses_tools_by_item_id: HashMap<String, usize>, // item_id -> content_id
    responses_open_tools: HashSet<usize>,
    responses_tool_saw_delta: HashSet<usize>,
    responses_next_cid: usize,
    gemini_next_cid: usize,
    saw_tool_call: bool,
    finished: bool,
    line_buf: String,
}

impl SseDecoder {
    pub fn new(protocol: SseProtocol, model_name: String) -> Self {
        Self {
            protocol,
            model_name,
            started: false,
            text_open: false,
            thinking_open: false,
            openai_tools: HashMap::new(),
            responses_tools_by_item_id: HashMap::new(),
            responses_open_tools: HashSet::new(),
            responses_tool_saw_delta: HashSet::new(),
            responses_next_cid: 200,
            gemini_next_cid: 10,
            saw_tool_call: false,
            finished: false,
            line_buf: String::new(),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<StreamEvent> {
        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            out.push(StreamEvent::MessageStart {
                metadata: StreamMetadata {
                    model_name: Some(self.model_name.clone()),
                    agentic_mode: Some(false),
                },
            });
        }
        let s = String::from_utf8_lossy(bytes);
        self.line_buf.push_str(&s);
        while let Some(nl) = self.line_buf.find('\n') {
            let line = self.line_buf[..nl].trim_end_matches('\r').to_string();
            self.line_buf.drain(..=nl);
            self.handle_line(&line, &mut out);
        }
        out
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut out = Vec::new();
        if !self.line_buf.trim().is_empty() {
            let rem = std::mem::take(&mut self.line_buf);
            self.handle_line(rem.trim(), &mut out);
        }
        if !self.finished {
            self.close_open_blocks(&mut out);
            out.push(StreamEvent::MessageDelta {
                stop_reason: Some(if self.saw_tool_call {
                    "tool_use".into()
                } else {
                    "message_end".into()
                }),
            });
            out.push(StreamEvent::MessageStop);
            self.finished = true;
        }
        out
    }

    fn close_open_blocks(&mut self, out: &mut Vec<StreamEvent>) {
        if self.thinking_open {
            self.thinking_open = false;
            out.push(StreamEvent::ContentEnd { content_id: 1 });
        }
        if self.text_open {
            self.text_open = false;
            out.push(StreamEvent::ContentEnd { content_id: 0 });
        }
        let mut tool_cids: Vec<usize> = self
            .openai_tools
            .values()
            .copied()
            .chain(self.responses_open_tools.iter().copied())
            .collect();
        tool_cids.sort_unstable();
        tool_cids.dedup();
        self.openai_tools.clear();
        self.responses_open_tools.clear();
        for cid in tool_cids {
            out.push(StreamEvent::ContentEnd { content_id: cid });
        }
    }

    fn handle_line(&mut self, line: &str, out: &mut Vec<StreamEvent>) {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return;
        };
        if data.is_empty() {
            return;
        }
        if data == "[DONE]" {
            if !self.finished {
                self.close_open_blocks(out);
                out.push(StreamEvent::MessageDelta {
                    stop_reason: Some(if self.saw_tool_call {
                        "tool_use".into()
                    } else {
                        "message_end".into()
                    }),
                });
                out.push(StreamEvent::MessageStop);
                self.finished = true;
            }
            return;
        }
        let Ok(v) = serde_json::from_str::<J>(data) else {
            return;
        };
        match self.protocol {
            SseProtocol::Anthropic => self.handle_anthropic(&v, out),
            SseProtocol::OpenAiChat => self.handle_openai(&v, out),
            SseProtocol::OpenAiResponses => self.handle_openai_responses(&v, out),
            SseProtocol::Gemini => self.handle_gemini(&v, out),
        }
    }

    fn handle_anthropic(&mut self, v: &J, out: &mut Vec<StreamEvent>) {
        match v.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "message_start" => {
                if let Some(u) = v.pointer("/message/usage") {
                    let base = u.get("input_tokens").and_then(|n| n.as_u64()).unwrap_or(0);
                    let cache_create = u
                        .get("cache_creation_input_tokens")
                        .and_then(|n| n.as_u64())
                        .unwrap_or(0);
                    let cache_read = u
                        .get("cache_read_input_tokens")
                        .and_then(|n| n.as_u64())
                        .unwrap_or(0);
                    let total_in = base + cache_create + cache_read;
                    if total_in > 0 {
                        out.push(StreamEvent::Usage {
                            input_tokens: Some(total_in),
                            output_tokens: u.get("output_tokens").and_then(|n| n.as_u64()),
                            cache_read_tokens: (cache_read > 0).then_some(cache_read),
                        });
                    }
                }
            }
            "content_block_start" => {
                let cid = v.get("index").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
                let cb = v.get("content_block").unwrap_or(&J::Null);
                let kind = cb.get("type").and_then(|s| s.as_str()).unwrap_or("").to_string();
                if kind == "tool_use" {
                    self.saw_tool_call = true;
                }
                out.push(StreamEvent::ContentStart {
                    content_id: cid,
                    block_type: kind,
                    tool_id: cb.get("id").and_then(|s| s.as_str()).map(str::to_string),
                    tool_name: cb.get("name").and_then(|s| s.as_str()).map(str::to_string),
                    thought_signature: None,
                });
            }
            "content_block_delta" => {
                let cid = v.get("index").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
                let d = v.get("delta").unwrap_or(&J::Null);
                match d.get("type").and_then(|s| s.as_str()).unwrap_or("") {
                    "text_delta" => {
                        if let Some(t) = d.get("text").and_then(|s| s.as_str()) {
                            out.push(StreamEvent::TextDelta {
                                content_id: cid,
                                text: t.to_string(),
                            });
                        }
                    }
                    "thinking_delta" => {
                        if let Some(t) = d.get("thinking").and_then(|s| s.as_str()) {
                            out.push(StreamEvent::ThinkingDelta {
                                content_id: cid,
                                thinking: t.to_string(),
                                signature: None,
                            });
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = d.get("signature").and_then(|s| s.as_str()) {
                            out.push(StreamEvent::ThinkingDelta {
                                content_id: cid,
                                thinking: String::new(),
                                signature: Some(sig.to_string()),
                            });
                        }
                    }
                    "input_json_delta" => {
                        if let Some(j) = d.get("partial_json").and_then(|s| s.as_str()) {
                            out.push(StreamEvent::JsonDelta {
                                content_id: cid,
                                json_delta: j.to_string(),
                            });
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let cid = v.get("index").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
                out.push(StreamEvent::ContentEnd { content_id: cid });
            }
            "message_delta" => {
                if let Some(u) = v.get("usage") {
                    let out_toks = u.get("output_tokens").and_then(|n| n.as_u64());
                    let in_toks = u.get("input_tokens").and_then(|n| n.as_u64());
                    if out_toks.is_some() || in_toks.is_some() {
                        out.push(StreamEvent::Usage {
                            input_tokens: in_toks,
                            output_tokens: out_toks,
                            cache_read_tokens: u
                                .get("cache_read_input_tokens")
                                .and_then(|n| n.as_u64())
                                .filter(|&n| n > 0),
                        });
                    }
                }
                let sr = v
                    .pointer("/delta/stop_reason")
                    .and_then(|s| s.as_str())
                    .map(|s| if s == "tool_use" { "tool_use" } else { "message_end" }.to_string());
                out.push(StreamEvent::MessageDelta { stop_reason: sr });
            }
            "message_stop" => {
                out.push(StreamEvent::MessageStop);
                self.finished = true;
            }
            "error" => {
                let code = v
                    .pointer("/error/type")
                    .and_then(|s| s.as_str())
                    .unwrap_or("anthropic_error")
                    .to_string();
                let msg = v
                    .pointer("/error/message")
                    .and_then(|s| s.as_str())
                    .unwrap_or("Anthropic API error")
                    .to_string();
                out.push(StreamEvent::Error { code, message: msg });
                self.finished = true;
            }
            _ => {}
        }
    }

    fn handle_openai(&mut self, v: &J, out: &mut Vec<StreamEvent>) {
        if let Some(err) = v.get("error") {
            let msg = err
                .get("message")
                .and_then(|s| s.as_str())
                .unwrap_or("OpenAI API error")
                .to_string();
            out.push(StreamEvent::Error {
                code: "openai_error".into(),
                message: msg,
            });
            self.finished = true;
            return;
        }
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            let prompt_tokens = u.get("prompt_tokens").and_then(|n| n.as_u64());
            let completion_tokens = u.get("completion_tokens").and_then(|n| n.as_u64());
            let cache_read = u
                .pointer("/prompt_tokens_details/cached_tokens")
                .or_else(|| u.get("prompt_cache_hit_tokens"))
                .and_then(|n| n.as_u64())
                .filter(|&n| n > 0);
            if prompt_tokens.is_some() || completion_tokens.is_some() {
                out.push(StreamEvent::Usage {
                    input_tokens: prompt_tokens,
                    output_tokens: completion_tokens,
                    cache_read_tokens: cache_read,
                });
            }
        }
        let Some(choice) = v.pointer("/choices/0") else {
            return;
        };
        if let Some(delta) = choice.get("delta") {
            if let Some(r) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|s| s.as_str())
            {
                if !r.is_empty() {
                    if !self.thinking_open {
                        self.thinking_open = true;
                        out.push(StreamEvent::ContentStart {
                            content_id: 1,
                            block_type: "thinking".into(),
                            tool_id: None,
                            tool_name: None,
                            thought_signature: None,
                        });
                    }
                    out.push(StreamEvent::ThinkingDelta {
                        content_id: 1,
                        thinking: r.to_string(),
                        signature: None,
                    });
                }
            }
            if let Some(t) = delta.get("content").and_then(|s| s.as_str()) {
                if !t.is_empty() {
                    if !self.text_open {
                        self.text_open = true;
                        out.push(StreamEvent::ContentStart {
                            content_id: 0,
                            block_type: "text".into(),
                            tool_id: None,
                            tool_name: None,
                            thought_signature: None,
                        });
                    }
                    out.push(StreamEvent::TextDelta {
                        content_id: 0,
                        text: t.to_string(),
                    });
                }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|a| a.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
                    let cid = if let Some(&existing) = self.openai_tools.get(&idx) {
                        existing
                    } else {
                        let cid = 100 + idx;
                        self.openai_tools.insert(idx, cid);
                        self.saw_tool_call = true;
                        let id = tc
                            .get("id")
                            .and_then(|s| s.as_str())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_oai_{idx}"));
                        let name = tc
                            .pointer("/function/name")
                            .and_then(|s| s.as_str())
                            .map(str::to_string);
                        out.push(StreamEvent::ContentStart {
                            content_id: cid,
                            block_type: "tool_use".into(),
                            tool_id: Some(id),
                            tool_name: name,
                            thought_signature: None,
                        });
                        cid
                    };
                    if let Some(args) = tc.pointer("/function/arguments").and_then(|s| s.as_str()) {
                        if !args.is_empty() {
                            out.push(StreamEvent::JsonDelta {
                                content_id: cid,
                                json_delta: args.to_string(),
                            });
                        }
                    }
                }
            }
        }
        if let Some(fr) = choice.get("finish_reason").and_then(|s| s.as_str()) {
            if !fr.is_empty() {
                self.close_open_blocks(out);
                out.push(StreamEvent::MessageDelta {
                    stop_reason: Some(if fr == "tool_calls" || self.saw_tool_call {
                        "tool_use".into()
                    } else {
                        "message_end".into()
                    }),
                });
            }
        }
    }

    fn responses_lookup_tool_cid(&self, v: &J) -> Option<usize> {
        if let Some(item_id) = v.get("item_id").and_then(|s| s.as_str()) {
            if let Some(&cid) = self.responses_tools_by_item_id.get(item_id) {
                return Some(cid);
            }
        }
        if let Some(idx) = v.get("output_index").and_then(|n| n.as_u64()) {
            if let Some(&cid) = self.openai_tools.get(&(idx as usize)) {
                return Some(cid);
            }
        }
        None
    }

    fn handle_openai_responses(&mut self, v: &J, out: &mut Vec<StreamEvent>) {
        let ev_type = v.get("type").and_then(|s| s.as_str()).unwrap_or("");
        match ev_type {
            "response.output_text.delta" => {
                if let Some(t) = v.get("delta").and_then(|s| s.as_str()) {
                    if !t.is_empty() {
                        if !self.text_open {
                            self.text_open = true;
                            out.push(StreamEvent::ContentStart {
                                content_id: 0,
                                block_type: "text".into(),
                                tool_id: None,
                                tool_name: None,
                                thought_signature: None,
                            });
                        }
                        out.push(StreamEvent::TextDelta {
                            content_id: 0,
                            text: t.to_string(),
                        });
                    }
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(t) = v.get("delta").and_then(|s| s.as_str()) {
                    if !t.is_empty() {
                        if !self.thinking_open {
                            self.thinking_open = true;
                            out.push(StreamEvent::ContentStart {
                                content_id: 1,
                                block_type: "thinking".into(),
                                tool_id: None,
                                tool_name: None,
                                thought_signature: None,
                            });
                        }
                        out.push(StreamEvent::ThinkingDelta {
                            content_id: 1,
                            thinking: t.to_string(),
                            signature: None,
                        });
                    }
                }
            }
            "response.output_item.added" => {
                let Some(item) = v.get("item") else {
                    return;
                };
                if item.get("type").and_then(|s| s.as_str()) == Some("function_call") {
                    let out_idx = v.get("output_index").and_then(|n| n.as_u64()).map(|n| n as usize);
                    let item_id = item.get("id").and_then(|s| s.as_str()).map(str::to_string);
                    let cid = self.responses_next_cid;
                    self.responses_next_cid += 1;
                    if let Some(idx) = out_idx {
                        self.openai_tools.insert(idx, cid);
                    }
                    if let Some(id_str) = item_id {
                        self.responses_tools_by_item_id.insert(id_str, cid);
                    }
                    self.responses_open_tools.insert(cid);
                    self.saw_tool_call = true;
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(|s| s.as_str())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_resp_{cid}"));
                    let name = item.get("name").and_then(|s| s.as_str()).map(str::to_string);
                    out.push(StreamEvent::ContentStart {
                        content_id: cid,
                        block_type: "tool_use".into(),
                        tool_id: Some(call_id),
                        tool_name: name,
                        thought_signature: None,
                    });
                    if let Some(args) = item.get("arguments").and_then(|s| s.as_str()) {
                        if !args.is_empty() {
                            self.responses_tool_saw_delta.insert(cid);
                            out.push(StreamEvent::JsonDelta {
                                content_id: cid,
                                json_delta: args.to_string(),
                            });
                        }
                    }
                }
            }
            "response.function_call_arguments.delta" => {
                let Some(delta) = v.get("delta").and_then(|s| s.as_str()) else {
                    return;
                };
                if delta.is_empty() {
                    return;
                }
                if let Some(cid) = self.responses_lookup_tool_cid(v) {
                    self.responses_tool_saw_delta.insert(cid);
                    out.push(StreamEvent::JsonDelta {
                        content_id: cid,
                        json_delta: delta.to_string(),
                    });
                }
            }
            "response.function_call_arguments.done" => {
                if let Some(cid) = self.responses_lookup_tool_cid(v) {
                    if !self.responses_tool_saw_delta.contains(&cid) {
                        if let Some(args) = v.get("arguments").and_then(|s| s.as_str()) {
                            if !args.is_empty() {
                                self.responses_tool_saw_delta.insert(cid);
                                out.push(StreamEvent::JsonDelta {
                                    content_id: cid,
                                    json_delta: args.to_string(),
                                });
                            }
                        }
                    }
                }
            }
            "response.output_item.done" => {
                let Some(item) = v.get("item") else {
                    return;
                };
                if item.get("type").and_then(|s| s.as_str()) == Some("function_call") {
                    let existing_cid = item
                        .get("id")
                        .and_then(|s| s.as_str())
                        .and_then(|id| self.responses_tools_by_item_id.get(id).copied())
                        .or_else(|| {
                            v.get("output_index")
                                .and_then(|n| n.as_u64())
                                .and_then(|idx| self.openai_tools.get(&(idx as usize)).copied())
                        });
                    let cid = if let Some(cid) = existing_cid {
                        if !self.responses_tool_saw_delta.contains(&cid) {
                            if let Some(args) = item.get("arguments").and_then(|s| s.as_str()) {
                                if !args.is_empty() {
                                    self.responses_tool_saw_delta.insert(cid);
                                    out.push(StreamEvent::JsonDelta {
                                        content_id: cid,
                                        json_delta: args.to_string(),
                                    });
                                }
                            }
                        }
                        cid
                    } else {
                        let cid = self.responses_next_cid;
                        self.responses_next_cid += 1;
                        self.saw_tool_call = true;
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|s| s.as_str())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_resp_{cid}"));
                        let name = item.get("name").and_then(|s| s.as_str()).map(str::to_string);
                        out.push(StreamEvent::ContentStart {
                            content_id: cid,
                            block_type: "tool_use".into(),
                            tool_id: Some(call_id),
                            tool_name: name,
                            thought_signature: None,
                        });
                        if let Some(args) = item.get("arguments").and_then(|s| s.as_str()) {
                            if !args.is_empty() {
                                out.push(StreamEvent::JsonDelta {
                                    content_id: cid,
                                    json_delta: args.to_string(),
                                });
                            }
                        }
                        cid
                    };
                    if self.responses_open_tools.remove(&cid) {
                        out.push(StreamEvent::ContentEnd { content_id: cid });
                    } else if existing_cid.is_none() {
                        out.push(StreamEvent::ContentEnd { content_id: cid });
                    }
                    if let Some(idx) = v.get("output_index").and_then(|n| n.as_u64()) {
                        self.openai_tools.remove(&(idx as usize));
                    }
                }
            }
            "response.completed" | "response.incomplete" => {
                if let Some(u) = v.pointer("/response/usage").filter(|u| u.is_object()) {
                    let input_tokens = u
                        .get("input_tokens")
                        .or_else(|| u.get("prompt_tokens"))
                        .and_then(|n| n.as_u64());
                    let output_tokens = u
                        .get("output_tokens")
                        .or_else(|| u.get("completion_tokens"))
                        .and_then(|n| n.as_u64());
                    let cache_read = u
                        .pointer("/input_tokens_details/cached_tokens")
                        .and_then(|n| n.as_u64())
                        .filter(|&n| n > 0);
                    if input_tokens.is_some() || output_tokens.is_some() {
                        out.push(StreamEvent::Usage {
                            input_tokens,
                            output_tokens,
                            cache_read_tokens: cache_read,
                        });
                    }
                }
                if !self.finished {
                    self.close_open_blocks(out);
                    out.push(StreamEvent::MessageDelta {
                        stop_reason: Some(if self.saw_tool_call {
                            "tool_use".into()
                        } else {
                            "message_end".into()
                        }),
                    });
                    out.push(StreamEvent::MessageStop);
                    self.finished = true;
                }
            }
            "response.failed" | "error" => {
                let msg = v
                    .pointer("/response/error/message")
                    .or_else(|| v.pointer("/error/message"))
                    .or_else(|| v.get("message"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("OpenAI Responses API error")
                    .to_string();
                out.push(StreamEvent::Error {
                    code: "openai_responses_error".into(),
                    message: msg,
                });
                self.finished = true;
            }
            _ => {
                if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
                    let msg = err
                        .get("message")
                        .and_then(|s| s.as_str())
                        .unwrap_or("OpenAI Responses API error")
                        .to_string();
                    out.push(StreamEvent::Error {
                        code: "openai_responses_error".into(),
                        message: msg,
                    });
                    self.finished = true;
                }
            }
        }
    }

    fn handle_gemini(&mut self, v: &J, out: &mut Vec<StreamEvent>) {
        if let Some(err) = v.get("error") {
            let msg = err
                .get("message")
                .and_then(|s| s.as_str())
                .unwrap_or("Gemini API error")
                .to_string();
            out.push(StreamEvent::Error {
                code: "gemini_error".into(),
                message: msg,
            });
            self.finished = true;
            return;
        }
        // Cloud Code Assist / Antigravity wraps each SSE event in `{"response": { ... }}`.
        let v = v.get("response").unwrap_or(v);
        if let Some(err) = v.get("error") {
            let msg = err
                .get("message")
                .and_then(|s| s.as_str())
                .unwrap_or("Antigravity API error")
                .to_string();
            out.push(StreamEvent::Error {
                code: "antigravity_error".into(),
                message: msg,
            });
            self.finished = true;
            return;
        }
        if let Some(um) = v.get("usageMetadata") {
            let prompt_tokens = um.get("promptTokenCount").and_then(|n| n.as_u64());
            let cand = um.get("candidatesTokenCount").and_then(|n| n.as_u64());
            let thoughts = um.get("thoughtsTokenCount").and_then(|n| n.as_u64()).unwrap_or(0);
            let output_tokens = cand.map(|c| c + thoughts).or_else(|| (thoughts > 0).then_some(thoughts));
            let cache_read = um
                .get("cachedContentTokenCount")
                .and_then(|n| n.as_u64())
                .filter(|&n| n > 0);
            if prompt_tokens.is_some() || output_tokens.is_some() {
                out.push(StreamEvent::Usage {
                    input_tokens: prompt_tokens,
                    output_tokens,
                    cache_read_tokens: cache_read,
                });
            }
        }
        let Some(parts) = v.pointer("/candidates/0/content/parts").and_then(|p| p.as_array()) else {
            return;
        };
        for part in parts {
            let is_thought = part.get("thought").and_then(|b| b.as_bool()).unwrap_or(false);
            if let Some(t) = part.get("text").and_then(|s| s.as_str()) {
                if !t.is_empty() {
                    if is_thought {
                        if !self.thinking_open {
                            self.thinking_open = true;
                            out.push(StreamEvent::ContentStart {
                                content_id: 1,
                                block_type: "thinking".into(),
                                tool_id: None,
                                tool_name: None,
                                thought_signature: None,
                            });
                        }
                        out.push(StreamEvent::ThinkingDelta {
                            content_id: 1,
                            thinking: t.to_string(),
                            signature: None,
                        });
                    } else {
                        if !self.text_open {
                            self.text_open = true;
                            out.push(StreamEvent::ContentStart {
                                content_id: 0,
                                block_type: "text".into(),
                                tool_id: None,
                                tool_name: None,
                                thought_signature: None,
                            });
                        }
                        out.push(StreamEvent::TextDelta {
                            content_id: 0,
                            text: t.to_string(),
                        });
                    }
                }
            }
            if let Some(fc) = part.get("functionCall") {
                let name = fc.get("name").and_then(|s| s.as_str()).unwrap_or("").to_string();
                let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                let sig = part
                    .get("thoughtSignature")
                    .and_then(|s| s.as_str())
                    .map(str::to_string);
                let cid = self.gemini_next_cid;
                self.gemini_next_cid += 1;
                self.saw_tool_call = true;
                let call_id = format!("call_gem_{cid}");
                out.push(StreamEvent::ContentStart {
                    content_id: cid,
                    block_type: "tool_use".into(),
                    tool_id: Some(call_id),
                    tool_name: Some(name),
                    thought_signature: sig,
                });
                let args_json = serde_json::to_string(&args).unwrap_or_else(|_| "{}".into());
                out.push(StreamEvent::JsonDelta {
                    content_id: cid,
                    json_delta: args_json,
                });
                out.push(StreamEvent::ContentEnd { content_id: cid });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native (`ureq`) Streaming Execution
// ---------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
pub fn stream_turn_native<F>(
    cfg: &ByokConfig,
    system: &str,
    messages: Vec<ApiMessage>,
    tools: &[ToolDefinition],
    session_id: Option<&str>,
    cancel: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    mut on_event: F,
) -> Result<(), String>
where
    F: FnMut(StreamEvent),
{
    use std::io::Read;
    use std::sync::atomic::Ordering;

    let mut working_cfg = cfg.clone();
    if working_cfg.provider == AssistantProvider::Antigravity {
        if ensure_antigravity_ready_native(&mut working_cfg)? {
            working_cfg.save();
        }
    }

    let PreparedRequest {
        url,
        headers,
        body,
        model_name,
        protocol,
        provider_label,
    } = prepare_request(&working_cfg, system, &messages, tools, session_id)?;
    // Release cloned message history immediately before network I/O & streaming.
    drop(messages);

    let agent = if working_cfg.provider == AssistantProvider::Antigravity {
        build_antigravity_agent(&working_cfg, 300)?
    } else {
        ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(300)))
            .http_status_as_error(false)
            .build()
            .new_agent()
    };

    const TRANSIENT_BACKOFF_MS: [u64; 2] = [600, 1500];
    let mut attempt = 0usize;
    let mut active_url = url.clone();
    let mut fallback_idx = ANTIGRAVITY_FALLBACK_ENDPOINTS
        .iter()
        .position(|ep| active_url.starts_with(ep));
    let resp = loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let mut req = agent.post(&active_url);
        for (k, v) in &headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req
            .send(body.as_slice())
            .map_err(|e| format!("{provider_label} request failed: {e}"))?;

        let status = resp.status().as_u16();
        if (200..300).contains(&status) {
            break resp;
        }
        let err_body = resp.into_body().read_to_string().unwrap_or_default();
        if working_cfg.provider == AssistantProvider::Antigravity
            && matches!(status, 403 | 429 | 503 | 529)
        {
            if let Some(idx) = fallback_idx {
                if let Some(next_ep) = ANTIGRAVITY_FALLBACK_ENDPOINTS.get(idx + 1) {
                    let prev_ep = ANTIGRAVITY_FALLBACK_ENDPOINTS[idx];
                    active_url = active_url.replacen(prev_ep, next_ep, 1);
                    fallback_idx = Some(idx + 1);
                    continue;
                }
            }
        }
        if matches!(status, 503 | 529) && attempt < TRANSIENT_BACKOFF_MS.len() {
            let delay_ms = TRANSIENT_BACKOFF_MS[attempt];
            attempt += 1;
            let mut waited = 0u64;
            while waited < delay_ms {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let step = (delay_ms - waited).min(50);
                std::thread::sleep(std::time::Duration::from_millis(step));
                waited += step;
            }
            continue;
        }
        let short: String = err_body.trim().chars().take(320).collect();
        return Err(format!("{provider_label} HTTP {status}: {short}"));
    };
    // Free the serialized JSON request buffer before entering the SSE read loop
    // so multi-hundred-KB prompts/screenshots do not sit in RAM while streaming.
    drop(body);
    drop(headers);
    drop(url);

    let mut reader = resp.into_body().into_reader();
    let mut decoder = SseDecoder::new(protocol, model_name);
    let mut buf = [0u8; 4096];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                for ev in decoder.push_bytes(&buf[..n]) {
                    on_event(ev);
                }
            }
            Err(e) => {
                return Err(format!("{provider_label} stream interrupted: {e}"));
            }
        }
    }
    if !cancel.load(Ordering::Relaxed) {
        for ev in decoder.finish() {
            on_event(ev);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Browser (`wasm32`) Streaming Execution via `window.fetch` + `ReadableStream`
// ---------------------------------------------------------------------------

#[cfg(target_arch = "wasm32")]
pub async fn stream_turn_web<F>(
    cfg: &ByokConfig,
    system: &str,
    messages: &[ApiMessage],
    tools: &[ToolDefinition],
    session_id: Option<&str>,
    cancel: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    mut on_event: F,
) -> Result<(), String>
where
    F: FnMut(StreamEvent),
{
    use std::sync::atomic::Ordering;
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::JsValue;
    use wasm_bindgen_futures::JsFuture;

    let prep = prepare_request(cfg, system, messages, tools, session_id)?;
    let win = web_sys::window().ok_or("No browser window")?;
    let fetch_fn = js_sys::Reflect::get(&win, &JsValue::from_str("fetch"))
        .map_err(|_| "window.fetch unavailable")?
        .dyn_into::<js_sys::Function>()
        .map_err(|_| "window.fetch is not a function")?;

    let init = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&init, &"method".into(), &"POST".into());
    let hdrs = js_sys::Object::new();
    for (k, v) in &prep.headers {
        let _ = js_sys::Reflect::set(&hdrs, &JsValue::from_str(k), &JsValue::from_str(v));
    }
    let _ = js_sys::Reflect::set(&init, &"headers".into(), &hdrs.into());
    let body_str = String::from_utf8_lossy(&prep.body).into_owned();
    let _ = js_sys::Reflect::set(&init, &"body".into(), &JsValue::from_str(&body_str));

    let resp_promise = fetch_fn
        .call2(&win, &JsValue::from_str(&prep.url), &init.into())
        .map_err(|e| format!("{} fetch failed: {e:?}", prep.provider_label))?
        .dyn_into::<js_sys::Promise>()
        .map_err(|_| "fetch did not return a Promise")?;
    let resp = JsFuture::from(resp_promise)
        .await
        .map_err(|e| format!("{} network error (CORS or offline?): {e:?}", prep.provider_label))?;

    let status = js_sys::Reflect::get(&resp, &"status".into())
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as u16;
    if !(200..300).contains(&status) {
        let err_txt = if let Ok(tf) = js_sys::Reflect::get(&resp, &"text".into())
            .and_then(|f| f.dyn_into::<js_sys::Function>())
        {
            if let Ok(p) = tf.call0(&resp).and_then(|v| v.dyn_into::<js_sys::Promise>()) {
                JsFuture::from(p)
                    .await
                    .ok()
                    .and_then(|v| v.as_string())
                    .unwrap_or_default()
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let short: String = err_txt.trim().chars().take(320).collect();
        return Err(format!("{} HTTP {status}: {short}", prep.provider_label));
    }

    let mut decoder = SseDecoder::new(prep.protocol, prep.model_name);
    let body = js_sys::Reflect::get(&resp, &"body".into()).unwrap_or(JsValue::NULL);
    if !body.is_null() && !body.is_undefined() {
        let get_reader = js_sys::Reflect::get(&body, &"getReader".into())
            .map_err(|_| "body.getReader missing")?
            .dyn_into::<js_sys::Function>()
            .map_err(|_| "body.getReader not a function")?;
        let reader = get_reader
            .call0(&body)
            .map_err(|e| format!("getReader failed: {e:?}"))?;
        let read_fn = js_sys::Reflect::get(&reader, &"read".into())
            .map_err(|_| "reader.read missing")?
            .dyn_into::<js_sys::Function>()
            .map_err(|_| "reader.read not a function")?;

        loop {
            if cancel.load(Ordering::Relaxed) {
                if let Ok(cf) = js_sys::Reflect::get(&reader, &"cancel".into())
                    .and_then(|f| f.dyn_into::<js_sys::Function>())
                {
                    let _ = cf.call0(&reader);
                }
                return Ok(());
            }
            let p = read_fn
                .call0(&reader)
                .map_err(|e| format!("reader.read failed: {e:?}"))?
                .dyn_into::<js_sys::Promise>()
                .map_err(|_| "reader.read did not return Promise")?;
            let chunk_obj = JsFuture::from(p)
                .await
                .map_err(|e| format!("{} stream read error: {e:?}", prep.provider_label))?;
            let done = js_sys::Reflect::get(&chunk_obj, &"done".into())
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if done {
                break;
            }
            if let Ok(val) = js_sys::Reflect::get(&chunk_obj, &"value".into()) {
                if !val.is_null() && !val.is_undefined() {
                    let arr = js_sys::Uint8Array::new(&val);
                    let mut bytes = vec![0u8; arr.length() as usize];
                    arr.copy_to(&mut bytes);
                    for ev in decoder.push_bytes(&bytes) {
                        on_event(ev);
                    }
                }
            }
        }
    }
    if !cancel.load(Ordering::Relaxed) {
        for ev in decoder.finish() {
            on_event(ev);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dynamic Model Discovery (`/models` APIs on both native & wasm32)
// ---------------------------------------------------------------------------

fn prepare_models_request(
    cfg: &ByokConfig,
    key: &ProviderKey,
) -> Result<(String, Vec<(String, String)>, bool), String> {
    match key {
        ProviderKey::Antigravity => Err("Antigravity uses built-in model presets".into()),
        ProviderKey::Anthropic => {
            let api_key = cfg
                .effective_api_key_for_key(key)
                .ok_or("No Anthropic API key configured")?;
            #[allow(unused_mut)]
            let mut headers = vec![
                ("x-api-key".into(), api_key),
                ("anthropic-version".into(), "2023-06-01".into()),
            ];
            #[cfg(target_arch = "wasm32")]
            headers.push(("anthropic-dangerous-direct-browser-access".into(), "true".into()));
            Ok((
                "https://api.anthropic.com/v1/models?limit=100".into(),
                headers,
                false,
            ))
        }
        ProviderKey::OpenAI => {
            let base = normalize_openai_base_url(&cfg.openai_base_url);
            let is_official_openai = base.to_ascii_lowercase().contains("api.openai.com");
            let mut headers = Vec::new();
            if let Some(k) = cfg.effective_api_key_for_key(key) {
                headers.push(("Authorization".into(), format!("Bearer {k}")));
            }
            Ok((format!("{base}/models"), headers, is_official_openai))
        }
        ProviderKey::Custom(id) => {
            let prov = cfg
                .custom_provider(id)
                .ok_or("Custom OpenAI-compatible provider not found")?;
            if prov.base_url.trim().is_empty() {
                return Err("Enter a base URL to fetch models".into());
            }
            let base = normalize_openai_base_url(&prov.base_url);
            let is_official_openai = base.to_ascii_lowercase().contains("api.openai.com");
            let mut headers = Vec::new();
            if let Some(k) = cfg.effective_api_key_for_key(key) {
                headers.push(("Authorization".into(), format!("Bearer {k}")));
            }
            Ok((format!("{base}/models"), headers, is_official_openai))
        }
        ProviderKey::Gemini => {
            let api_key = cfg
                .effective_api_key_for_key(key)
                .ok_or("No Gemini API key configured")?;
            Ok((
                "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200".into(),
                vec![("x-goog-api-key".into(), api_key)],
                false,
            ))
        }
    }
}

pub fn parse_models_response(
    provider: AssistantProvider,
    body: &str,
    is_official_openai: bool,
) -> Result<Vec<ModelOption>, String> {
    let v: J = serde_json::from_str(body)
        .map_err(|e| format!("Invalid {} models response: {e}", provider.label()))?;
    match provider {
        AssistantProvider::Antigravity => {
            let parsed = parse_antigravity_models_json(&v);
            if parsed.is_empty() {
                Ok(antigravity_preset_models())
            } else {
                Ok(parsed)
            }
        }
        AssistantProvider::Roblox => Ok(Vec::new()),
        AssistantProvider::Anthropic => {
            let arr = v
                .get("data")
                .and_then(|d| d.as_array())
                .ok_or("Missing 'data' in Anthropic models response")?;
            let mut out = Vec::new();
            for item in arr {
                let Some(id) = item.get("id").and_then(|s| s.as_str()).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let display_name = item
                    .get("display_name")
                    .and_then(|s| s.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                let context_window = item
                    .get("inputTokenLimit")
                    .or_else(|| item.get("context_window"))
                    .or_else(|| item.get("max_input_tokens"))
                    .and_then(|n| n.as_u64())
                    .filter(|&n| n > 0);
                out.push(ModelOption {
                    id: id.to_string(),
                    display_name,
                    context_window,
                });
            }
            Ok(out)
        }
        AssistantProvider::OpenAI | AssistantProvider::Custom => {
            let arr = v
                .get("data")
                .and_then(|d| d.as_array())
                .ok_or("Missing 'data' in OpenAI models response")?;
            let mut rows: Vec<(i64, ModelOption)> = Vec::new();
            for item in arr {
                let Some(id) = item.get("id").and_then(|s| s.as_str()).filter(|s| !s.is_empty()) else {
                    continue;
                };
                if is_official_openai && is_non_chat_openai_model(id) {
                    continue;
                }
                let created = item.get("created").and_then(|n| n.as_i64()).unwrap_or(0);
                let display_name = item
                    .get("name")
                    .and_then(|s| s.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                let context_window = item
                    .get("context_length")
                    .or_else(|| item.get("context_window"))
                    .or_else(|| item.get("max_context_length"))
                    .or_else(|| item.pointer("/top_provider/context_length"))
                    .and_then(|n| n.as_u64())
                    .filter(|&n| n > 0);
                rows.push((
                    created,
                    ModelOption {
                        id: id.to_string(),
                        display_name,
                        context_window,
                    },
                ));
            }
            // Newest models first, then alphabetical by ID.
            rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
            Ok(rows.into_iter().map(|(_, m)| m).collect())
        }
        AssistantProvider::Gemini => {
            let arr = v
                .get("models")
                .and_then(|d| d.as_array())
                .ok_or("Missing 'models' in Gemini models response")?;
            let mut out = Vec::new();
            for item in arr {
                let supports_gen = item
                    .get("supportedGenerationMethods")
                    .and_then(|m| m.as_array())
                    .is_some_and(|methods| {
                        methods
                            .iter()
                            .any(|x| x.as_str() == Some("generateContent"))
                    });
                if !supports_gen {
                    continue;
                }
                let Some(raw_name) = item.get("name").and_then(|s| s.as_str()) else {
                    continue;
                };
                let id = raw_name.strip_prefix("models/").unwrap_or(raw_name);
                if id.is_empty() {
                    continue;
                }
                let display_name = item
                    .get("displayName")
                    .and_then(|s| s.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                let context_window = item
                    .get("inputTokenLimit")
                    .or_else(|| item.get("context_window"))
                    .or_else(|| item.get("max_input_tokens"))
                    .and_then(|n| n.as_u64())
                    .filter(|&n| n > 0);
                out.push(ModelOption {
                    id: id.to_string(),
                    display_name,
                    context_window,
                });
            }
            // Prefer newest Gemini models near the top.
            out.reverse();
            Ok(out)
        }
    }
}

fn is_non_chat_openai_model(id: &str) -> bool {
    let lc = id.to_ascii_lowercase();
    const SKIP: &[&str] = &[
        "whisper",
        "tts-",
        "dall-e",
        "text-embedding",
        "embedding",
        "moderation",
        "babbage",
        "davinci",
        "gpt-image",
        "sora",
        "transcribe",
        "realtime",
        "audio-preview",
        "search-preview",
    ];
    SKIP.iter().any(|k| lc.contains(k))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn fetch_models_native(
    cfg: &ByokConfig,
    key: &ProviderKey,
) -> Result<Vec<ModelOption>, String> {
    if matches!(key, ProviderKey::Antigravity) {
        return fetch_antigravity_models_native(cfg);
    }
    let label = cfg.provider_label(key);
    let (url, headers, is_official_openai) = prepare_models_request(cfg, key)?;
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(20)))
        .http_status_as_error(false)
        .build()
        .new_agent();
    let mut req = agent.get(&url);
    for (k, v) in &headers {
        req = req.header(k.as_str(), v.as_str());
    }
    let resp = req
        .call()
        .map_err(|e| format!("Failed to list {label} models: {e}"))?;
    let status = resp.status().as_u16();
    let body = resp.into_body().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        let short: String = body.trim().chars().take(180).collect();
        return Err(format!("{label} HTTP {status}: {short}"));
    }
    parse_models_response(key.provider_kind(), &body, is_official_openai)
}

#[cfg(target_arch = "wasm32")]
pub async fn fetch_models_web(
    cfg: &ByokConfig,
    key: &ProviderKey,
) -> Result<Vec<ModelOption>, String> {
    if matches!(key, ProviderKey::Antigravity) {
        return Ok(antigravity_preset_models());
    }
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::JsValue;
    use wasm_bindgen_futures::JsFuture;

    let label = cfg.provider_label(key);
    let (url, headers, is_official_openai) = prepare_models_request(cfg, key)?;
    let win = web_sys::window().ok_or("No browser window")?;
    let fetch_fn = js_sys::Reflect::get(&win, &JsValue::from_str("fetch"))
        .map_err(|_| "window.fetch unavailable")?
        .dyn_into::<js_sys::Function>()
        .map_err(|_| "window.fetch is not a function")?;

    let init = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&init, &"method".into(), &"GET".into());
    let hdrs = js_sys::Object::new();
    for (k, v) in &headers {
        let _ = js_sys::Reflect::set(&hdrs, &JsValue::from_str(k), &JsValue::from_str(v));
    }
    let _ = js_sys::Reflect::set(&init, &"headers".into(), &hdrs.into());

    let p = fetch_fn
        .call2(&win, &JsValue::from_str(&url), &init.into())
        .map_err(|e| format!("{label} models fetch failed: {e:?}"))?
        .dyn_into::<js_sys::Promise>()
        .map_err(|_| "fetch did not return Promise")?;
    let resp = JsFuture::from(p)
        .await
        .map_err(|e| format!("{label} network error: {e:?}"))?;
    let status = js_sys::Reflect::get(&resp, &"status".into())
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as u16;
    let body = if let Ok(tf) = js_sys::Reflect::get(&resp, &"text".into())
        .and_then(|f| f.dyn_into::<js_sys::Function>())
    {
        if let Ok(tp) = tf.call0(&resp).and_then(|v| v.dyn_into::<js_sys::Promise>()) {
            JsFuture::from(tp)
                .await
                .ok()
                .and_then(|v| v.as_string())
                .unwrap_or_default()
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    if !(200..300).contains(&status) {
        let short: String = body.trim().chars().take(180).collect();
        return Err(format!("{label} HTTP {status}: {short}"));
    }
    parse_models_response(key.provider_kind(), &body, is_official_openai)
}

// ---------------------------------------------------------------------------
// Antigravity (Google OAuth + Cloud Code Assist v1internal)
// ---------------------------------------------------------------------------

pub fn antigravity_preset_models() -> Vec<ModelOption> {
    vec![
        ModelOption {
            id: "gemini-4-neon-high".into(),
            display_name: "Gemini 4 Neon (High)".into(),
            context_window: Some(1_048_576),
        },
        ModelOption {
            id: "gemini-4-carbon-high".into(),
            display_name: "Gemini 4 Carbon (High)".into(),
            context_window: Some(1_048_576),
        },
        ModelOption {
            id: "gemini-4-hydrogen-high".into(),
            display_name: "Gemini 4 Hydrogen (High)".into(),
            context_window: Some(1_048_576),
        },
        ModelOption {
            id: "claude-opus-5-5".into(),
            display_name: "Claude Opus 5.5".into(),
            context_window: Some(200_000),
        },
        ModelOption {
            id: "claude-sonnet-5-5".into(),
            display_name: "Claude Sonnet 5.5".into(),
            context_window: Some(200_000),
        },
    ]
}

fn should_skip_antigravity_model(id: &str, info: &J) -> bool {
    if info.get("disabled").and_then(|b| b.as_bool()).unwrap_or(false) {
        return true;
    }
    if info.get("isInternal").and_then(|b| b.as_bool()).unwrap_or(false) {
        return true;
    }
    if let Some(max_out) = info.get("maxOutputTokens").and_then(|n| n.as_i64()) {
        if max_out <= 0 {
            return true;
        }
    }
    let lc = id.to_ascii_lowercase();
    const SKIP: &[&str] = &[
        "tab_",
        "embedding",
        "imagen",
        "veo",
        "tts",
        "whisper",
        "moderation",
        "image-gen",
        "flash-image",
    ];
    SKIP.iter().any(|k| lc.contains(k))
}

fn antigravity_model_rank(id: &str, display_name: &str) -> u8 {
    let lc = format!("{} {}", id.to_ascii_lowercase(), display_name.to_ascii_lowercase());
    if lc.contains("neon") {
        0
    } else if lc.contains("helium") {
        1
    } else if lc.contains("carbon") {
        2
    } else if lc.contains("hydrogen") && !lc.contains("sonar") && !lc.contains("sonsr") {
        3
    } else if lc.contains("argon") {
        4
    } else if lc.contains("opus") {
        5
    } else if lc.contains("sonnet") {
        6
    } else if lc.contains("gemini") && !lc.contains("sonar") && !lc.contains("sonsr") {
        7
    } else if lc.contains("sonar") || lc.contains("sonsr") {
        8
    } else {
        9
    }
}

fn model_option_from_antigravity_entry(id: &str, info: &J) -> ModelOption {
    let display_name = info
        .get("displayName")
        .or_else(|| info.get("display_name"))
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(id)
        .to_string();
    let context_window = info
        .get("maxTokens")
        .or_else(|| info.get("inputTokenLimit"))
        .or_else(|| info.get("contextWindow"))
        .and_then(|n| n.as_u64());
    ModelOption {
        id: id.to_string(),
        display_name,
        context_window,
    }
}

fn parse_antigravity_models_json(v: &J) -> Vec<ModelOption> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    if let Some(map) = v.get("models").and_then(|m| m.as_object()) {
        // 1. Prefer the server's explicit Agent model picker order (`agentModelSorts`).
        if let Some(sorts) = v.get("agentModelSorts").and_then(|s| s.as_array()) {
            for sort in sorts {
                if let Some(groups) = sort.get("groups").and_then(|g| g.as_array()) {
                    for group in groups {
                        if let Some(ids) = group.get("modelIds").and_then(|m| m.as_array()) {
                            for raw in ids {
                                let Some(raw_id) = raw.as_str() else { continue };
                                let id = raw_id.strip_prefix("models/").unwrap_or(raw_id).trim();
                                if id.is_empty() {
                                    continue;
                                }
                                let info = map.get(raw_id).or_else(|| map.get(id));
                                let Some(info) = info else { continue };
                                if info.get("disabled").and_then(|b| b.as_bool()).unwrap_or(false) {
                                    continue;
                                }
                                if seen.insert(id.to_string()) {
                                    out.push(model_option_from_antigravity_entry(id, info));
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Append any remaining non-internal, non-disabled chat models from `models`.
        let mut extras = Vec::new();
        for (raw_id, info) in map {
            let id = raw_id.strip_prefix("models/").unwrap_or(raw_id).trim();
            if id.is_empty()
                || seen.contains(id)
                || should_skip_antigravity_model(id, info)
            {
                continue;
            }
            if seen.insert(id.to_string()) {
                extras.push(model_option_from_antigravity_entry(id, info));
            }
        }
        extras.sort_by(|a, b| {
            antigravity_model_rank(&a.id, &a.display_name)
                .cmp(&antigravity_model_rank(&b.id, &b.display_name))
                .then_with(|| a.display_name.cmp(&b.display_name))
                .then_with(|| a.id.cmp(&b.id))
        });
        out.extend(extras);
    } else if let Some(arr) = v.get("models").and_then(|m| m.as_array()) {
        for info in arr {
            let raw_id = info
                .get("name")
                .or_else(|| info.get("id"))
                .or_else(|| info.get("model"))
                .and_then(|s| s.as_str())
                .unwrap_or("");
            let id = raw_id.strip_prefix("models/").unwrap_or(raw_id).trim();
            if id.is_empty()
                || should_skip_antigravity_model(id, info)
                || !seen.insert(id.to_string())
            {
                continue;
            }
            out.push(model_option_from_antigravity_entry(id, info));
        }
        out.sort_by(|a, b| {
            antigravity_model_rank(&a.id, &a.display_name)
                .cmp(&antigravity_model_rank(&b.id, &b.display_name))
                .then_with(|| a.display_name.cmp(&b.display_name))
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    out
}

#[derive(Clone, Debug, Default)]
pub struct AntigravityQuotaBucket {
    pub bucket_id: String,
    pub display_name: String,
    pub window: String,
    pub remaining_fraction: f32,
    pub reset_time: String,
}

impl AntigravityQuotaBucket {
    pub fn percent_remaining(&self) -> u32 {
        (self.remaining_fraction.clamp(0.0, 1.0) * 100.0).round() as u32
    }
}

#[derive(Clone, Debug, Default)]
pub struct AntigravityQuotaGroup {
    pub display_name: String,
    pub five_hour: Option<AntigravityQuotaBucket>,
    pub weekly: Option<AntigravityQuotaBucket>,
}

#[derive(Clone, Debug, Default)]
pub struct AntigravityQuotaSummary {
    pub groups: Vec<AntigravityQuotaGroup>,
}

impl AntigravityQuotaSummary {
    pub fn group_for_model(&self, model: &str) -> Option<&AntigravityQuotaGroup> {
        let lc = model.to_ascii_lowercase();
        let is_3p = lc.contains("claude")
            || lc.contains("opus")
            || lc.contains("sonnet")
            || lc.contains("gpt");
        if is_3p {
            self.groups
                .iter()
                .find(|g| {
                    let n = g.display_name.to_ascii_lowercase();
                    n.contains("claude") || n.contains("gpt") || n.contains("3p")
                })
                .or_else(|| self.groups.first())
        } else {
            self.groups
                .iter()
                .find(|g| g.display_name.to_ascii_lowercase().contains("gemini"))
                .or_else(|| self.groups.first())
        }
    }
}

fn parse_json_f32(v: Option<&J>) -> Option<f32> {
    let val = v?;
    if let Some(f) = val.as_f64() {
        return Some(f as f32);
    }
    if let Some(s) = val.as_str() {
        return s.trim().parse::<f32>().ok();
    }
    None
}

fn parse_antigravity_quota_json(v: &J) -> Option<AntigravityQuotaSummary> {
    let groups_arr = v
        .get("groups")
        .or_else(|| v.get("quotaSummary").and_then(|q| q.get("groups")))
        .or_else(|| v.get("quota_summary").and_then(|q| q.get("groups")))
        .and_then(|g| g.as_array())?;
    let mut groups = Vec::new();
    for g in groups_arr {
        let display_name = g
            .get("displayName")
            .or_else(|| g.get("display_name"))
            .and_then(|s| s.as_str())
            .unwrap_or("Antigravity")
            .trim()
            .to_string();
        let mut five_hour = None;
        let mut weekly = None;
        if let Some(buckets) = g.get("buckets").and_then(|b| b.as_array()) {
            for b in buckets {
                if b.get("disabled").and_then(|d| d.as_bool()).unwrap_or(false) {
                    continue;
                }
                let bucket_id = b
                    .get("bucketId")
                    .or_else(|| b.get("bucket_id"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let b_name = b
                    .get("displayName")
                    .or_else(|| b.get("display_name"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let window = b
                    .get("window")
                    .or_else(|| b.get("refreshWindowLabel"))
                    .or_else(|| b.get("refresh_window_label"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let reset_time = b
                    .get("resetTime")
                    .or_else(|| b.get("reset_time"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                // Proto3 JSON omits 0.0 float values when a bucket is exhausted.
                let remaining_fraction = parse_json_f32(
                    b.get("remainingFraction")
                        .or_else(|| b.get("remaining_fraction")),
                )
                .map(|f| f.clamp(0.0, 1.0))
                .unwrap_or(0.0);

                let key_lc = format!(
                    "{} {} {}",
                    window.to_ascii_lowercase(),
                    bucket_id.to_ascii_lowercase(),
                    b_name.to_ascii_lowercase()
                );
                let bucket = AntigravityQuotaBucket {
                    bucket_id,
                    display_name: b_name,
                    window,
                    remaining_fraction,
                    reset_time,
                };
                if key_lc.contains("week") {
                    weekly = Some(bucket);
                } else if key_lc.contains("5h")
                    || key_lc.contains("five")
                    || key_lc.contains("5-hour")
                    || key_lc.contains("5 hour")
                    || key_lc.contains("short")
                {
                    five_hour = Some(bucket);
                }
            }
        }
        // If weekly quota is exhausted, the 5-hour window is effectively capped at 0%.
        if let (Some(wk), Some(fh)) = (weekly.as_ref(), five_hour.as_mut()) {
            if wk.remaining_fraction <= 0.0 {
                fh.remaining_fraction = 0.0;
            }
        }
        if five_hour.is_some() || weekly.is_some() {
            groups.push(AntigravityQuotaGroup {
                display_name,
                five_hour,
                weekly,
            });
        }
    }
    if groups.is_empty() {
        None
    } else {
        Some(AntigravityQuotaSummary { groups })
    }
}

fn parse_antigravity_quota_from_models_json(v: &J) -> Option<AntigravityQuotaSummary> {
    let map = v.get("models").and_then(|m| m.as_object())?;
    let mut gemini_min: Option<(f32, String)> = None;
    let mut third_party_min: Option<(f32, String)> = None;

    for (raw_id, info) in map {
        let Some(qi) = info.get("quotaInfo") else {
            continue;
        };
        let frac = qi
            .get("remainingFraction")
            .and_then(|n| n.as_f64())
            .map(|f| (f as f32).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let reset = qi
            .get("resetTime")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let lc = raw_id.to_ascii_lowercase();
        let target = if lc.contains("claude")
            || lc.contains("opus")
            || lc.contains("sonnet")
            || lc.contains("gpt")
        {
            &mut third_party_min
        } else if lc.contains("gemini")
            || lc.contains("neon")
            || lc.contains("helium")
            || lc.contains("carbon")
            || lc.contains("hydrogen")
            || lc.contains("argon")
        {
            &mut gemini_min
        } else {
            continue;
        };
        match target {
            Some((cur, _)) if frac >= *cur => {}
            _ => *target = Some((frac, reset)),
        }
    }

    let mut groups = Vec::new();
    if let Some((frac, reset)) = gemini_min {
        groups.push(AntigravityQuotaGroup {
            display_name: "Gemini Models".into(),
            five_hour: Some(AntigravityQuotaBucket {
                bucket_id: "gemini-5h".into(),
                display_name: "5-Hour Limit".into(),
                window: "5h".into(),
                remaining_fraction: frac,
                reset_time: reset,
            }),
            weekly: None,
        });
    }
    if let Some((frac, reset)) = third_party_min {
        groups.push(AntigravityQuotaGroup {
            display_name: "Claude & GPT Models".into(),
            five_hour: Some(AntigravityQuotaBucket {
                bucket_id: "3p-5h".into(),
                display_name: "5-Hour Limit".into(),
                window: "5h".into(),
                remaining_fraction: frac,
                reset_time: reset,
            }),
            weekly: None,
        });
    }
    if groups.is_empty() {
        None
    } else {
        Some(AntigravityQuotaSummary { groups })
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn fetch_antigravity_quota_native(cfg: &ByokConfig) -> Result<AntigravityQuotaSummary, String> {
    let mut working_cfg = cfg.clone();
    if let Ok(true) = ensure_antigravity_ready_native(&mut working_cfg) {
        working_cfg.save();
    }
    let access_token = working_cfg.antigravity_access_token.trim();
    if access_token.is_empty() {
        return Err("Not signed in to Antigravity.".into());
    }

    let primary_endpoint = working_cfg.effective_antigravity_endpoint();
    let mut payload = json!({});
    let project = working_cfg.antigravity_project_id.trim();
    if !project.is_empty() {
        payload["project"] = J::String(project.to_string());
    }
    let body_bytes = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());
    let agent = build_antigravity_agent(&working_cfg, 20)?;

    let mut endpoints = vec![primary_endpoint.clone()];
    if ANTIGRAVITY_FALLBACK_ENDPOINTS
        .iter()
        .any(|ep| ep.eq_ignore_ascii_case(&primary_endpoint))
    {
        for ep in ANTIGRAVITY_FALLBACK_ENDPOINTS {
            if !ep.eq_ignore_ascii_case(&primary_endpoint) {
                endpoints.push((*ep).to_string());
            }
        }
    }

    let mut last_err = String::from("Could not retrieve Antigravity quota.");
    for endpoint in &endpoints {
        let url = format!(
            "{}/v1internal:retrieveUserQuotaSummary",
            endpoint.trim_end_matches('/')
        );
        match agent
            .post(&url)
            .header("Authorization", &format!("Bearer {access_token}"))
            .header("Content-Type", "application/json")
            .header("User-Agent", ANTIGRAVITY_USER_AGENT)
            .send(body_bytes.as_slice())
        {
            Ok(resp) => {
                let status = resp.status().as_u16();
                let text = resp.into_body().read_to_string().unwrap_or_default();
                if (200..300).contains(&status) {
                    if let Ok(v) = serde_json::from_str::<J>(&text) {
                        if let Some(summary) = parse_antigravity_quota_json(&v) {
                            return Ok(summary);
                        }
                    }
                    last_err = format!("Quota HTTP {status}: unexpected payload");
                } else {
                    let short: String = text.trim().chars().take(120).collect();
                    last_err = format!("Quota HTTP {status}: {short}");
                }
            }
            Err(e) => {
                last_err = format!("Quota request failed: {e}");
            }
        }
    }

    // Fallback: extract per-model quotaInfo from fetchAvailableModels (5-hour window only).
    for endpoint in &endpoints {
        let url = format!(
            "{}/v1internal:fetchAvailableModels",
            endpoint.trim_end_matches('/')
        );
        if let Ok(resp) = agent
            .post(&url)
            .header("Authorization", &format!("Bearer {access_token}"))
            .header("Content-Type", "application/json")
            .header("User-Agent", ANTIGRAVITY_USER_AGENT)
            .send(body_bytes.as_slice())
        {
            if (200..300).contains(&resp.status().as_u16()) {
                if let Ok(text) = resp.into_body().read_to_string() {
                    if let Ok(v) = serde_json::from_str::<J>(&text) {
                        if let Some(summary) = parse_antigravity_quota_from_models_json(&v) {
                            return Ok(summary);
                        }
                    }
                }
            }
        }
    }

    Err(last_err)
}

#[cfg(not(target_arch = "wasm32"))]
fn fetch_antigravity_models_native(cfg: &ByokConfig) -> Result<Vec<ModelOption>, String> {
    let mut working_cfg = cfg.clone();
    if let Ok(true) = ensure_antigravity_ready_native(&mut working_cfg) {
        working_cfg.save();
    }
    let access_token = working_cfg.antigravity_access_token.trim();
    if access_token.is_empty() {
        return Ok(antigravity_preset_models());
    }

    let primary_endpoint = working_cfg.effective_antigravity_endpoint();
    let mut payload = json!({});
    let project = working_cfg.antigravity_project_id.trim();
    if !project.is_empty() {
        payload["project"] = J::String(project.to_string());
    }
    let body_bytes = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());

    let Ok(agent) = build_antigravity_agent(&working_cfg, 20) else {
        return Ok(antigravity_preset_models());
    };

    let mut endpoints = vec![primary_endpoint.clone()];
    if ANTIGRAVITY_FALLBACK_ENDPOINTS
        .iter()
        .any(|ep| ep.eq_ignore_ascii_case(&primary_endpoint))
    {
        for ep in ANTIGRAVITY_FALLBACK_ENDPOINTS {
            if !ep.eq_ignore_ascii_case(&primary_endpoint) {
                endpoints.push((*ep).to_string());
            }
        }
    }

    for endpoint in endpoints {
        let url = format!(
            "{}/v1internal:fetchAvailableModels",
            endpoint.trim_end_matches('/')
        );
        if let Ok(resp) = agent
            .post(&url)
            .header("Authorization", &format!("Bearer {access_token}"))
            .header("Content-Type", "application/json")
            .header("User-Agent", ANTIGRAVITY_USER_AGENT)
            .send(body_bytes.as_slice())
        {
            if (200..300).contains(&resp.status().as_u16()) {
                if let Ok(text) = resp.into_body().read_to_string() {
                    if let Ok(v) = serde_json::from_str::<J>(&text) {
                        let parsed = parse_antigravity_models_json(&v);
                        if !parsed.is_empty() {
                            return Ok(parsed);
                        }
                    }
                }
            }
        }
    }

    Ok(antigravity_preset_models())
}

fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        }
    }
    out
}

fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                use std::fmt::Write as _;
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

fn url_decode_component(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_query_param(raw: &str, name: &str) -> Option<String> {
    let query = raw.split_once('?').map(|(_, q)| q).unwrap_or(raw);
    let query = query.split('#').next().unwrap_or(query);
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k.trim() == name {
                let decoded = url_decode_component(v.trim());
                if !decoded.is_empty() {
                    return Some(decoded);
                }
            }
        }
    }
    None
}

fn now_unix_ms() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
}

/// Generates a fresh PKCE `(code_verifier, code_challenge, state)` tuple for Google OAuth.
pub fn generate_antigravity_pkce() -> (String, String, String) {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = now_unix_ms();
    let stack_addr = (&seq as *const u64) as usize;

    let mut h1 = Sha256::new();
    h1.update(b"rustudio-antigravity-pkce-v1:");
    h1.update(now.to_le_bytes());
    h1.update(seq.to_le_bytes());
    h1.update(stack_addr.to_le_bytes());
    let verifier_bytes = h1.finalize();
    let verifier = base64url_encode(&verifier_bytes);

    let challenge = base64url_encode(&Sha256::digest(verifier.as_bytes()));

    let mut h2 = Sha256::new();
    h2.update(b"rustudio-antigravity-state-v1:");
    h2.update(verifier.as_bytes());
    h2.update(seq.to_le_bytes());
    let state = base64url_encode(&h2.finalize()[..16]);

    (verifier, challenge, state)
}

/// Builds the Google OAuth 2.0 authorization URL for manual copy-link / paste-code sign-in.
pub fn build_antigravity_oauth_url(
    cfg: &ByokConfig,
    code_challenge: &str,
    state: &str,
) -> String {
    let client_id = cfg.effective_antigravity_client_id();
    format!(
        "https://accounts.google.com/o/oauth2/v2/auth?client_id={}&redirect_uri={}&response_type=code&scope={}&access_type=offline&prompt=consent&code_challenge={}&code_challenge_method=S256&state={}",
        url_encode_component(&client_id),
        url_encode_component(ANTIGRAVITY_REDIRECT_URI),
        url_encode_component(ANTIGRAVITY_OAUTH_SCOPES),
        url_encode_component(code_challenge),
        url_encode_component(state),
    )
}

#[derive(Clone, Debug)]
pub struct AntigravityAuthResult {
    pub access_token: String,
    pub refresh_token: String,
    pub token_expiry_ms: u64,
    pub project_id: String,
    pub email: String,
}

#[cfg(not(target_arch = "wasm32"))]
fn build_antigravity_agent(cfg: &ByokConfig, timeout_secs: u64) -> Result<ureq::Agent, String> {
    let mut builder = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .http_status_as_error(false);
    if let Some(proxy_url) = cfg.effective_antigravity_proxy() {
        let proxy = ureq::Proxy::new(&proxy_url)
            .map_err(|e| format!("Invalid Antigravity proxy URL '{proxy_url}': {e}"))?;
        builder = builder.proxy(Some(proxy));
    }
    Ok(builder.build().new_agent())
}

#[cfg(not(target_arch = "wasm32"))]
fn oauth_post_form_native(cfg: &ByokConfig, form_body: &str) -> Result<J, String> {
    let agent = build_antigravity_agent(cfg, 30)?;
    let resp = agent
        .post("https://oauth2.googleapis.com/token")
        .header("Content-Type", "application/x-www-form-urlencoded")
        .send(form_body.as_bytes())
        .map_err(|e| format!("Google OAuth token request failed: {e}"))?;
    let status = resp.status().as_u16();
    let body = resp.into_body().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        let short: String = body.trim().chars().take(320).collect();
        return Err(format!("Google OAuth HTTP {status}: {short}"));
    }
    serde_json::from_str(&body).map_err(|e| format!("Invalid Google OAuth response: {e}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn fetch_google_userinfo_email_native(cfg: &ByokConfig, access_token: &str) -> Option<String> {
    let agent = build_antigravity_agent(cfg, 15).ok()?;
    let resp = agent
        .get("https://www.googleapis.com/oauth2/v2/userinfo")
        .header("Authorization", &format!("Bearer {access_token}"))
        .call()
        .ok()?;
    if !(200..300).contains(&resp.status().as_u16()) {
        return None;
    }
    let body = resp.into_body().read_to_string().ok()?;
    let v: J = serde_json::from_str(&body).ok()?;
    v.get("email")
        .and_then(|s| s.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_companion_project(v: &J) -> Option<String> {
    let p = v.get("cloudaicompanionProject")?;
    if let Some(s) = p.as_str().filter(|s| !s.trim().is_empty()) {
        return Some(s.trim().to_string());
    }
    p.get("id")
        .and_then(|s| s.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn load_code_assist_project_native(
    cfg: &ByokConfig,
    endpoint: &str,
    access_token: &str,
    preferred_project: &str,
) -> Option<String> {
    let agent = build_antigravity_agent(cfg, 20).ok()?;
    let mut payload = json!({
        "metadata": {
            "ideType": "ANTIGRAVITY",
            "platform": "PLATFORM_UNSPECIFIED",
            "pluginType": "GEMINI"
        }
    });
    if !preferred_project.trim().is_empty() {
        payload["cloudaicompanionProject"] = J::String(preferred_project.trim().to_string());
    }
    let url = format!("{}/v1internal:loadCodeAssist", endpoint.trim_end_matches('/'));
    let resp = agent
        .post(&url)
        .header("Authorization", &format!("Bearer {access_token}"))
        .header("Content-Type", "application/json")
        .header("User-Agent", ANTIGRAVITY_USER_AGENT)
        .header("X-Goog-Api-Client", ANTIGRAVITY_API_CLIENT)
        .header("Client-Metadata", ANTIGRAVITY_CLIENT_METADATA)
        .send(serde_json::to_vec(&payload).ok()?.as_slice())
        .ok()?;
    if !(200..300).contains(&resp.status().as_u16()) {
        return None;
    }
    let body = resp.into_body().read_to_string().ok()?;
    let v: J = serde_json::from_str(&body).ok()?;
    if let Some(proj) = extract_companion_project(&v) {
        return Some(proj);
    }

    // Best-effort onboardUser if account has a default tier but no provisioned project yet.
    let tier_id = v
        .get("allowedTiers")
        .and_then(|t| t.as_array())
        .and_then(|arr| {
            arr.iter()
                .find(|t| t.get("isDefault").and_then(|b| b.as_bool()).unwrap_or(false))
                .or_else(|| arr.first())
        })
        .and_then(|t| t.get("id"))
        .and_then(|s| s.as_str())
        .unwrap_or("free-tier");

    let onboard_url = format!("{}/v1internal:onboardUser", endpoint.trim_end_matches('/'));
    let onboard_payload = json!({
        "tierId": tier_id,
        "metadata": {
            "ideType": "ANTIGRAVITY",
            "platform": "PLATFORM_UNSPECIFIED",
            "pluginType": "GEMINI"
        }
    });
    let ob_resp = agent
        .post(&onboard_url)
        .header("Authorization", &format!("Bearer {access_token}"))
        .header("Content-Type", "application/json")
        .header("User-Agent", ANTIGRAVITY_USER_AGENT)
        .header("X-Goog-Api-Client", ANTIGRAVITY_API_CLIENT)
        .header("Client-Metadata", ANTIGRAVITY_CLIENT_METADATA)
        .send(serde_json::to_vec(&onboard_payload).ok()?.as_slice())
        .ok()?;
    if !(200..300).contains(&ob_resp.status().as_u16()) {
        return None;
    }
    let ob_body = ob_resp.into_body().read_to_string().ok()?;
    let ob_v: J = serde_json::from_str(&ob_body).ok()?;
    ob_v.get("response")
        .and_then(extract_companion_project)
        .or_else(|| extract_companion_project(&ob_v))
}

/// Exchanges a pasted Google OAuth authorization code, redirect URL, raw `ya29.` access token,
/// or JSON credentials blob for an active Antigravity session.
#[cfg(not(target_arch = "wasm32"))]
pub fn exchange_antigravity_auth_input_native(
    cfg: &ByokConfig,
    raw_input: &str,
    code_verifier: &str,
) -> Result<AntigravityAuthResult, String> {
    let trimmed = raw_input.trim();
    if trimmed.is_empty() {
        return Err("Paste the authorization code, redirect URL, or OAuth token first.".into());
    }

    let mut access_token = String::new();
    let mut refresh_token = String::new();
    let mut token_expiry_ms = 0u64;
    let mut project_id = cfg.antigravity_project_id.trim().to_string();

    if trimmed.starts_with('{') {
        let v: J = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid JSON credentials: {e}"))?;
        access_token = v
            .get("access_token")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        refresh_token = v
            .get("refresh_token")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        token_expiry_ms = v
            .get("expiry_date")
            .or_else(|| v.get("token_expiry_ms"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0);
        if let Some(p) = v
            .get("project_id")
            .or_else(|| v.get("cloudaicompanionProject"))
            .and_then(|s| s.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            project_id = p.trim().to_string();
        }
        if access_token.is_empty() && refresh_token.is_empty() {
            return Err("JSON must contain 'access_token' or 'refresh_token'.".into());
        }
    } else if let Some(tok) = trimmed
        .strip_prefix("Bearer ")
        .or_else(|| trimmed.strip_prefix("bearer "))
        .filter(|s| !s.trim().is_empty())
        .or_else(|| trimmed.starts_with("ya29.").then_some(trimmed))
    {
        access_token = tok.trim().to_string();
    } else {
        let code = extract_query_param(trimmed, "code").unwrap_or_else(|| trimmed.to_string());
        let redirect_uri = if (trimmed.starts_with("http://") || trimmed.starts_with("https://"))
            && trimmed.contains("code=")
        {
            trimmed
                .split('?')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or(ANTIGRAVITY_REDIRECT_URI)
        } else {
            ANTIGRAVITY_REDIRECT_URI
        };
        let client_id = cfg.effective_antigravity_client_id();
        let client_secret = cfg.antigravity_client_secret.trim();
        let mut form = format!(
            "grant_type=authorization_code&code={}&client_id={}&redirect_uri={}",
            url_encode_component(&code),
            url_encode_component(&client_id),
            url_encode_component(redirect_uri),
        );
        if !code_verifier.trim().is_empty() {
            form.push_str("&code_verifier=");
            form.push_str(&url_encode_component(code_verifier.trim()));
        }
        if !client_secret.is_empty() {
            form.push_str("&client_secret=");
            form.push_str(&url_encode_component(client_secret));
        }
        let v = oauth_post_form_native(cfg, &form).map_err(|e| {
            if client_secret.is_empty() && e.contains("client_secret") {
                "Google Desktop OAuth requires a Client Secret — enter it under Advanced → Client Secret (or paste a ya29. access token / JSON credentials directly).".to_string()
            } else {
                e
            }
        })?;
        access_token = v
            .get("access_token")
            .and_then(|s| s.as_str())
            .ok_or("Google OAuth response missing access_token")?
            .to_string();
        refresh_token = v
            .get("refresh_token")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        let expires_in = v.get("expires_in").and_then(|n| n.as_u64()).unwrap_or(3600);
        token_expiry_ms = now_unix_ms().saturating_add(expires_in.saturating_mul(1000));
    }

    if access_token.is_empty() && !refresh_token.is_empty() {
        let mut tmp = cfg.clone();
        tmp.antigravity_refresh_token = refresh_token.clone();
        refresh_antigravity_token_native(&mut tmp)?;
        access_token = tmp.antigravity_access_token;
        token_expiry_ms = tmp.antigravity_token_expiry_ms;
    }

    let endpoint = cfg.effective_antigravity_endpoint();
    if project_id.is_empty() {
        if let Some(discovered) = load_code_assist_project_native(cfg, &endpoint, &access_token, "") {
            project_id = discovered;
        }
    }
    let email = fetch_google_userinfo_email_native(cfg, &access_token).unwrap_or_default();

    Ok(AntigravityAuthResult {
        access_token,
        refresh_token,
        token_expiry_ms,
        project_id,
        email,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn refresh_antigravity_token_native(cfg: &mut ByokConfig) -> Result<(), String> {
    let refresh_token = cfg.antigravity_refresh_token.trim();
    if refresh_token.is_empty() {
        return Err("Antigravity OAuth session expired. Please sign in again.".into());
    }
    let client_id = cfg.effective_antigravity_client_id();
    let client_secret = cfg.antigravity_client_secret.trim();
    let mut form = format!(
        "grant_type=refresh_token&refresh_token={}&client_id={}",
        url_encode_component(refresh_token),
        url_encode_component(&client_id),
    );
    if !client_secret.is_empty() {
        form.push_str("&client_secret=");
        form.push_str(&url_encode_component(client_secret));
    }
    let v = oauth_post_form_native(cfg, &form)?;
    let access_token = v
        .get("access_token")
        .and_then(|s| s.as_str())
        .ok_or("Google OAuth refresh response missing access_token")?
        .to_string();
    let expires_in = v.get("expires_in").and_then(|n| n.as_u64()).unwrap_or(3600);
    cfg.antigravity_access_token = access_token;
    cfg.antigravity_token_expiry_ms = now_unix_ms().saturating_add(expires_in.saturating_mul(1000));
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_antigravity_ready_native(cfg: &mut ByokConfig) -> Result<bool, String> {
    let mut changed = false;
    let now = now_unix_ms();
    let needs_refresh = cfg.antigravity_access_token.trim().is_empty()
        || (cfg.antigravity_token_expiry_ms > 0
            && now.saturating_add(120_000) >= cfg.antigravity_token_expiry_ms);
    if needs_refresh && !cfg.antigravity_refresh_token.trim().is_empty() {
        refresh_antigravity_token_native(cfg)?;
        changed = true;
    }
    if cfg.antigravity_project_id.trim().is_empty() && !cfg.antigravity_access_token.trim().is_empty()
    {
        let ep = cfg.effective_antigravity_endpoint();
        if let Some(proj) =
            load_code_assist_project_native(cfg, &ep, cfg.antigravity_access_token.trim(), "")
        {
            cfg.antigravity_project_id = proj;
            changed = true;
        }
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_gemini_schema_normalizes_union_types_and_oneof() {
        let raw = json!({
            "type": "object",
            "properties": {
                "plugin": { "type": ["string", "integer"] },
                "files": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            { "type": "string" },
                            { "type": "object", "properties": { "file": { "type": "string" } } }
                        ]
                    }
                }
            },
            "required": ["plugin"]
        });
        let clean = sanitize_gemini_schema(&raw);
        assert_eq!(clean["properties"]["plugin"]["type"], "string");
        assert_eq!(clean["properties"]["files"]["items"]["type"], "string");
    }

    fn assert_valid_gemini_schema(schema: &J, path: &str) {
        const ALLOWED_KEYS: &[&str] = &[
            "type",
            "format",
            "description",
            "nullable",
            "enum",
            "items",
            "minItems",
            "maxItems",
            "minLength",
            "maxLength",
            "pattern",
            "properties",
            "required",
        ];
        const VALID_TYPES: &[&str] = &[
            "string", "number", "integer", "boolean", "array", "object",
        ];

        let obj = schema
            .as_object()
            .unwrap_or_else(|| panic!("{path}: schema must be a JSON object, got {schema}"));

        for k in obj.keys() {
            assert!(
                ALLOWED_KEYS.contains(&k.as_str()),
                "{path}: disallowed Gemini Schema key {k:?} in {schema}"
            );
        }

        let ty = obj.get("type").map(|v| {
            let s = v
                .as_str()
                .unwrap_or_else(|| panic!("{path}: `type` must be a string, got {v}"));
            assert!(
                VALID_TYPES.contains(&s),
                "{path}: invalid Gemini `type` {s:?}"
            );
            s
        });

        if let Some(ev) = obj.get("enum") {
            assert_eq!(
                ty,
                Some("string"),
                "{path}: `enum` is only valid on `string` type, got type={ty:?} in {schema}"
            );
            let arr = ev
                .as_array()
                .unwrap_or_else(|| panic!("{path}: `enum` must be an array, got {ev}"));
            assert!(!arr.is_empty(), "{path}: `enum` must not be empty");
            for (i, item) in arr.iter().enumerate() {
                assert!(
                    item.is_string(),
                    "{path}.enum[{i}]: Gemini `enum` element must be a JSON string, got {item}"
                );
            }
        }

        if let Some(props_val) = obj.get("properties") {
            assert_eq!(
                ty,
                Some("object"),
                "{path}: `properties` is only valid on `object` type"
            );
            let props = props_val
                .as_object()
                .unwrap_or_else(|| panic!("{path}: `properties` must be an object"));
            assert!(
                !props.is_empty(),
                "{path}: `properties` must not be empty on `object` schema"
            );
            for (pk, pv) in props {
                assert_valid_gemini_schema(pv, &format!("{path}.properties.{pk}"));
            }
            if let Some(req_val) = obj.get("required") {
                let req = req_val
                    .as_array()
                    .unwrap_or_else(|| panic!("{path}: `required` must be an array"));
                assert!(!req.is_empty(), "{path}: `required` must not be empty");
                for r in req {
                    let name = r
                        .as_str()
                        .unwrap_or_else(|| panic!("{path}: `required` entry must be string"));
                    assert!(
                        props.contains_key(name),
                        "{path}: required property {name:?} missing from properties"
                    );
                }
            }
        } else {
            assert!(
                !obj.contains_key("required"),
                "{path}: `required` cannot appear without non-empty `properties`"
            );
        }

        if ty == Some("array") {
            let items = obj
                .get("items")
                .unwrap_or_else(|| panic!("{path}: `array` schema must include `items`"));
            assert_valid_gemini_schema(items, &format!("{path}.items"));
        } else {
            assert!(
                !obj.contains_key("items"),
                "{path}: `items` is only valid on `array` type"
            );
        }
    }

    #[test]
    fn sanitize_gemini_schema_strips_non_string_enums_and_preserves_allowed_values() {
        let raw = json!({
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "enum": [10, 25, 50, 100],
                    "description": "Page size (default 50)"
                },
                "limit_already_described": {
                    "type": "integer",
                    "enum": [10, 25, 50, 100],
                    "description": "Page size: 10, 25, 50, or 100 (default 50)"
                },
                "scale": {
                    "type": "number",
                    "enum": [0.5, 1.0, 2.0]
                },
                "flag": {
                    "type": "boolean",
                    "enum": [true]
                },
                "mixed_on_string": {
                    "type": "string",
                    "enum": ["auto", 10, 25],
                    "description": "Mode."
                },
                "untyped_ints": {
                    "enum": [1, 2, 3]
                },
                "untyped_strings": {
                    "enum": ["Asc", "Desc"]
                },
                "upper_string_enum": {
                    "type": "STRING",
                    "enum": ["Edit", "Server"]
                },
                "empty_enum": {
                    "type": "string",
                    "enum": []
                },
                "string_values_on_int": {
                    "type": "integer",
                    "enum": ["10", "25"]
                }
            }
        });

        let clean = sanitize_gemini_schema(&raw);
        assert_valid_gemini_schema(&clean, "root");

        // Integer enum stripped, type kept, allowed values appended to description.
        assert_eq!(clean["properties"]["limit"]["type"], "integer");
        assert!(clean["properties"]["limit"].get("enum").is_none());
        assert_eq!(
            clean["properties"]["limit"]["description"],
            "Page size (default 50). Allowed values: 10, 25, 50, 100."
        );

        // Already-described values are not duplicated.
        assert!(clean["properties"]["limit_already_described"].get("enum").is_none());
        assert_eq!(
            clean["properties"]["limit_already_described"]["description"],
            "Page size: 10, 25, 50, or 100 (default 50)"
        );

        // Number and boolean enums stripped with descriptions added.
        assert_eq!(clean["properties"]["scale"]["type"], "number");
        assert!(clean["properties"]["scale"].get("enum").is_none());
        assert_eq!(
            clean["properties"]["scale"]["description"],
            "Allowed values: 0.5, 1.0, 2.0."
        );

        assert_eq!(clean["properties"]["flag"]["type"], "boolean");
        assert!(clean["properties"]["flag"].get("enum").is_none());
        assert_eq!(clean["properties"]["flag"]["description"], "Allowed value: true.");

        // Mixed enum on string stripped; existing period respected.
        assert_eq!(clean["properties"]["mixed_on_string"]["type"], "string");
        assert!(clean["properties"]["mixed_on_string"].get("enum").is_none());
        assert_eq!(
            clean["properties"]["mixed_on_string"]["description"],
            "Mode. Allowed values: auto, 10, 25."
        );

        // Untyped integer enum infers integer and strips enum.
        assert_eq!(clean["properties"]["untyped_ints"]["type"], "integer");
        assert!(clean["properties"]["untyped_ints"].get("enum").is_none());
        assert_eq!(
            clean["properties"]["untyped_ints"]["description"],
            "Allowed values: 1, 2, 3."
        );

        // Valid string enums (untyped or uppercase type) are preserved.
        assert_eq!(clean["properties"]["untyped_strings"]["type"], "string");
        assert_eq!(
            clean["properties"]["untyped_strings"]["enum"],
            json!(["Asc", "Desc"])
        );
        assert_eq!(clean["properties"]["upper_string_enum"]["type"], "string");
        assert_eq!(
            clean["properties"]["upper_string_enum"]["enum"],
            json!(["Edit", "Server"])
        );

        // Empty enum and string-typed enum on integer are stripped.
        assert!(clean["properties"]["empty_enum"].get("enum").is_none());
        assert!(clean["properties"]["string_values_on_int"].get("enum").is_none());
    }

    #[test]
    fn sanitize_gemini_schema_handles_unsupported_keywords_const_anyof_and_empty_objects() {
        let raw = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Test",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "mode": {
                    "const": "strict",
                    "default": "strict"
                },
                "version": {
                    "const": 2,
                    "description": "Protocol version"
                },
                "nullable_anyof": {
                    "description": "Optional label",
                    "anyOf": [
                        { "type": "null" },
                        { "type": "string", "default": "hi" }
                    ]
                },
                "bare_array": {
                    "type": "array"
                },
                "empty_nested": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "required": ["mode", "nonexistent_prop"]
        });

        let clean = sanitize_gemini_schema(&raw);
        assert_valid_gemini_schema(&clean, "root");

        assert!(clean.get("$schema").is_none());
        assert!(clean.get("title").is_none());
        assert!(clean.get("additionalProperties").is_none());
        assert_eq!(clean["required"], json!(["mode"]));

        // String const becomes single-element string enum; default stripped.
        assert_eq!(clean["properties"]["mode"]["type"], "string");
        assert_eq!(clean["properties"]["mode"]["enum"], json!(["strict"]));
        assert!(clean["properties"]["mode"].get("const").is_none());
        assert!(clean["properties"]["mode"].get("default").is_none());

        // Non-string const infers integer and notes allowed value in description.
        assert_eq!(clean["properties"]["version"]["type"], "integer");
        assert!(clean["properties"]["version"].get("const").is_none());
        assert!(clean["properties"]["version"].get("enum").is_none());
        assert_eq!(
            clean["properties"]["version"]["description"],
            "Protocol version. Allowed value: 2."
        );

        // anyOf picks non-null branch, preserves parent description & nullable.
        assert_eq!(clean["properties"]["nullable_anyof"]["type"], "string");
        assert_eq!(clean["properties"]["nullable_anyof"]["nullable"], true);
        assert_eq!(
            clean["properties"]["nullable_anyof"]["description"],
            "Optional label"
        );
        assert!(clean["properties"]["nullable_anyof"].get("default").is_none());

        // Array without items receives fallback items schema.
        assert_eq!(clean["properties"]["bare_array"]["items"]["type"], "string");

        // Empty nested object strips empty properties & required.
        assert_eq!(clean["properties"]["empty_nested"]["type"], "object");
        assert!(clean["properties"]["empty_nested"].get("properties").is_none());
        assert!(clean["properties"]["empty_nested"].get("required").is_none());
    }

    #[test]
    fn gemini_function_declarations_valid_for_all_registered_tools() {
        let msgs = vec![ApiMessage {
            role: "user".into(),
            content: vec![ContentBlock::Text {
                text: "List tools".into(),
            }],
        }];

        let sample_skill = super::super::skills::Skill {
            name: "sample-skill".into(),
            description: "Sample skill description".into(),
            path: std::path::PathBuf::from("/tmp/sample-skill/SKILL.md"),
        };
        let mut all_tool_sets: Vec<(&str, Vec<ToolDefinition>)> = vec![
            (
                "byok_agent",
                super::super::tools::byok_tool_definitions(false, true, &[]),
            ),
            (
                "byok_plan",
                super::super::tools::byok_tool_definitions(true, true, &[]),
            ),
            (
                "assistant_agent",
                super::super::tools::tool_definitions(false),
            ),
            (
                "assistant_plan",
                super::super::tools::tool_definitions(true),
            ),
        ];
        if let Some(skill_tool) = super::super::skills::tool_definition(&[sample_skill]) {
            all_tool_sets.push(("skill_tool", vec![skill_tool]));
        }
        // Also verify a synthetic tool with an integer enum (regression guard for future tools).
        all_tool_sets.push((
            "synthetic_int_enum",
            vec![ToolDefinition {
                name: "synthetic_paged".into(),
                description: "Synthetic paged tool".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "enum": [10, 25, 50, 100],
                            "description": "Page size (default 50)"
                        }
                    }
                }),
            }],
        ));

        for (set_name, tools) in all_tool_sets {
            assert!(!tools.is_empty(), "{set_name}: expected non-empty tools");
            let body = build_gemini_body(
                "gemini-2.5-flash",
                "You are helpful.",
                &msgs,
                &tools,
                ReasoningEffort::Auto,
            );
            let decls = body["tools"][0]["functionDeclarations"]
                .as_array()
                .unwrap_or_else(|| panic!("{set_name}: missing functionDeclarations"));
            assert_eq!(decls.len(), tools.len(), "{set_name}: decl count mismatch");

            for (idx, decl) in decls.iter().enumerate() {
                let name = decl["name"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{set_name}[{idx}]: missing name"));
                assert!(!name.is_empty(), "{set_name}[{idx}]: empty name");
                assert!(
                    decl["description"].as_str().is_some_and(|d| !d.is_empty()),
                    "{set_name}.{name}: missing description"
                );
                if let Some(params) = decl.get("parameters") {
                    assert_eq!(
                        params.get("type").and_then(|v| v.as_str()),
                        Some("object"),
                        "{set_name}.{name}: top-level parameters must be object"
                    );
                    assert!(
                        params
                            .get("properties")
                            .and_then(|v| v.as_object())
                            .is_some_and(|p| !p.is_empty()),
                        "{set_name}.{name}: top-level parameters must have non-empty properties (otherwise omit parameters)"
                    );
                    assert_valid_gemini_schema(params, &format!("{set_name}.{name}.parameters"));
                }
            }

            // Parameterless tools in BYOK agent mode (e.g. session_info, undo, stop) omit `parameters`.
            if set_name == "byok_agent" {
                let session_info = decls
                    .iter()
                    .find(|d| d["name"] == "session_info")
                    .expect("byok_agent must include session_info");
                assert!(
                    session_info.get("parameters").is_none(),
                    "parameterless tool `session_info` should omit `parameters`"
                );
            }
        }
    }

    #[test]
    fn anthropic_sse_decoder_parses_text_and_tool_use() {
        let mut dec = SseDecoder::new(SseProtocol::Anthropic, "claude-sonnet-4-6".into());
        let sse = concat!(
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi!\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_tree\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"depth\\\":2}\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let evs = dec.push_bytes(sse.as_bytes());
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::TextDelta { text, .. } if text == "Hi!")));
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::ContentStart { block_type, tool_name: Some(n), .. } if block_type == "tool_use" && n == "get_tree")));
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::MessageStop)));
    }

    #[test]
    fn openai_sse_decoder_parses_tool_calls() {
        let mut dec = SseDecoder::new(SseProtocol::OpenAiChat, "gpt-5.4".into());
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"run_luau\",\"arguments\":\"{\\\"code\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"print(1)\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4200,\"completion_tokens\":180,\"prompt_cache_hit_tokens\":3000}}\n\n",
            "data: [DONE]\n\n",
        );
        let evs = dec.push_bytes(sse.as_bytes());
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::ContentStart { tool_name: Some(n), .. } if n == "run_luau")));
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::MessageDelta { stop_reason: Some(s) } if s == "tool_use")));
        assert!(evs.iter().any(|e| matches!(
            e,
            StreamEvent::Usage {
                input_tokens: Some(4200),
                output_tokens: Some(180),
                cache_read_tokens: Some(3000),
            }
        )));
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::MessageStop)));
    }

    #[test]
    fn parse_models_response_handles_all_three_providers() {
        let ant = parse_models_response(
            AssistantProvider::Anthropic,
            r#"{"data":[{"id":"claude-sonnet-4-6","display_name":"Anthropic Sonnet 4.6"}]}"#,
            false,
        )
        .unwrap();
        assert_eq!(ant.len(), 1);
        assert_eq!(ant[0].id, "claude-sonnet-4-6");
        assert_eq!(ant[0].display_name, "Anthropic Sonnet 4.6");

        let oai = parse_models_response(
            AssistantProvider::OpenAI,
            r#"{"data":[{"id":"whisper-1","created":100},{"id":"gpt-4.1","created":200,"context_length":1047576},{"id":"gpt-5.4","created":300}]}"#,
            true,
        )
        .unwrap();
        assert_eq!(oai.len(), 2);
        assert_eq!(oai[0].id, "gpt-5.4");
        assert_eq!(oai[1].id, "gpt-4.1");
        assert_eq!(oai[1].context_window, Some(1_047_576));

        let gem = parse_models_response(
            AssistantProvider::Gemini,
            r#"{"models":[{"name":"models/embedding-001","supportedGenerationMethods":["embedContent"]},{"name":"models/gemini-2.5-flash","displayName":"Gemini 2.5 Flash","inputTokenLimit":1048576,"supportedGenerationMethods":["generateContent"]}]}"#,
            false,
        )
        .unwrap();
        assert_eq!(gem.len(), 1);
        assert_eq!(gem[0].id, "gemini-2.5-flash");
        assert_eq!(gem[0].display_name, "Gemini 2.5 Flash");
        assert_eq!(gem[0].context_window, Some(1_048_576));
    }

    #[test]
    fn openai_responses_request_and_sse_decoder() {
        let mut cfg = ByokConfig::default();
        let custom_id = cfg.add_custom_provider();
        if let Some(p) = cfg.custom_provider_mut(&custom_id) {
            p.name = "My Proxy".into();
            p.base_url = "https://proxy.example.com/v1/responses".into();
            p.api_key = "sk-proxy-123".into();
            p.model = "gpt-5.4".into();
            p.api_mode = OpenAiApiMode::Responses;
        }
        cfg.select_provider_key(Some(&ProviderKey::Custom(custom_id.clone())), None);
        cfg.reasoning_effort = ReasoningEffort::High;

        let msgs = vec![
            ApiMessage {
                role: "user".into(),
                content: vec![ContentBlock::Text {
                    text: "Inspect Workspace".into(),
                }],
            },
            ApiMessage {
                role: "assistant".into(),
                content: vec![ContentBlock::ToolUse {
                    id: "call_1".into(),
                    name: "get_tree".into(),
                    input: json!({ "depth": 2 }),
                    thought_signature: None,
                }],
            },
            ApiMessage {
                role: "user".into(),
                content: vec![ContentBlock::ToolResult {
                    id: "call_1".into(),
                    name: "get_tree".into(),
                    content: vec![json!({ "type": "text", "text": "Workspace" })],
                    is_error: Some(false),
                }],
            },
        ];
        let tools = vec![ToolDefinition {
            name: "get_tree".into(),
            description: "Read tree".into(),
            input_schema: json!({ "type": "object", "properties": {} }),
        }];

        let prep = prepare_request(&cfg, "Be concise.", &msgs, &tools, None).unwrap();
        assert_eq!(prep.url, "https://proxy.example.com/v1/responses");
        assert_eq!(prep.protocol, SseProtocol::OpenAiResponses);
        assert_eq!(prep.provider_label, "My Proxy");
        let body: J = serde_json::from_slice(&prep.body).unwrap();
        assert_eq!(body["instructions"], "Be concise.");
        assert_eq!(body["reasoning"]["effort"], "high");
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["name"], "get_tree");
        assert_eq!(body["input"][0]["type"], "message");
        assert_eq!(body["input"][1]["type"], "function_call");
        assert_eq!(body["input"][1]["call_id"], "call_1");
        assert_eq!(body["input"][2]["type"], "function_call_output");

        let (models_url, _, _) =
            prepare_models_request(&cfg, &ProviderKey::Custom(custom_id)).unwrap();
        assert_eq!(models_url, "https://proxy.example.com/v1/models");

        let mut dec = SseDecoder::new(SseProtocol::OpenAiResponses, "gpt-5.4".into());
        let sse = concat!(
            "event: response.reasoning_summary_text.delta\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"Checking tree\"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Here you go\"}\n\n",
            "event: response.output_item.added\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_abc\",\"name\":\"run_luau\",\"arguments\":\"\"}}\n\n",
            "event: response.function_call_arguments.delta\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":1,\"delta\":\"{\\\"code\\\":\\\"print(1)\\\"}\"}\n\n",
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_abc\",\"name\":\"run_luau\",\"arguments\":\"{\\\"code\\\":\\\"print(1)\\\"}\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":500,\"output_tokens\":42,\"input_tokens_details\":{\"cached_tokens\":100}}}}\n\n",
        );
        let evs = dec.push_bytes(sse.as_bytes());
        assert!(evs
            .iter()
            .any(|e| matches!(e, StreamEvent::ThinkingDelta { thinking, .. } if thinking == "Checking tree")));
        assert!(evs
            .iter()
            .any(|e| matches!(e, StreamEvent::TextDelta { text, .. } if text == "Here you go")));
        assert!(evs.iter().any(|e| matches!(
            e,
            StreamEvent::ContentStart {
                tool_id: Some(id),
                tool_name: Some(name),
                ..
            } if id == "call_abc" && name == "run_luau"
        )));
        assert!(evs
            .iter()
            .any(|e| matches!(e, StreamEvent::JsonDelta { json_delta, .. } if json_delta.contains("print(1)"))));
        assert!(evs.iter().any(|e| matches!(
            e,
            StreamEvent::Usage {
                input_tokens: Some(500),
                output_tokens: Some(42),
                cache_read_tokens: Some(100),
            }
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            StreamEvent::MessageDelta {
                stop_reason: Some(s)
            } if s == "tool_use"
        )));
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::MessageStop)));
    }

    #[test]
    fn reasoning_effort_maps_across_providers() {
        let msgs = vec![ApiMessage {
            role: "user".into(),
            content: vec![ContentBlock::Text { text: "hi".into() }],
        }];
        let ant_auto = build_anthropic_body("claude-sonnet-4-6", "sys", &msgs, &[], ReasoningEffort::Auto);
        assert!(ant_auto.get("thinking").is_none());

        let ant_high = build_anthropic_body("claude-sonnet-4-6", "sys", &msgs, &[], ReasoningEffort::High);
        assert_eq!(ant_high["thinking"]["type"], "adaptive");
        assert_eq!(ant_high["output_config"]["effort"], "high");

        let ant_legacy = build_anthropic_body("claude-3-7-sonnet", "sys", &msgs, &[], ReasoningEffort::Medium);
        assert_eq!(ant_legacy["thinking"]["type"], "enabled");
        assert_eq!(ant_legacy["thinking"]["budget_tokens"], 8192);

        let oai_max = build_openai_body("gpt-5.4", "sys", &msgs, &[], ReasoningEffort::Max);
        assert_eq!(oai_max["reasoning_effort"], "xhigh");
        let o3_max = build_openai_body("o3-mini", "sys", &msgs, &[], ReasoningEffort::Max);
        assert_eq!(o3_max["reasoning_effort"], "high");
        let o3_off = build_openai_body("o3-mini", "sys", &msgs, &[], ReasoningEffort::Off);
        assert!(o3_off.get("reasoning_effort").is_none());

        let gem_3 = build_gemini_body("gemini-3-flash-preview", "sys", &msgs, &[], ReasoningEffort::Low);
        assert_eq!(gem_3["generationConfig"]["thinkingConfig"]["thinkingLevel"], "LOW");
        let gem_25 = build_gemini_body("gemini-2.5-pro", "sys", &msgs, &[], ReasoningEffort::Medium);
        assert_eq!(gem_25["generationConfig"]["thinkingConfig"]["thinkingBudget"], 8192);
    }

    #[test]
    fn legacy_byok_config_deserializes_with_defaults() {
        let legacy = r#"{"provider":"openai","openai_api_key":"sk-test","openai_model":"gpt-4.1","openai_base_url":"https://api.openai.com/v1"}"#;
        let cfg: ByokConfig = serde_json::from_str(legacy).unwrap();
        assert_eq!(cfg.provider, AssistantProvider::OpenAI);
        assert_eq!(cfg.openai_api_mode, OpenAiApiMode::ChatCompletions);
        assert_eq!(cfg.reasoning_effort, ReasoningEffort::Auto);
        assert!(cfg.custom_providers.is_empty());
    }
}
