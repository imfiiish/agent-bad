use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    /// Base URL of an OpenAI-compatible API, e.g. `https://api.openai.com/v1`.
    pub base_url: String,
    /// Bearer token. May be empty for local servers that do not require auth.
    pub api_key: String,
    /// Model name passed to `/chat/completions`.
    pub model: String,
    /// Directory the agent is allowed to inspect and modify.
    pub workspace: String,
    /// Maximum number of model turns in a single request.
    pub max_tool_iterations: usize,
    /// Per-command timeout for `run_command`.
    pub command_timeout_secs: u64,
}

fn env_nonempty(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.trim().is_empty())
}

fn default_base_url() -> String {
    env_nonempty("OPENAI_BASE_URL")
        .or_else(|| env_nonempty("DEEPSEEK_BASE_URL"))
        .unwrap_or_else(|| "https://api.openai.com/v1".to_string())
}

fn is_deepseek_base_url(base_url: &str) -> bool {
    base_url.to_ascii_lowercase().contains("deepseek.com")
}

impl Default for Config {
    fn default() -> Self {
        let base_url = default_base_url();
        let model = env_nonempty("OPENAI_MODEL")
            .or_else(|| env_nonempty("DEEPSEEK_MODEL"))
            .unwrap_or_else(|| {
                if is_deepseek_base_url(&base_url) {
                    "deepseek-flash".to_string()
                } else {
                    "gpt-4o-mini".to_string()
                }
            });
        Self {
            base_url,
            api_key: env_nonempty("OPENAI_API_KEY")
                .or_else(|| env_nonempty("DEEPSEEK_API_KEY"))
                .unwrap_or_default(),
            model,
            workspace: env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| ".".to_string()),
            max_tool_iterations: 25,
            command_timeout_secs: 60,
        }
    }
}

impl Config {
    /// Load config from disk, then apply environment overrides for the
    /// OpenAI connection settings. Environment values always win so the app
    /// can be launched from scripts or CI without editing the config file.
    pub fn load() -> Self {
        let mut config = Self::default();
        if let Some(path) = config_path()
            && let Ok(text) = fs::read_to_string(&path)
            && let Ok(file_config) = serde_json::from_str::<Config>(&text)
        {
            config = file_config;
            if config.max_tool_iterations == 0 {
                config.max_tool_iterations = 25;
            }
            if config.command_timeout_secs == 0 {
                config.command_timeout_secs = 60;
            }
        }

        if let Some(v) = env_nonempty("OPENAI_BASE_URL") {
            config.base_url = v;
        } else if let Some(v) = env_nonempty("DEEPSEEK_BASE_URL") {
            config.base_url = v;
        }
        if let Ok(v) = env::var("OPENAI_API_KEY") {
            config.api_key = v;
        } else if let Ok(v) = env::var("DEEPSEEK_API_KEY") {
            config.api_key = v;
        }
        if let Some(v) = env_nonempty("OPENAI_MODEL") {
            config.model = v;
        } else if let Some(v) = env_nonempty("DEEPSEEK_MODEL") {
            config.model = v;
        } else if !config_path().map(|path| path.exists()).unwrap_or(false)
            && is_deepseek_base_url(&config.base_url)
        {
            config.model = "deepseek-flash".to_string();
        }
        if let Ok(v) = env::var("FORGE_WORKSPACE")
            && !v.trim().is_empty()
        {
            config.workspace = v;
        }
        config.normalize();
        config
    }

    pub fn normalize(&mut self) {
        self.base_url = self.base_url.trim().trim_end_matches('/').to_string();
        self.model = self.model.trim().to_string();
        self.api_key = self.api_key.trim().to_string();
        if let Ok(canonical) = fs::canonicalize(self.workspace.trim()) {
            self.workspace = canonical.to_string_lossy().to_string();
        } else {
            self.workspace = self.workspace.trim().to_string();
        }
    }

    /// Validate user-edited settings and return a friendly error message.
    pub fn validate(&mut self) -> Result<()> {
        self.normalize();
        if self.base_url.is_empty() {
            bail!("Base URL is required.");
        }
        if !(self.base_url.starts_with("http://") || self.base_url.starts_with("https://")) {
            bail!("Base URL must start with http:// or https://");
        }
        if self.model.is_empty() {
            bail!("Model name is required.");
        }
        if self.workspace.is_empty() {
            bail!("Workspace path is required.");
        }
        let workspace = Path::new(&self.workspace);
        if !workspace.exists() {
            bail!("Workspace does not exist: {}", self.workspace);
        }
        if !workspace.is_dir() {
            bail!("Workspace is not a directory: {}", self.workspace);
        }
        self.workspace = fs::canonicalize(workspace)
            .with_context(|| format!("Cannot access workspace: {}", self.workspace))?
            .to_string_lossy()
            .to_string();
        Ok(())
    }

    /// Persist config to the user config directory. The API key file is made
    /// private on Unix.
    pub fn save(&self) -> Result<()> {
        let path = config_path().context("Cannot determine config directory")?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&path, json)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }
}

pub fn config_path() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("forge").join("config.json"));
    }
    env::var("HOME").ok().map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("forge")
            .join("config.json")
    })
}
