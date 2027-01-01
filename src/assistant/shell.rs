//! Native ARM64-friendly mini-shell and Workspace filesystem for Rustudio Assistant.
//!
//! Operates inside the user-visible Documents `Workspace` folder
//! (`On My iPhone -> Rustudio -> Workspace` on iOS, `~/Documents/Rustudio/Workspace`
//! on desktop) so the user can drop arbitrary files (`.exe`, `.dll`, `.rbxl`, scripts,
//! logs, archives, etc.) via the iOS Files app and let Antigravity inspect, search,
//! download, and analyze them natively without iSH x86 emulation overhead.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};

const MAX_READ_BYTES: usize = 32 * 1024 * 1024; // 32 MiB cap for binary analysis
const MAX_OUTPUT_CHARS: usize = 28_000;

/// Stateful mini-shell session that the AI can start, operate, and stop on demand.
#[derive(Clone, Debug)]
pub struct MiniShellSession {
    pub running: bool,
    pub root: PathBuf,
    pub cwd: PathBuf,
    pub env: BTreeMap<String, String>,
    pub command_count: u64,
    /// When true (e.g. on jailbroken/TrollStore iOS or desktop), executes commands through
    /// the native host shell (`/var/jb/bin/sh` or `/bin/sh`) with automatic fallback to the
    /// built-in ARM64 Rust mini-shell if spawning is unavailable.
    pub use_host_shell: bool,
    /// Optional explicit path to the host shell binary (auto-detected when empty).
    pub host_shell_path: String,
}

impl Default for MiniShellSession {
    fn default() -> Self {
        let root = workspace_root_dir();
        Self {
            running: false,
            cwd: root.clone(),
            root,
            env: BTreeMap::new(),
            command_count: 0,
            use_host_shell: false,
            host_shell_path: String::new(),
        }
    }
}

/// Returns the user-visible Rustudio Documents root directory:
/// `<AppContainer>/Documents` on iOS (`On My iPhone -> Rustudio`),
/// `~/Documents/Rustudio` on desktop.
pub fn documents_root_dir() -> PathBuf {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let base = if cfg!(target_os = "ios") {
            dirs::document_dir()
                .or_else(|| dirs::home_dir().map(|h| h.join("Documents")))
                .unwrap_or_else(|| PathBuf::from("."))
        } else {
            dirs::document_dir()
                .or_else(|| dirs::home_dir().map(|h| h.join("Documents")))
                .unwrap_or_else(|| PathBuf::from("."))
                .join("Rustudio")
        };
        let _ = fs::create_dir_all(&base);
        fs::canonicalize(&base).unwrap_or(base)
    }
    #[cfg(target_arch = "wasm32")]
    {
        PathBuf::from("/documents")
    }
}

/// Auto-detects a native POSIX/Procursus shell binary (for jailbroken/TrollStore iOS or desktop).
pub fn detect_host_shell(override_path: &str) -> Option<String> {
    let trimmed = override_path.trim();
    if !trimmed.is_empty() {
        return Some(trimmed.to_string());
    }
    const CANDIDATES: &[&str] = &[
        "/var/jb/usr/bin/bash",
        "/var/jb/bin/bash",
        "/var/jb/bin/sh",
        "/var/jb/usr/bin/zsh",
        "/bin/bash",
        "/bin/sh",
    ];
    for c in CANDIDATES {
        if Path::new(c).exists() {
            return Some((*c).to_string());
        }
    }
    None
}

/// Resolves and ensures the user-visible Workspace directory.
/// On iOS this maps to `<AppContainer>/Documents/Workspace`, which appears directly in
/// the Files app under `On My iPhone -> Rustudio -> Workspace`.
pub fn workspace_root_dir() -> PathBuf {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let base = if cfg!(target_os = "ios") {
            dirs::document_dir()
                .or_else(|| dirs::home_dir().map(|h| h.join("Documents")))
                .unwrap_or_else(|| PathBuf::from("."))
                .join("Workspace")
        } else {
            dirs::document_dir()
                .or_else(|| dirs::home_dir().map(|h| h.join("Documents")))
                .unwrap_or_else(|| PathBuf::from("."))
                .join("Rustudio")
                .join("Workspace")
        };
        let _ = fs::create_dir_all(&base);
        fs::canonicalize(&base).unwrap_or(base)
    }
    #[cfg(target_arch = "wasm32")]
    {
        PathBuf::from("/workspace")
    }
}

/// Returns the parent `Documents` directory on iOS (or `Rustudio` dir on desktop) so
/// read-only access to sibling folders like `Projects`, `Logs`, `Screenshots` works if requested,
/// while keeping the shell sandboxed inside the app's Documents container.
fn sandbox_root_dir(workspace_root: &Path) -> PathBuf {
    workspace_root
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| workspace_root.to_path_buf())
}

impl MiniShellSession {
    pub fn start(&mut self) -> String {
        let root = workspace_root_dir();
        let _ = fs::create_dir_all(&root);
        self.root = root.clone();
        self.cwd = root.clone();
        self.running = true;
        self.command_count = 0;
        self.env.clear();
        self.env.insert("HOME".into(), "/workspace".into());
        self.env.insert("WORKSPACE".into(), "/workspace".into());
        self.env.insert("PWD".into(), "/workspace".into());
        self.env.insert("SHELL".into(), "rustudio-sh".into());
        let mode_line = if self.use_host_shell {
            match detect_host_shell(&self.host_shell_path) {
                Some(bin) => format!("Mode: native host shell ({bin}) with built-in fallback"),
                None => "Mode: host shell requested (no shell binary found; using built-in ARM64 mini-shell)".into(),
            }
        } else {
            "Mode: built-in ARM64 Rust mini-shell".into()
        };
        format!(
            "Mini-shell started.\n{mode_line}\nHost path: {}\nVirtual cwd: /workspace\nDrop files in the iOS Files app under: On My iPhone -> Rustudio -> Workspace",
            self.root.display()
        )
    }

    pub fn stop(&mut self) -> String {
        let cmds = self.command_count;
        self.running = false;
        self.env.clear();
        self.cwd = self.root.clone();
        self.command_count = 0;
        format!("Mini-shell stopped (executed {cmds} commands in session).")
    }

    pub fn status(&self) -> J {
        let host_bin = detect_host_shell(&self.host_shell_path);
        let active_mode = if self.use_host_shell && host_bin.is_some() {
            "host_shell"
        } else {
            "builtin"
        };
        json!({
            "running": self.running,
            "mode": active_mode,
            "use_host_shell": self.use_host_shell,
            "host_shell_bin": host_bin,
            "virtual_cwd": self.virtual_path(&self.cwd),
            "host_cwd": self.cwd.display().to_string(),
            "host_workspace": self.root.display().to_string(),
            "ios_files_path": "On My iPhone -> Rustudio -> Workspace",
            "commands_executed": self.command_count,
            "env": self.env,
        })
    }

    pub fn virtual_path(&self, p: &Path) -> String {
        if let Ok(rel) = p.strip_prefix(&self.root) {
            if rel.as_os_str().is_empty() {
                "/workspace".into()
            } else {
                format!("/workspace/{}", rel.to_string_lossy().replace('\\', "/"))
            }
        } else {
            let sandbox = sandbox_root_dir(&self.root);
            if let Ok(rel) = p.strip_prefix(&sandbox) {
                if rel.as_os_str().is_empty() {
                    "/documents".into()
                } else {
                    format!("/documents/{}", rel.to_string_lossy().replace('\\', "/"))
                }
            } else {
                p.display().to_string()
            }
        }
    }

    /// Resolves a user/AI path relative to `cwd` or `/workspace` or `/documents`,
    /// preventing directory traversal outside the app's Documents sandbox.
    pub fn resolve_path(&self, raw: &str) -> Result<PathBuf, String> {
        let trimmed = raw.trim();
        let base = if trimmed.is_empty() || trimmed == "~" || trimmed == "/workspace" {
            self.root.clone()
        } else if let Some(rest) = trimmed.strip_prefix("~/") {
            self.root.join(rest)
        } else if let Some(rest) = trimmed.strip_prefix("/workspace/") {
            self.root.join(rest)
        } else if trimmed == "/documents" {
            sandbox_root_dir(&self.root)
        } else if let Some(rest) = trimmed.strip_prefix("/documents/") {
            sandbox_root_dir(&self.root).join(rest)
        } else if trimmed.starts_with('/') {
            // Treat bare `/foo` as relative to `/workspace` for convenience.
            self.root.join(trimmed.trim_start_matches('/'))
        } else {
            self.cwd.join(trimmed)
        };

        let normalized = normalize_lexical(&base);
        let sandbox = normalize_lexical(&sandbox_root_dir(&self.root));
        if !normalized.starts_with(&sandbox) {
            return Err(format!(
                "Path '{}' escapes the Rustudio Documents sandbox.",
                raw
            ));
        }
        Ok(normalized)
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(c) => out.push(c),
        }
    }
    out
}

/// Executes a command line inside a `MiniShellSession` (blocking; call on a background thread).
/// Returns `(output_text, is_error)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn exec_command_line(session: &mut MiniShellSession, command_line: &str) -> (String, bool) {
    exec_command_line_with_mode(session, command_line, None)
}

/// Executes a command line using either `"host"` (native jailbreak/POSIX shell),
/// `"builtin"` (built-in ARM64 Rust mini-shell), or `None`/`"auto"` (respects `session.use_host_shell`).
#[cfg(not(target_arch = "wasm32"))]
pub fn exec_command_line_with_mode(
    session: &mut MiniShellSession,
    command_line: &str,
    mode: Option<&str>,
) -> (String, bool) {
    if !session.running {
        let _ = session.start();
    }

    let want_host = match mode.map(|m| m.trim().to_ascii_lowercase()).as_deref() {
        Some("host") | Some("jb") | Some("jailbreak") | Some("native") => true,
        Some("builtin") | Some("mini") => false,
        _ => session.use_host_shell,
    };

    if want_host {
        session.command_count += 1;
        match exec_host_shell_command(session, command_line) {
            Ok(res) => return res,
            Err(err) => {
                // Fall back cleanly to built-in mini-shell (e.g. non-jailbroken iOS / EPERM).
                let (out, is_err) = exec_builtin_command_line(session, command_line);
                let prefix = format!(
                    "[host-shell unavailable ({err}); fell back to built-in ARM64 mini-shell]\n"
                );
                return (format!("{prefix}{out}"), is_err);
            }
        }
    }

    session.command_count += 1;
    exec_builtin_command_line(session, command_line)
}

#[cfg(not(target_arch = "wasm32"))]
fn exec_host_shell_command(
    session: &mut MiniShellSession,
    command_line: &str,
) -> Result<(String, bool), String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let shell_bin = detect_host_shell(&session.host_shell_path)
        .ok_or_else(|| "no host shell binary found (/var/jb/bin/sh or /bin/sh)".to_string())?;

    const PWD_MARKER: &str = "__RUSTUDIO_HOST_PWD_9f3a__=";
    // Preserve exit code while reporting the post-command working directory.
    let wrapped = format!(
        "{command_line}\n__rs_rc=$?\nprintf '\\n{PWD_MARKER}%s\\n' \"$PWD\"\nexit $__rs_rc"
    );

    let default_path = "/var/jb/usr/local/bin:/var/jb/usr/bin:/var/jb/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    let merged_path = match std::env::var("PATH") {
        Ok(existing) if !existing.is_empty() => format!("{default_path}:{existing}"),
        _ => default_path.to_string(),
    };

    let mut cmd = Command::new(&shell_bin);
    cmd.arg("-c")
        .arg(&wrapped)
        .current_dir(&session.cwd)
        .env("HOME", session.root.as_os_str())
        .env("WORKSPACE", session.root.as_os_str())
        .env("DOCUMENTS", sandbox_root_dir(&session.root).as_os_str())
        .env("PATH", &merged_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    for (k, v) in &session.env {
        if !matches!(k.as_str(), "HOME" | "PWD" | "SHELL" | "WORKSPACE" | "PATH") {
            cmd.env(k, v);
        }
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {shell_bin}: {e}"))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe {
            let mut chunk = [0u8; 4096];
            while let Ok(n) = s.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if buf.len() < 256 * 1024 {
                    let take = (256 * 1024 - buf.len()).min(n);
                    buf.extend_from_slice(&chunk[..take]);
                }
            }
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe {
            let mut chunk = [0u8; 4096];
            while let Ok(n) = s.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if buf.len() < 128 * 1024 {
                    let take = (128 * 1024 - buf.len()).min(n);
                    buf.extend_from_slice(&chunk[..take]);
                }
            }
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(45);
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => break None,
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();

    let mut stdout_str = String::from_utf8_lossy(&stdout_bytes).into_owned();
    let stderr_str = String::from_utf8_lossy(&stderr_bytes).into_owned();

    // Extract updated working directory from the trailing marker.
    if let Some(pos) = stdout_str.rfind(PWD_MARKER) {
        let after = &stdout_str[pos + PWD_MARKER.len()..];
        let new_pwd = after.lines().next().unwrap_or("").trim();
        if !new_pwd.is_empty() {
            let p = PathBuf::from(new_pwd);
            if p.is_dir() {
                session.cwd = p;
                session
                    .env
                    .insert("PWD".into(), session.cwd.display().to_string());
            }
        }
        let cut = stdout_str[..pos].trim_end_matches('\n').len();
        stdout_str.truncate(cut);
    }

    let mut combined = String::new();
    if !stdout_str.is_empty() {
        combined.push_str(&stdout_str);
    }
    if !stderr_str.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr_str);
    }
    if timed_out {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[host-shell command timed out after 45s]");
        return Ok((truncate_chars(&combined, MAX_OUTPUT_CHARS), true));
    }

    let code = status.and_then(|s| s.code()).unwrap_or(-1);
    let is_err = code != 0;
    if is_err {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&format!("[exit code {code}]"));
    }
    Ok((truncate_chars(&combined, MAX_OUTPUT_CHARS), is_err))
}

#[cfg(not(target_arch = "wasm32"))]
fn exec_builtin_command_line(session: &mut MiniShellSession, command_line: &str) -> (String, bool) {
    let segments = split_control_operators(command_line);
    if segments.is_empty() {
        return (String::new(), false);
    }

    let mut combined_out = String::new();
    let mut last_ok = true;

    for (op, segment) in segments {
        match op {
            ControlOp::And if !last_ok => continue,
            ControlOp::Or if last_ok => continue,
            _ => {}
        }
        let (out, ok) = exec_pipeline(session, segment.trim());
        if !out.is_empty() {
            if !combined_out.is_empty() && !combined_out.ends_with('\n') {
                combined_out.push('\n');
            }
            combined_out.push_str(&out);
        }
        last_ok = ok;
    }

    let truncated = truncate_chars(&combined_out, MAX_OUTPUT_CHARS);
    (truncated, !last_ok)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ControlOp {
    Seq,
    And,
    Or,
}

fn split_control_operators(line: &str) -> Vec<(ControlOp, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut next_op = ControlOp::Seq;
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && !in_single && i + 1 < chars.len() {
            cur.push(c);
            cur.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            cur.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            cur.push(c);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            if c == '&' && i + 1 < chars.len() && chars[i + 1] == '&' {
                if !cur.trim().is_empty() {
                    out.push((next_op, std::mem::take(&mut cur)));
                }
                next_op = ControlOp::And;
                i += 2;
                continue;
            }
            if c == '|' && i + 1 < chars.len() && chars[i + 1] == '|' {
                if !cur.trim().is_empty() {
                    out.push((next_op, std::mem::take(&mut cur)));
                }
                next_op = ControlOp::Or;
                i += 2;
                continue;
            }
            if c == ';' {
                if !cur.trim().is_empty() {
                    out.push((next_op, std::mem::take(&mut cur)));
                }
                next_op = ControlOp::Seq;
                i += 1;
                continue;
            }
        }
        cur.push(c);
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push((next_op, cur));
    }
    out
}

fn split_pipes(segment: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = segment.chars().collect();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && !in_single && i + 1 < chars.len() {
            cur.push(c);
            cur.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            cur.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            cur.push(c);
            i += 1;
            continue;
        }
        if !in_single && !in_double && c == '|' {
            parts.push(std::mem::take(&mut cur));
            i += 1;
            continue;
        }
        cur.push(c);
        i += 1;
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
}

#[derive(Clone, Debug)]
struct Redir {
    path: String,
    append: bool,
}

fn tokenize_shell(input: &str, env: &BTreeMap<String, String>) -> (Vec<String>, Option<Redir>) {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;

    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && !in_single && i + 1 < chars.len() {
            let next = chars[i + 1];
            match next {
                'n' if in_double => cur.push('\n'),
                't' if in_double => cur.push('\t'),
                _ => cur.push(next),
            }
            has_token = true;
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            has_token = true;
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            has_token = true;
            i += 1;
            continue;
        }
        if c == '$' && !in_single {
            let start = i + 1;
            let (var_name, end_idx) = if start < chars.len() && chars[start] == '{' {
                let mut j = start + 1;
                while j < chars.len() && chars[j] != '}' {
                    j += 1;
                }
                let name: String = chars[start + 1..j].iter().collect();
                (name, if j < chars.len() { j + 1 } else { j })
            } else {
                let mut j = start;
                while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                    j += 1;
                }
                let name: String = chars[start..j].iter().collect();
                (name, j)
            };
            if !var_name.is_empty() {
                if let Some(val) = env.get(&var_name) {
                    cur.push_str(val);
                }
                has_token = true;
                i = end_idx;
                continue;
            }
        }
        if !in_single && !in_double {
            if c.is_whitespace() {
                if has_token {
                    tokens.push(std::mem::take(&mut cur));
                    has_token = false;
                }
                i += 1;
                continue;
            }
            if c == '>' {
                if has_token {
                    tokens.push(std::mem::take(&mut cur));
                    has_token = false;
                }
                if i + 1 < chars.len() && chars[i + 1] == '>' {
                    tokens.push(">>".into());
                    i += 2;
                } else {
                    tokens.push(">".into());
                    i += 1;
                }
                continue;
            }
        }
        cur.push(c);
        has_token = true;
        i += 1;
    }
    if has_token {
        tokens.push(cur);
    }

    // Extract output redirection (`>` or `>>`) if present.
    let mut args = Vec::new();
    let mut redir = None;
    let mut idx = 0;
    while idx < tokens.len() {
        if (tokens[idx] == ">" || tokens[idx] == ">>") && idx + 1 < tokens.len() {
            redir = Some(Redir {
                path: tokens[idx + 1].clone(),
                append: tokens[idx] == ">>",
            });
            idx += 2;
        } else {
            args.push(tokens[idx].clone());
            idx += 1;
        }
    }
    (args, redir)
}

#[cfg(not(target_arch = "wasm32"))]
fn exec_pipeline(session: &mut MiniShellSession, segment: &str) -> (String, bool) {
    let stages = split_pipes(segment);
    let mut stdin: Option<String> = None;
    let mut last_ok = true;

    for (idx, stage) in stages.iter().enumerate() {
        let (args, redir) = tokenize_shell(stage, &session.env);
        if args.is_empty() {
            continue;
        }
        let (out, ok) = exec_single(session, &args, stdin.as_deref());
        last_ok = ok;

        if let Some(r) = redir {
            match session.resolve_path(&r.path) {
                Ok(dest) => {
                    if let Some(parent) = dest.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let res = if r.append {
                        fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&dest)
                            .and_then(|mut f| f.write_all(out.as_bytes()))
                    } else {
                        fs::write(&dest, out.as_bytes())
                    };
                    if let Err(e) = res {
                        return (format!("redirection error: {e}"), false);
                    }
                    stdin = Some(String::new());
                }
                Err(e) => return (e, false),
            }
        } else if idx + 1 < stages.len() {
            stdin = Some(out);
        } else {
            return (out, last_ok);
        }
    }

    (stdin.unwrap_or_default(), last_ok)
}

#[cfg(not(target_arch = "wasm32"))]
fn exec_single(
    session: &mut MiniShellSession,
    args: &[String],
    stdin: Option<&str>,
) -> (String, bool) {
    let cmd = args[0].as_str();
    let rest = &args[1..];
    match cmd {
        "help" => (
            "Rustudio Mini-Shell (native ARM64)\n\
             Workspace: /workspace (iOS Files -> On My iPhone -> Rustudio -> Workspace)\n\
             Sibling docs: /documents (Projects, Screenshots, Addons, Plugins, Logs)\n\n\
             Commands:\n\
               Files:    ls [-laR], cd, pwd, tree, cat, head [-n N], tail [-n N], wc, mkdir [-p], rm [-rf], cp [-r], mv, touch, stat, find, grep [-inc]\n\
               Text:     echo, sort [-r], uniq [-c], cut, tr, base64 [-d]\n\
               Binary:   file, peinfo (PE/EXE headers/sections/imports/exports), strings [-n N] [-u (UTF-16LE)] [-t x], xxd [-s off] [-l len], hexdump, entropy, sha256sum, blake3sum\n\
               Network:  curl [-X METHOD] [-H 'K: V'] [-d body] [-i] [-I] [-o file] <url>\n\
               Session:  env, export KEY=VAL, unset KEY, clear, help"
                .into(),
            true,
        ),
        "pwd" => (session.virtual_path(&session.cwd), true),
        "clear" => (String::new(), true),
        "env" => {
            let lines: Vec<String> = session
                .env
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            (lines.join("\n"), true)
        }
        "export" => {
            for arg in rest {
                if let Some((k, v)) = arg.split_once('=') {
                    session.env.insert(k.to_string(), v.to_string());
                }
            }
            (String::new(), true)
        }
        "unset" => {
            for arg in rest {
                session.env.remove(arg);
            }
            (String::new(), true)
        }
        "echo" => {
            let mut no_newline = false;
            let mut start = 0;
            if rest.first().map(String::as_str) == Some("-n") {
                no_newline = true;
                start = 1;
            }
            let mut s = rest[start..].join(" ");
            if !no_newline {
                s.push('\n');
            }
            (s, true)
        }
        "cd" => cmd_cd(session, rest),
        "ls" => cmd_ls(session, rest),
        "tree" => cmd_tree(session, rest),
        "mkdir" => cmd_mkdir(session, rest),
        "touch" => cmd_touch(session, rest),
        "rm" => cmd_rm(session, rest),
        "cp" => cmd_cp(session, rest),
        "mv" => cmd_mv(session, rest),
        "stat" => cmd_stat(session, rest),
        "cat" => cmd_cat(session, rest, stdin),
        "head" => cmd_head_tail(session, rest, stdin, true),
        "tail" => cmd_head_tail(session, rest, stdin, false),
        "wc" => cmd_wc(session, rest, stdin),
        "grep" => cmd_grep(session, rest, stdin),
        "find" => cmd_find(session, rest),
        "sort" => cmd_sort(session, rest, stdin),
        "uniq" => cmd_uniq(session, rest, stdin),
        "base64" => cmd_base64(session, rest, stdin),
        "sha256sum" => cmd_hash(session, rest, stdin, false),
        "blake3sum" => cmd_hash(session, rest, stdin, true),
        "file" => cmd_file(session, rest),
        "peinfo" | "readpe" => cmd_peinfo(session, rest),
        "strings" => cmd_strings(session, rest),
        "xxd" | "hexdump" => cmd_xxd(session, rest),
        "entropy" => cmd_entropy(session, rest),
        "curl" => cmd_curl(session, rest),
        other => (
            format!("rustudio-sh: command not found: {other} (run `help` for available commands)"),
            false,
        ),
    }
}

fn cmd_cd(session: &mut MiniShellSession, args: &[String]) -> (String, bool) {
    let target = args.first().map(String::as_str).unwrap_or("/workspace");
    match session.resolve_path(target) {
        Ok(p) if p.is_dir() => {
            session.cwd = p;
            let vpwd = session.virtual_path(&session.cwd);
            session.env.insert("PWD".into(), vpwd.clone());
            (vpwd, true)
        }
        Ok(_) => (format!("cd: not a directory: {target}"), false),
        Err(e) => (format!("cd: {e}"), false),
    }
}

fn cmd_ls(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut long = false;
    let mut show_all = false;
    let mut recursive = false;
    let mut targets = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'l' => long = true,
                    'a' => show_all = true,
                    'R' => recursive = true,
                    _ => {}
                }
            }
        } else {
            targets.push(a.as_str());
        }
    }
    if targets.is_empty() {
        targets.push(".");
    }
    let mut lines = Vec::new();
    for t in targets {
        let path = match session.resolve_path(t) {
            Ok(p) => p,
            Err(e) => return (format!("ls: {e}"), false),
        };
        if path.is_file() {
            lines.push(format_ls_entry(&path, long));
            continue;
        }
        if !path.is_dir() {
            return (format!("ls: cannot access '{t}': No such file or directory"), false);
        }
        ls_dir_into(session, &path, long, show_all, recursive, 0, &mut lines);
    }
    (lines.join("\n"), true)
}

fn ls_dir_into(
    session: &MiniShellSession,
    dir: &Path,
    long: bool,
    show_all: bool,
    recursive: bool,
    depth: usize,
    out: &mut Vec<String>,
) {
    if depth > 8 || out.len() > 1500 {
        return;
    }
    if recursive {
        out.push(format!("{}:", session.virtual_path(dir)));
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    let mut subdirs = Vec::new();
    for p in entries {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !show_all && name.starts_with('.') {
            continue;
        }
        out.push(format_ls_entry(&p, long));
        if recursive && p.is_dir() {
            subdirs.push(p);
        }
    }
    for sd in subdirs {
        out.push(String::new());
        ls_dir_into(session, &sd, long, show_all, recursive, depth + 1, out);
    }
}

fn format_ls_entry(p: &Path, long: bool) -> String {
    let name = p
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    let is_dir = p.is_dir();
    if !long {
        return if is_dir { format!("{name}/") } else { name };
    }
    let size = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let kind = if is_dir { "drwxr-xr-x" } else { "-rw-r--r--" };
    let suffix = if is_dir { "/" } else { "" };
    format!("{kind} {size:>10} {name}{suffix}")
}

fn cmd_tree(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let target = args.first().map(String::as_str).unwrap_or(".");
    let root = match session.resolve_path(target) {
        Ok(p) => p,
        Err(e) => return (format!("tree: {e}"), false),
    };
    let mut lines = vec![session.virtual_path(&root)];
    fn walk(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<String>) {
        if depth > 6 || out.len() > 800 {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else { return };
        let mut items: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        items.sort();
        let len = items.len();
        for (i, p) in items.into_iter().enumerate() {
            let last = i + 1 == len;
            let branch = if last { "└── " } else { "├── " };
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let is_dir = p.is_dir();
            if is_dir {
                out.push(format!("{prefix}{branch}{name}/"));
                let next_prefix = format!("{prefix}{}", if last { "    " } else { "│   " });
                walk(&p, &next_prefix, depth + 1, out);
            } else {
                let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                out.push(format!("{prefix}{branch}{name} ({sz} B)"));
            }
        }
    }
    walk(&root, "", 0, &mut lines);
    (lines.join("\n"), true)
}

fn cmd_mkdir(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut parents = false;
    let mut paths = Vec::new();
    for a in args {
        if a == "-p" {
            parents = true;
        } else {
            paths.push(a);
        }
    }
    if paths.is_empty() {
        return ("mkdir: missing operand".into(), false);
    }
    for p in paths {
        let resolved = match session.resolve_path(p) {
            Ok(x) => x,
            Err(e) => return (format!("mkdir: {e}"), false),
        };
        let res = if parents {
            fs::create_dir_all(&resolved)
        } else {
            fs::create_dir(&resolved)
        };
        if let Err(e) = res {
            return (format!("mkdir: {p}: {e}"), false);
        }
    }
    (String::new(), true)
}

fn cmd_touch(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    if args.is_empty() {
        return ("touch: missing file operand".into(), false);
    }
    for a in args {
        let p = match session.resolve_path(a) {
            Ok(x) => x,
            Err(e) => return (format!("touch: {e}"), false),
        };
        if !p.exists() {
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = fs::write(&p, b"") {
                return (format!("touch: {a}: {e}"), false);
            }
        }
    }
    (String::new(), true)
}

fn cmd_rm(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut recursive = false;
    let mut force = false;
    let mut targets = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'r' | 'R' => recursive = true,
                    'f' => force = true,
                    _ => {}
                }
            }
        } else {
            targets.push(a);
        }
    }
    if targets.is_empty() {
        return ("rm: missing operand".into(), false);
    }
    for t in targets {
        let p = match session.resolve_path(t) {
            Ok(x) => x,
            Err(e) => return (format!("rm: {e}"), false),
        };
        if p == session.root || p == sandbox_root_dir(&session.root) {
            return ("rm: refusing to remove workspace root".into(), false);
        }
        if !p.exists() {
            if force {
                continue;
            }
            return (format!("rm: cannot remove '{t}': No such file or directory"), false);
        }
        let res = if p.is_dir() {
            if recursive {
                fs::remove_dir_all(&p)
            } else {
                return (format!("rm: cannot remove '{t}': Is a directory (use -r)"), false);
            }
        } else {
            fs::remove_file(&p)
        };
        if let Err(e) = res {
            return (format!("rm: {t}: {e}"), false);
        }
    }
    (String::new(), true)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else {
            fs::copy(&sp, &dp)?;
        }
    }
    Ok(())
}

fn cmd_cp(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut recursive = false;
    let mut paths = Vec::new();
    for a in args {
        if a == "-r" || a == "-R" {
            recursive = true;
        } else {
            paths.push(a);
        }
    }
    if paths.len() < 2 {
        return ("cp: usage: cp [-r] <src> <dst>".into(), false);
    }
    let src = match session.resolve_path(paths[0]) {
        Ok(p) => p,
        Err(e) => return (format!("cp: {e}"), false),
    };
    let mut dst = match session.resolve_path(paths[1]) {
        Ok(p) => p,
        Err(e) => return (format!("cp: {e}"), false),
    };
    if dst.is_dir() {
        if let Some(name) = src.file_name() {
            dst = dst.join(name);
        }
    }
    let res = if src.is_dir() {
        if !recursive {
            return ("cp: source is a directory (use -r)".into(), false);
        }
        copy_dir_recursive(&src, &dst)
    } else {
        if let Some(parent) = dst.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::copy(&src, &dst).map(|_| ())
    };
    match res {
        Ok(()) => (String::new(), true),
        Err(e) => (format!("cp: {e}"), false),
    }
}

fn cmd_mv(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    if args.len() < 2 {
        return ("mv: usage: mv <src> <dst>".into(), false);
    }
    let src = match session.resolve_path(&args[0]) {
        Ok(p) => p,
        Err(e) => return (format!("mv: {e}"), false),
    };
    let mut dst = match session.resolve_path(&args[1]) {
        Ok(p) => p,
        Err(e) => return (format!("mv: {e}"), false),
    };
    if dst.is_dir() {
        if let Some(name) = src.file_name() {
            dst = dst.join(name);
        }
    }
    if let Some(parent) = dst.parent() {
        let _ = fs::create_dir_all(parent);
    }
    match fs::rename(&src, &dst) {
        Ok(()) => (String::new(), true),
        Err(e) => (format!("mv: {e}"), false),
    }
}

fn cmd_stat(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let Some(t) = args.first() else {
        return ("stat: missing operand".into(), false);
    };
    let p = match session.resolve_path(t) {
        Ok(x) => x,
        Err(e) => return (format!("stat: {e}"), false),
    };
    let Ok(m) = fs::metadata(&p) else {
        return (format!("stat: cannot stat '{t}': No such file or directory"), false);
    };
    let kind = if m.is_dir() {
        "directory"
    } else if m.is_file() {
        "regular file"
    } else {
        "other"
    };
    (
        format!(
            "  File: {}\n  Type: {}\n  Size: {} bytes",
            session.virtual_path(&p),
            kind,
            m.len()
        ),
        true,
    )
}

fn read_file_capped(path: &Path) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.is_dir() {
        return Err("Is a directory".into());
    }
    if meta.len() as usize > MAX_READ_BYTES {
        return Err(format!(
            "File too large ({} bytes; max {} MiB)",
            meta.len(),
            MAX_READ_BYTES / (1024 * 1024)
        ));
    }
    fs::read(path).map_err(|e| format!("{e}"))
}

fn read_text_input(
    session: &MiniShellSession,
    files: &[&str],
    stdin: Option<&str>,
) -> Result<String, String> {
    if files.is_empty() {
        return Ok(stdin.unwrap_or("").to_string());
    }
    let mut out = String::new();
    for f in files {
        let p = session.resolve_path(f)?;
        let bytes = read_file_capped(&p)?;
        out.push_str(&String::from_utf8_lossy(&bytes));
    }
    Ok(out)
}

fn cmd_cat(session: &MiniShellSession, args: &[String], stdin: Option<&str>) -> (String, bool) {
    let mut numbered = false;
    let mut files = Vec::new();
    for a in args {
        if a == "-n" {
            numbered = true;
        } else {
            files.push(a.as_str());
        }
    }
    match read_text_input(session, &files, stdin) {
        Ok(text) => {
            if numbered {
                let numbered_lines: Vec<String> = text
                    .lines()
                    .enumerate()
                    .map(|(i, l)| format!("{:>6}\t{l}", i + 1))
                    .collect();
                (numbered_lines.join("\n"), true)
            } else {
                (text, true)
            }
        }
        Err(e) => (format!("cat: {e}"), false),
    }
}

fn cmd_head_tail(
    session: &MiniShellSession,
    args: &[String],
    stdin: Option<&str>,
    is_head: bool,
) -> (String, bool) {
    let mut n: usize = 20;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-n" && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<usize>() {
                n = v;
            }
            i += 2;
        } else if let Some(num) = args[i].strip_prefix("-n") {
            if let Ok(v) = num.parse::<usize>() {
                n = v;
            }
            i += 1;
        } else if args[i].starts_with('-') && args[i][1..].chars().all(|c| c.is_ascii_digit()) {
            if let Ok(v) = args[i][1..].parse::<usize>() {
                n = v;
            }
            i += 1;
        } else {
            files.push(args[i].as_str());
            i += 1;
        }
    }
    match read_text_input(session, &files, stdin) {
        Ok(text) => {
            let lines: Vec<&str> = text.lines().collect();
            let slice = if is_head {
                &lines[..lines.len().min(n)]
            } else {
                let start = lines.len().saturating_sub(n);
                &lines[start..]
            };
            (slice.join("\n"), true)
        }
        Err(e) => (format!("{}: {e}", if is_head { "head" } else { "tail" }), false),
    }
}

fn cmd_wc(session: &MiniShellSession, args: &[String], stdin: Option<&str>) -> (String, bool) {
    let mut only_l = false;
    let mut only_w = false;
    let mut only_c = false;
    let mut files = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'l' => only_l = true,
                    'w' => only_w = true,
                    'c' => only_c = true,
                    _ => {}
                }
            }
        } else {
            files.push(a.as_str());
        }
    }
    match read_text_input(session, &files, stdin) {
        Ok(text) => {
            let l = text.lines().count();
            let w = text.split_whitespace().count();
            let c = text.len();
            if only_l && !only_w && !only_c {
                (format!("{l}"), true)
            } else if only_w && !only_l && !only_c {
                (format!("{w}"), true)
            } else if only_c && !only_l && !only_w {
                (format!("{c}"), true)
            } else {
                (format!("{l:>8} {w:>8} {c:>8}"), true)
            }
        }
        Err(e) => (format!("wc: {e}"), false),
    }
}

fn cmd_grep(session: &MiniShellSession, args: &[String], stdin: Option<&str>) -> (String, bool) {
    let mut ignore_case = false;
    let mut line_numbers = false;
    let mut count_only = false;
    let mut invert = false;
    let mut positional = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'i' => ignore_case = true,
                    'n' => line_numbers = true,
                    'c' => count_only = true,
                    'v' => invert = true,
                    _ => {}
                }
            }
        } else {
            positional.push(a.as_str());
        }
    }
    let Some(pattern) = positional.first().copied() else {
        return ("grep: usage: grep [-incv] <pattern> [file...]".into(), false);
    };
    let needle = if ignore_case {
        pattern.to_ascii_lowercase()
    } else {
        pattern.to_string()
    };
    let files = &positional[1..];
    let text = match read_text_input(session, files, stdin) {
        Ok(t) => t,
        Err(e) => return (format!("grep: {e}"), false),
    };
    let mut matches = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let matched = if ignore_case {
            line.to_ascii_lowercase().contains(&needle)
        } else {
            line.contains(&needle)
        };
        if matched != invert {
            if line_numbers {
                matches.push(format!("{}:{line}", idx + 1));
            } else {
                matches.push(line.to_string());
            }
            if matches.len() >= 1000 && !count_only {
                break;
            }
        }
    }
    if count_only {
        (format!("{}", matches.len()), true)
    } else {
        (matches.join("\n"), true)
    }
}

fn cmd_find(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut root_arg = ".";
    let mut name_pat: Option<String> = None;
    let mut type_filter: Option<char> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-name" || args[i] == "-iname" {
            if i + 1 < args.len() {
                name_pat = Some(args[i + 1].to_ascii_lowercase());
                i += 2;
                continue;
            }
        } else if args[i] == "-type" && i + 1 < args.len() {
            type_filter = args[i + 1].chars().next();
            i += 2;
            continue;
        } else if !args[i].starts_with('-') {
            root_arg = args[i].as_str();
        }
        i += 1;
    }
    let root = match session.resolve_path(root_arg) {
        Ok(p) => p,
        Err(e) => return (format!("find: {e}"), false),
    };
    let pat = name_pat
        .as_deref()
        .and_then(|p| glob::Pattern::new(p).ok());
    let mut out = Vec::new();
    fn walk(
        session: &MiniShellSession,
        dir: &Path,
        pat: &Option<glob::Pattern>,
        type_filter: Option<char>,
        depth: usize,
        out: &mut Vec<String>,
    ) {
        if depth > 10 || out.len() >= 500 {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else { return };
        let mut items: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        items.sort();
        for p in items {
            let is_dir = p.is_dir();
            let type_ok = match type_filter {
                Some('d') => is_dir,
                Some('f') => !is_dir,
                _ => true,
            };
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let name_ok = pat.as_ref().map_or(true, |g| g.matches(&name));
            if type_ok && name_ok {
                out.push(session.virtual_path(&p));
            }
            if is_dir {
                walk(session, &p, pat, type_filter, depth + 1, out);
            }
        }
    }
    walk(session, &root, &pat, type_filter, 0, &mut out);
    (out.join("\n"), true)
}

fn cmd_sort(session: &MiniShellSession, args: &[String], stdin: Option<&str>) -> (String, bool) {
    let mut rev = false;
    let mut uniq = false;
    let mut files = Vec::new();
    for a in args {
        if a.starts_with('-') {
            if a.contains('r') {
                rev = true;
            }
            if a.contains('u') {
                uniq = true;
            }
        } else {
            files.push(a.as_str());
        }
    }
    match read_text_input(session, &files, stdin) {
        Ok(text) => {
            let mut lines: Vec<&str> = text.lines().collect();
            lines.sort();
            if rev {
                lines.reverse();
            }
            if uniq {
                lines.dedup();
            }
            (lines.join("\n"), true)
        }
        Err(e) => (format!("sort: {e}"), false),
    }
}

fn cmd_uniq(session: &MiniShellSession, args: &[String], stdin: Option<&str>) -> (String, bool) {
    let mut count = false;
    let mut files = Vec::new();
    for a in args {
        if a == "-c" {
            count = true;
        } else {
            files.push(a.as_str());
        }
    }
    match read_text_input(session, &files, stdin) {
        Ok(text) => {
            let mut out = Vec::new();
            let mut prev: Option<&str> = None;
            let mut cnt = 0usize;
            for line in text.lines() {
                if prev == Some(line) {
                    cnt += 1;
                } else {
                    if let Some(p) = prev {
                        if count {
                            out.push(format!("{cnt:>7} {p}"));
                        } else {
                            out.push(p.to_string());
                        }
                    }
                    prev = Some(line);
                    cnt = 1;
                }
            }
            if let Some(p) = prev {
                if count {
                    out.push(format!("{cnt:>7} {p}"));
                } else {
                    out.push(p.to_string());
                }
            }
            (out.join("\n"), true)
        }
        Err(e) => (format!("uniq: {e}"), false),
    }
}

fn cmd_base64(session: &MiniShellSession, args: &[String], stdin: Option<&str>) -> (String, bool) {
    let mut decode = false;
    let mut file: Option<&str> = None;
    for a in args {
        if a == "-d" || a == "--decode" {
            decode = true;
        } else {
            file = Some(a.as_str());
        }
    }
    let raw = if let Some(f) = file {
        match session.resolve_path(f).and_then(|p| read_file_capped(&p)) {
            Ok(b) => b,
            Err(e) => return (format!("base64: {e}"), false),
        }
    } else {
        stdin.unwrap_or("").as_bytes().to_vec()
    };
    if decode {
        match b64_decode(&String::from_utf8_lossy(&raw)) {
            Ok(bytes) => (String::from_utf8_lossy(&bytes).into_owned(), true),
            Err(e) => (format!("base64: {e}"), false),
        }
    } else {
        (b64_encode(&raw), true)
    }
}

fn cmd_hash(
    session: &MiniShellSession,
    args: &[String],
    stdin: Option<&str>,
    use_blake3: bool,
) -> (String, bool) {
    if args.is_empty() {
        let data = stdin.unwrap_or("").as_bytes();
        let hex = compute_hash(data, use_blake3);
        return (format!("{hex}  -"), true);
    }
    let mut out = Vec::new();
    for f in args {
        let p = match session.resolve_path(f) {
            Ok(x) => x,
            Err(e) => return (format!("hash: {e}"), false),
        };
        let bytes = match read_file_capped(&p) {
            Ok(b) => b,
            Err(e) => return (format!("hash: {f}: {e}"), false),
        };
        out.push(format!("{}  {f}", compute_hash(&bytes, use_blake3)));
    }
    (out.join("\n"), true)
}

fn compute_hash(data: &[u8], use_blake3: bool) -> String {
    if use_blake3 {
        blake3::hash(data).to_hex().to_string()
    } else {
        let digest = Sha256::digest(data);
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Binary & Reverse Engineering Commands (PE/EXE, ELF, Mach-O, strings, xxd, entropy)
// ---------------------------------------------------------------------------

fn cmd_file(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    if args.is_empty() {
        return ("file: usage: file <path...>".into(), false);
    }
    let mut out = Vec::new();
    for a in args {
        let p = match session.resolve_path(a) {
            Ok(x) => x,
            Err(e) => {
                out.push(format!("{a}: {e}"));
                continue;
            }
        };
        if p.is_dir() {
            out.push(format!("{a}: directory"));
            continue;
        }
        let bytes = match read_file_capped(&p) {
            Ok(b) => b,
            Err(e) => {
                out.push(format!("{a}: {e}"));
                continue;
            }
        };
        out.push(format!("{a}: {}", detect_file_type(&bytes)));
    }
    (out.join("\n"), true)
}

fn detect_file_type(b: &[u8]) -> String {
    if b.is_empty() {
        return "empty".into();
    }
    if b.len() >= 2 && &b[0..2] == b"MZ" {
        if b.len() >= 0x40 {
            let pe_off = u32::from_le_bytes([b[0x3c], b[0x3d], b[0x3e], b[0x3f]]) as usize;
            if pe_off + 24 <= b.len() && &b[pe_off..pe_off + 4] == b"PE\0\0" {
                let machine = u16::from_le_bytes([b[pe_off + 4], b[pe_off + 5]]);
                let sections = u16::from_le_bytes([b[pe_off + 6], b[pe_off + 7]]);
                let chars = u16::from_le_bytes([b[pe_off + 22], b[pe_off + 23]]);
                let arch = match machine {
                    0x8664 => "x86-64 (PE32+)",
                    0x014c => "x86 (PE32)",
                    0xaa64 => "ARM64 (PE32+)",
                    _ => "unknown arch",
                };
                let kind = if chars & 0x2000 != 0 { "DLL" } else { "executable" };
                return format!("PE {kind}, {arch}, {sections} sections, {} bytes", b.len());
            }
        }
        return format!("MS-DOS / MZ binary, {} bytes", b.len());
    }
    if b.starts_with(b"\x7fELF") && b.len() >= 20 {
        let bits = match b[4] {
            1 => "32-bit",
            2 => "64-bit",
            _ => "?",
        };
        let endian = match b[5] {
            1 => "LSB",
            2 => "MSB",
            _ => "?",
        };
        return format!("ELF {bits} {endian}, {} bytes", b.len());
    }
    if b.len() >= 4 {
        let magic = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        match magic {
            0xFEEDFACE | 0xCEFAEDFE => return format!("Mach-O 32-bit, {} bytes", b.len()),
            0xFEEDFACF | 0xCFFAEDFE => return format!("Mach-O 64-bit, {} bytes", b.len()),
            0xCAFEBABE | 0xBEBAFECA => return format!("Mach-O universal/fat binary (or Java class), {} bytes", b.len()),
            _ => {}
        }
    }
    if b.starts_with(b"<roblox!\x89\xff\x0d\x0a\x1a\x0a") {
        return format!("Roblox binary place/model (RBXL/RBXM), {} bytes", b.len());
    }
    if b.starts_with(b"PK\x03\x04") {
        return format!("ZIP archive (or IPA/APK/DOCX), {} bytes", b.len());
    }
    if b.starts_with(b"\x1f\x8b") {
        return format!("gzip compressed data, {} bytes", b.len());
    }
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        return format!("PNG image, {} bytes", b.len());
    }
    if b.starts_with(b"\xff\xd8\xff") {
        return format!("JPEG image, {} bytes", b.len());
    }
    if b.starts_with(b"SQLite format 3\0") {
        return format!("SQLite 3.x database, {} bytes", b.len());
    }
    if b.starts_with(b"%PDF-") {
        return format!("PDF document, {} bytes", b.len());
    }
    if std::str::from_utf8(&b[..b.len().min(4096)]).is_ok() {
        return format!("UTF-8 text, {} bytes", b.len());
    }
    format!("data, {} bytes", b.len())
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    b.get(off..off + 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
}
fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    b.get(off..off + 8)
        .map(|s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}
fn read_cstr(b: &[u8], off: usize) -> String {
    if off >= b.len() {
        return String::new();
    }
    let end = b[off..]
        .iter()
        .position(|&c| c == 0)
        .map(|n| off + n.min(256))
        .unwrap_or((off + 256).min(b.len()));
    String::from_utf8_lossy(&b[off..end]).into_owned()
}

/// Parses Windows PE32 / PE32+ headers, sections, imports, and exports.
fn cmd_peinfo(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let Some(t) = args.first() else {
        return ("peinfo: usage: peinfo <exe-or-dll-path>".into(), false);
    };
    let p = match session.resolve_path(t) {
        Ok(x) => x,
        Err(e) => return (format!("peinfo: {e}"), false),
    };
    let b = match read_file_capped(&p) {
        Ok(x) => x,
        Err(e) => return (format!("peinfo: {e}"), false),
    };
    if b.len() < 0x40 || &b[0..2] != b"MZ" {
        return ("peinfo: not an MZ/PE binary".into(), false);
    }
    let pe_off = read_u32_le(&b, 0x3c).unwrap_or(0) as usize;
    if pe_off + 24 > b.len() || &b[pe_off..pe_off + 4] != b"PE\0\0" {
        return ("peinfo: missing PE\\0\\0 signature".into(), false);
    }
    let machine = read_u16_le(&b, pe_off + 4).unwrap_or(0);
    let num_sections = read_u16_le(&b, pe_off + 6).unwrap_or(0) as usize;
    let timestamp = read_u32_le(&b, pe_off + 8).unwrap_or(0);
    let opt_size = read_u16_le(&b, pe_off + 20).unwrap_or(0) as usize;
    let characteristics = read_u16_le(&b, pe_off + 22).unwrap_or(0);

    let opt_off = pe_off + 24;
    let opt_magic = read_u16_le(&b, opt_off).unwrap_or(0);
    let is_pe64 = opt_magic == 0x20b;
    let entry_rva = read_u32_le(&b, opt_off + 16).unwrap_or(0);
    let image_base = if is_pe64 {
        read_u64_le(&b, opt_off + 24).unwrap_or(0)
    } else {
        read_u32_le(&b, opt_off + 28).unwrap_or(0) as u64
    };
    let subsystem = read_u16_le(&b, opt_off + 68).unwrap_or(0);
    let data_dir_off = if is_pe64 { opt_off + 112 } else { opt_off + 96 };
    let export_dir_rva = read_u32_le(&b, data_dir_off).unwrap_or(0);
    let import_dir_rva = read_u32_le(&b, data_dir_off + 8).unwrap_or(0);

    #[derive(Clone)]
    struct Sec {
        name: String,
        vsize: u32,
        vaddr: u32,
        raw_size: u32,
        raw_ptr: u32,
        chars: u32,
    }
    let sec_off = opt_off + opt_size;
    let mut sections = Vec::new();
    for i in 0..num_sections.min(96) {
        let o = sec_off + i * 40;
        if o + 40 > b.len() {
            break;
        }
        let name = String::from_utf8_lossy(&b[o..o + 8])
            .trim_end_matches('\0')
            .to_string();
        sections.push(Sec {
            name,
            vsize: read_u32_le(&b, o + 8).unwrap_or(0),
            vaddr: read_u32_le(&b, o + 12).unwrap_or(0),
            raw_size: read_u32_le(&b, o + 16).unwrap_or(0),
            raw_ptr: read_u32_le(&b, o + 20).unwrap_or(0),
            chars: read_u32_le(&b, o + 36).unwrap_or(0),
        });
    }

    let rva_to_off = |rva: u32| -> Option<usize> {
        for s in &sections {
            let span = s.vsize.max(s.raw_size);
            if rva >= s.vaddr && rva < s.vaddr.saturating_add(span) {
                let delta = rva - s.vaddr;
                let off = s.raw_ptr.saturating_add(delta) as usize;
                if off < b.len() {
                    return Some(off);
                }
            }
        }
        None
    };

    let mut out = String::new();
    out.push_str(&format!(
        "PE File: {} ({} bytes)\n",
        session.virtual_path(&p),
        b.len()
    ));
    out.push_str(&format!(
        "Format: {} | Machine: 0x{machine:04X} | Subsystem: {subsystem} | Characteristics: 0x{characteristics:04X}\n",
        if is_pe64 { "PE32+ (64-bit)" } else { "PE32 (32-bit)" }
    ));
    out.push_str(&format!(
        "ImageBase: 0x{image_base:X} | EntryPoint RVA: 0x{entry_rva:X} | Timestamp: {timestamp}\n\n"
    ));

    out.push_str("Sections:\n");
    out.push_str("  Name       VirtAddr   VirtSize   RawPtr     RawSize    Flags  Entropy\n");
    for s in &sections {
        let mut flags = String::new();
        if s.chars & 0x4000_0000 != 0 { flags.push('R'); } else { flags.push('-'); }
        if s.chars & 0x8000_0000 != 0 { flags.push('W'); } else { flags.push('-'); }
        if s.chars & 0x2000_0000 != 0 { flags.push('X'); } else { flags.push('-'); }
        let start = (s.raw_ptr as usize).min(b.len());
        let end = start.saturating_add(s.raw_size as usize).min(b.len());
        let ent = shannon_entropy(&b[start..end]);
        out.push_str(&format!(
            "  {:<10} 0x{:08X} 0x{:08X} 0x{:08X} 0x{:08X} {:<6} {:.2}\n",
            s.name, s.vaddr, s.vsize, s.raw_ptr, s.raw_size, flags, ent
        ));
    }

    // Parse Imports
    if import_dir_rva != 0 {
        if let Some(mut imp_off) = rva_to_off(import_dir_rva) {
            out.push_str("\nImports:\n");
            let mut dll_count = 0usize;
            while imp_off + 20 <= b.len() && dll_count < 64 {
                let ilt_rva = read_u32_le(&b, imp_off).unwrap_or(0);
                let name_rva = read_u32_le(&b, imp_off + 12).unwrap_or(0);
                let iat_rva = read_u32_le(&b, imp_off + 16).unwrap_or(0);
                if ilt_rva == 0 && name_rva == 0 && iat_rva == 0 {
                    break;
                }
                let dll_name = rva_to_off(name_rva)
                    .map(|o| read_cstr(&b, o))
                    .unwrap_or_else(|| format!("rva:0x{name_rva:X}"));
                let mut funcs = Vec::new();
                let thunk_rva = if ilt_rva != 0 { ilt_rva } else { iat_rva };
                if let Some(mut toff) = rva_to_off(thunk_rva) {
                    let step = if is_pe64 { 8 } else { 4 };
                    while toff + step <= b.len() && funcs.len() < 40 {
                        let val = if is_pe64 {
                            read_u64_le(&b, toff).unwrap_or(0)
                        } else {
                            read_u32_le(&b, toff).unwrap_or(0) as u64
                        };
                        if val == 0 {
                            break;
                        }
                        let ord_flag = if is_pe64 { 1u64 << 63 } else { 1u64 << 31 };
                        if val & ord_flag != 0 {
                            funcs.push(format!("#{}", val & 0xFFFF));
                        } else if let Some(no) = rva_to_off((val as u32).saturating_add(2)) {
                            funcs.push(read_cstr(&b, no));
                        }
                        toff += step;
                    }
                }
                out.push_str(&format!("  {dll_name}: {}\n", funcs.join(", ")));
                imp_off += 20;
                dll_count += 1;
            }
        }
    }

    // Parse Exports
    if export_dir_rva != 0 {
        if let Some(eo) = rva_to_off(export_dir_rva) {
            if eo + 40 <= b.len() {
                let num_names = read_u32_le(&b, eo + 24).unwrap_or(0) as usize;
                let names_rva = read_u32_le(&b, eo + 32).unwrap_or(0);
                if num_names > 0 {
                    out.push_str(&format!("\nExports ({num_names} named):\n"));
                    if let Some(no) = rva_to_off(names_rva) {
                        let mut names = Vec::new();
                        for i in 0..num_names.min(120) {
                            if let Some(nr) = read_u32_le(&b, no + i * 4) {
                                if let Some(so) = rva_to_off(nr) {
                                    names.push(read_cstr(&b, so));
                                }
                            }
                        }
                        out.push_str(&format!("  {}\n", names.join(", ")));
                    }
                }
            }
        }
    }

    (out, true)
}

fn cmd_strings(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut min_len: usize = 4;
    let mut show_offset = false;
    let mut utf16 = false;
    let mut file: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-n" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    min_len = v.max(2);
                }
                i += 2;
            }
            "-t" if i + 1 < args.len() => {
                show_offset = true;
                i += 2;
            }
            "-u" | "-el" => {
                utf16 = true;
                i += 1;
            }
            "-e" if i + 1 < args.len() => {
                if args[i + 1] == "l" {
                    utf16 = true;
                }
                i += 2;
            }
            s if s.starts_with('-') => {
                i += 1;
            }
            s => {
                file = Some(s);
                i += 1;
            }
        }
    }
    let Some(f) = file else {
        return ("strings: usage: strings [-n min] [-t x] [-u] <file>".into(), false);
    };
    let p = match session.resolve_path(f) {
        Ok(x) => x,
        Err(e) => return (format!("strings: {e}"), false),
    };
    let b = match read_file_capped(&p) {
        Ok(x) => x,
        Err(e) => return (format!("strings: {e}"), false),
    };
    let mut out = Vec::new();
    if utf16 {
        let mut cur = String::new();
        let mut start = 0usize;
        let mut idx = 0usize;
        while idx + 1 < b.len() {
            let lo = b[idx];
            let hi = b[idx + 1];
            if hi == 0 && (0x20..=0x7e).contains(&lo) {
                if cur.is_empty() {
                    start = idx;
                }
                cur.push(lo as char);
                idx += 2;
            } else {
                if cur.len() >= min_len {
                    if show_offset {
                        out.push(format!("{start:08x} {cur}"));
                    } else {
                        out.push(cur.clone());
                    }
                    if out.len() >= 2000 {
                        break;
                    }
                }
                cur.clear();
                idx += 2;
            }
        }
        if cur.len() >= min_len && out.len() < 2000 {
            if show_offset {
                out.push(format!("{start:08x} {cur}"));
            } else {
                out.push(cur);
            }
        }
    } else {
        let mut cur = String::new();
        let mut start = 0usize;
        for (idx, &ch) in b.iter().enumerate() {
            if (0x20..=0x7e).contains(&ch) || ch == b'\t' {
                if cur.is_empty() {
                    start = idx;
                }
                cur.push(ch as char);
            } else {
                if cur.len() >= min_len {
                    if show_offset {
                        out.push(format!("{start:08x} {cur}"));
                    } else {
                        out.push(cur.clone());
                    }
                    if out.len() >= 2000 {
                        break;
                    }
                }
                cur.clear();
            }
        }
        if cur.len() >= min_len && out.len() < 2000 {
            if show_offset {
                out.push(format!("{start:08x} {cur}"));
            } else {
                out.push(cur);
            }
        }
    }
    (out.join("\n"), true)
}

fn parse_int_auto(s: &str) -> Option<usize> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        usize::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<usize>().ok()
    }
}

fn cmd_xxd(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut offset: usize = 0;
    let mut len: usize = 512;
    let mut file: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-s" if i + 1 < args.len() => {
                if let Some(v) = parse_int_auto(&args[i + 1]) {
                    offset = v;
                }
                i += 2;
            }
            "-l" | "-n" if i + 1 < args.len() => {
                if let Some(v) = parse_int_auto(&args[i + 1]) {
                    len = v.min(8192);
                }
                i += 2;
            }
            s if s.starts_with('-') => {
                i += 1;
            }
            s => {
                file = Some(s);
                i += 1;
            }
        }
    }
    let Some(f) = file else {
        return ("xxd: usage: xxd [-s offset] [-l length] <file>".into(), false);
    };
    let p = match session.resolve_path(f) {
        Ok(x) => x,
        Err(e) => return (format!("xxd: {e}"), false),
    };
    let b = match read_file_capped(&p) {
        Ok(x) => x,
        Err(e) => return (format!("xxd: {e}"), false),
    };
    if offset >= b.len() {
        return (format!("xxd: offset 0x{offset:X} is past EOF ({} bytes)", b.len()), false);
    }
    let slice = &b[offset..(offset + len).min(b.len())];
    let mut out = String::new();
    for (row_idx, chunk) in slice.chunks(16).enumerate() {
        let addr = offset + row_idx * 16;
        out.push_str(&format!("{addr:08x}: "));
        for j in 0..16 {
            if j < chunk.len() {
                out.push_str(&format!("{:02x}", chunk[j]));
            } else {
                out.push_str("  ");
            }
            if j % 2 == 1 {
                out.push(' ');
            }
        }
        out.push(' ');
        for &c in chunk {
            out.push(if (0x20..=0x7e).contains(&c) { c as char } else { '.' });
        }
        out.push('\n');
    }
    (out, true)
}

fn shannon_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let len = data.len() as f64;
    let mut ent = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / len;
            ent -= p * p.log2();
        }
    }
    ent
}

fn cmd_entropy(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let Some(f) = args.first() else {
        return ("entropy: usage: entropy <file>".into(), false);
    };
    let p = match session.resolve_path(f) {
        Ok(x) => x,
        Err(e) => return (format!("entropy: {e}"), false),
    };
    let b = match read_file_capped(&p) {
        Ok(x) => x,
        Err(e) => return (format!("entropy: {e}"), false),
    };
    let overall = shannon_entropy(&b);
    let note = if overall > 7.2 {
        "high (likely compressed, encrypted, or packed)"
    } else if overall > 5.5 {
        "medium (compiled code / mixed binary)"
    } else {
        "low (text / structured / sparse)"
    };
    (
        format!("{f}: {:.4} bits/byte ({note}, {} bytes)", overall, b.len()),
        true,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn cmd_curl(session: &MiniShellSession, args: &[String]) -> (String, bool) {
    let mut method = "GET".to_string();
    let mut headers: Vec<(String, String)> = Vec::new();
    let mut body: Option<String> = None;
    let mut include_headers = false;
    let mut head_only = false;
    let mut out_file: Option<String> = None;
    let mut url: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-X" | "--request" if i + 1 < args.len() => {
                method = args[i + 1].to_ascii_uppercase();
                i += 2;
            }
            "-H" | "--header" if i + 1 < args.len() => {
                if let Some((k, v)) = args[i + 1].split_once(':') {
                    headers.push((k.trim().to_string(), v.trim().to_string()));
                }
                i += 2;
            }
            "-d" | "--data" | "--data-raw" if i + 1 < args.len() => {
                body = Some(args[i + 1].clone());
                if method == "GET" {
                    method = "POST".into();
                }
                i += 2;
            }
            "-o" | "--output" if i + 1 < args.len() => {
                out_file = Some(args[i + 1].clone());
                i += 2;
            }
            "-i" | "--include" => {
                include_headers = true;
                i += 1;
            }
            "-I" | "--head" => {
                head_only = true;
                include_headers = true;
                method = "HEAD".into();
                i += 1;
            }
            "-s" | "-S" | "-L" | "-sS" | "-fsSL" | "-sSL" | "-k" => {
                i += 1;
            }
            s if s.starts_with('-') => {
                i += 1;
            }
            s => {
                url = Some(s.to_string());
                i += 1;
            }
        }
    }

    let Some(url) = url else {
        return ("curl: missing URL".into(), false);
    };
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return ("curl: URL must start with http:// or https://".into(), false);
    }

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(25)))
        .http_status_as_error(false)
        .build()
        .into();

    let mut req = ureq::http::Request::builder()
        .method(method.as_str())
        .uri(&url);
    let mut has_ua = false;
    for (k, v) in &headers {
        if k.eq_ignore_ascii_case("user-agent") {
            has_ua = true;
        }
        req = req.header(k.as_str(), v.as_str());
    }
    if !has_ua {
        req = req.header("User-Agent", "Rustudio-curl/0.11.5");
    }

    let resp = match body {
        Some(b) => match req.body(b) {
            Ok(r) => agent.run(r),
            Err(e) => return (format!("curl: request build error: {e}"), false),
        },
        None => match req.body(()) {
            Ok(r) => agent.run(r),
            Err(e) => return (format!("curl: request build error: {e}"), false),
        },
    };

    let mut resp = match resp {
        Ok(r) => r,
        Err(e) => return (format!("curl: {e}"), false),
    };
    let status = resp.status().as_u16();
    let mut header_block = String::new();
    if include_headers {
        header_block.push_str(&format!("HTTP {status}\n"));
        for (k, v) in resp.headers() {
            header_block.push_str(&format!(
                "{}: {}\n",
                k.as_str(),
                String::from_utf8_lossy(v.as_bytes())
            ));
        }
        header_block.push('\n');
    }

    let raw_bytes = if head_only {
        Vec::new()
    } else {
        match resp
            .body_mut()
            .with_config()
            .limit(16 * 1024 * 1024)
            .read_to_vec()
        {
            Ok(v) => v,
            Err(e) => return (format!("curl: body read error: {e}"), false),
        }
    };

    if let Some(out_path) = out_file {
        let dest = match session.resolve_path(&out_path) {
            Ok(p) => p,
            Err(e) => return (format!("curl: {e}"), false),
        };
        if let Some(parent) = dest.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(e) = fs::write(&dest, &raw_bytes) {
            return (format!("curl: write error: {e}"), false);
        }
        return (
            format!(
                "HTTP {status} -> saved {} bytes to {}",
                raw_bytes.len(),
                session.virtual_path(&dest)
            ),
            true,
        );
    }

    let mut out = header_block;
    out.push_str(&String::from_utf8_lossy(&raw_bytes));
    (out, true)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push_str(&format!("\n... [truncated at {max_chars} chars]"));
    out
}

fn b64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err("invalid base64 character".into()),
        };
        buf = (buf << 6) | val as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}
