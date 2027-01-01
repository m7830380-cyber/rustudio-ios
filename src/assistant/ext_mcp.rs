//! External MCP (Model Context Protocol) client over Streamable HTTP / SSE.
//!
//! Lets Rustudio's Antigravity / BYOK assistant connect to any external MCP server
//! reachable over HTTP/HTTPS — including `http://127.0.0.1:<port>` on a jailbroken
//! device (Procursus/iSH) or a remote PC/VPS running tools like REA.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use rustudio_account::assistant::ToolDefinition;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};

static NEXT_RPC_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_RPC_ID.fetch_add(1, Ordering::Relaxed)
}

/// Persisted configuration for one external HTTP/SSE MCP server.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExternalMcpServer {
    pub id: String,
    pub name: String,
    pub url: String,
    pub bearer_token: String,
    pub enabled: bool,
}

impl Default for ExternalMcpServer {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            url: String::new(),
            bearer_token: String::new(),
            enabled: true,
        }
    }
}

impl ExternalMcpServer {
    pub fn display_name(&self) -> String {
        let t = self.name.trim();
        if !t.is_empty() {
            return t.to_string();
        }
        let u = self.url.trim();
        let no_scheme = u
            .strip_prefix("https://")
            .or_else(|| u.strip_prefix("http://"))
            .unwrap_or(u);
        no_scheme
            .split('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("mcp")
            .to_string()
    }
}

/// One discovered tool on an external MCP server.
#[derive(Clone, Debug)]
pub struct ExternalMcpTool {
    pub exposed_name: String,
    pub raw_name: String,
    pub server_id: String,
    pub server_name: String,
    pub description: String,
    pub input_schema: J,
}

/// Live connection state for one external MCP server.
#[derive(Clone, Debug)]
pub struct ExternalMcpServerState {
    pub server: ExternalMcpServer,
    pub session_id: Option<String>,
    pub tools: Vec<ExternalMcpTool>,
    pub status: String,
    pub connected: bool,
}

/// Thread-safe registry of all connected external MCP servers and their tools.
#[derive(Clone, Debug, Default)]
pub struct ExternalMcpRegistry {
    pub servers: HashMap<String, ExternalMcpServerState>,
    /// Maps sanitized `exposed_name` -> `(server_id, raw_tool_name)`.
    pub tool_map: HashMap<String, (String, String)>,
}

impl ExternalMcpRegistry {
    /// Returns all currently active external MCP tool definitions.
    pub fn tool_definitions(&self) -> Vec<ToolDefinition> {
        let mut out = Vec::new();
        for state in self.servers.values() {
            if !state.server.enabled || !state.connected {
                continue;
            }
            for t in &state.tools {
                out.push(ToolDefinition {
                    name: t.exposed_name.clone(),
                    description: format!("[MCP: {}] {}", t.server_name, t.description),
                    input_schema: t.input_schema.clone(),
                });
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub fn lookup(&self, exposed_name: &str) -> Option<(ExternalMcpServer, Option<String>, String)> {
        let (server_id, raw_name) = self.tool_map.get(exposed_name)?;
        let st = self.servers.get(server_id)?;
        Some((st.server.clone(), st.session_id.clone(), raw_name.clone()))
    }

    pub fn has_tool(&self, exposed_name: &str) -> bool {
        self.tool_map.contains_key(exposed_name)
    }

    pub fn total_tools(&self) -> usize {
        self.tool_map.len()
    }

    pub fn rebuild_tool_map(&mut self) {
        self.tool_map.clear();
        for (sid, st) in &self.servers {
            if !st.server.enabled || !st.connected {
                continue;
            }
            for t in &st.tools {
                self.tool_map
                    .insert(t.exposed_name.clone(), (sid.clone(), t.raw_name.clone()));
            }
        }
    }

    pub fn update_session_id(&mut self, server_id: &str, session_id: Option<String>) {
        if let Some(st) = self.servers.get_mut(server_id) {
            st.session_id = session_id;
        }
    }
}

/// Sanitizes an identifier into `[a-zA-Z0-9_-]` for Gemini/Claude/OpenAI tool names.
fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "mcp".to_string()
    } else {
        trimmed.to_string()
    }
}

fn make_exposed_name(server_name: &str, raw_tool: &str) -> String {
    let s = sanitize_ident(server_name).to_ascii_lowercase();
    let t = sanitize_ident(raw_tool);
    let mut full = format!("ext_{s}__{t}");
    if full.len() > 64 {
        full.truncate(64);
    }
    full
}

#[cfg(not(target_arch = "wasm32"))]
fn post_jsonrpc(
    url: &str,
    bearer_token: &str,
    session_id: Option<&str>,
    payload: &J,
    timeout_secs: u64,
) -> Result<(u16, Option<String>, Option<J>), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .http_status_as_error(false)
        .build()
        .into();

    let mut req = ureq::http::Request::builder()
        .method("POST")
        .uri(url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .header("User-Agent", "Rustudio-MCP-Client/0.11.5");

    let tok = bearer_token.trim();
    if !tok.is_empty() {
        let auth = if tok.to_ascii_lowercase().starts_with("bearer ") {
            tok.to_string()
        } else {
            format!("Bearer {tok}")
        };
        req = req.header("Authorization", auth.as_str());
    }
    if let Some(sid) = session_id {
        if !sid.is_empty() {
            req = req.header("Mcp-Session-Id", sid);
        }
    }

    let body_str = serde_json::to_string(payload).map_err(|e| format!("JSON encode error: {e}"))?;
    let http_req = req
        .body(body_str)
        .map_err(|e| format!("HTTP request build failed: {e}"))?;

    let mut resp = agent
        .run(http_req)
        .map_err(|e| format!("MCP HTTP request failed: {e}"))?;

    let status = resp.status().as_u16();
    let mut new_sid: Option<String> = None;
    let mut content_type = String::new();
    for (k, v) in resp.headers() {
        let kl = k.as_str().to_ascii_lowercase();
        if let Ok(vs) = v.to_str() {
            if kl == "mcp-session-id" {
                new_sid = Some(vs.trim().to_string());
            } else if kl == "content-type" {
                content_type = vs.to_ascii_lowercase();
            }
        }
    }

    let raw_body = resp
        .body_mut()
        .with_config()
        .limit(8 * 1024 * 1024)
        .read_to_string()
        .unwrap_or_default();

    if status == 202 || status == 204 || raw_body.trim().is_empty() {
        return Ok((status, new_sid, None));
    }

    if status >= 400 {
        let snippet: String = raw_body.chars().take(400).collect();
        return Err(format!("HTTP {status}: {snippet}"));
    }

    // Parse either direct JSON or text/event-stream (SSE).
    let parsed = if content_type.contains("text/event-stream") || raw_body.trim_start().starts_with("event:") || raw_body.trim_start().starts_with("data:") {
        parse_sse_jsonrpc(&raw_body, payload.get("id"))
    } else {
        serde_json::from_str::<J>(&raw_body).ok()
    };

    Ok((status, new_sid, parsed))
}

fn parse_sse_jsonrpc(sse: &str, expected_id: Option<&J>) -> Option<J> {
    let mut last_json: Option<J> = None;
    let mut data_buf = String::new();

    for line in sse.lines().chain(std::iter::once("")) {
        let trimmed = line.trim_end_matches('\r');
        if let Some(rest) = trimmed.strip_prefix("data:") {
            if !data_buf.is_empty() {
                data_buf.push('\n');
            }
            data_buf.push_str(rest.trim_start());
        } else if trimmed.is_empty() && !data_buf.is_empty() {
            if let Ok(val) = serde_json::from_str::<J>(&data_buf) {
                if let Some(exp) = expected_id {
                    if val.get("id") == Some(exp) {
                        return Some(val);
                    }
                }
                last_json = Some(val);
            }
            data_buf.clear();
        }
    }
    last_json
}

/// Initializes an MCP session and lists all tools on `server`.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_and_list_tools(server: &ExternalMcpServer) -> ExternalMcpServerState {
    let url = server.url.trim();
    if url.is_empty() {
        return ExternalMcpServerState {
            server: server.clone(),
            session_id: None,
            tools: Vec::new(),
            status: "Empty URL".into(),
            connected: false,
        };
    }

    // 1. initialize
    let init_req = json!({
        "jsonrpc": "2.0",
        "id": next_id(),
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {
                "name": "rustudio",
                "version": "0.11.5"
            }
        }
    });

    let (_, session_id, init_resp) =
        match post_jsonrpc(url, &server.bearer_token, None, &init_req, 15) {
            Ok(r) => r,
            Err(e) => {
                return ExternalMcpServerState {
                    server: server.clone(),
                    session_id: None,
                    tools: Vec::new(),
                    status: format!("Error: {e}"),
                    connected: false,
                };
            }
        };

    if let Some(err) = init_resp.as_ref().and_then(|v| v.get("error")) {
        return ExternalMcpServerState {
            server: server.clone(),
            session_id,
            tools: Vec::new(),
            status: format!("Init error: {err}"),
            connected: false,
        };
    }

    // 2. notifications/initialized (best-effort)
    let notif = json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    });
    let _ = post_jsonrpc(url, &server.bearer_token, session_id.as_deref(), &notif, 10);

    // 3. tools/list (paginated)
    let mut tools = Vec::new();
    let mut cursor: Option<String> = None;
    let sname = server.display_name();

    for _ in 0..10 {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let list_req = json!({
            "jsonrpc": "2.0",
            "id": next_id(),
            "method": "tools/list",
            "params": params
        });
        let (_, _, resp) =
            match post_jsonrpc(url, &server.bearer_token, session_id.as_deref(), &list_req, 15) {
                Ok(r) => r,
                Err(e) => {
                    return ExternalMcpServerState {
                        server: server.clone(),
                        session_id,
                        tools: Vec::new(),
                        status: format!("tools/list failed: {e}"),
                        connected: false,
                    };
                }
            };

        let Some(resp_val) = resp else {
            break;
        };
        if let Some(err) = resp_val.get("error") {
            return ExternalMcpServerState {
                server: server.clone(),
                session_id,
                tools: Vec::new(),
                status: format!("tools/list error: {err}"),
                connected: false,
            };
        }
        let result = resp_val.get("result").unwrap_or(&resp_val);
        if let Some(arr) = result.get("tools").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(raw_name) = item.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                let desc = item
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let schema = item
                    .get("inputSchema")
                    .or_else(|| item.get("input_schema"))
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                let exposed_name = make_exposed_name(&sname, raw_name);
                tools.push(ExternalMcpTool {
                    exposed_name,
                    raw_name: raw_name.to_string(),
                    server_id: server.id.clone(),
                    server_name: sname.clone(),
                    description: desc,
                    input_schema: schema,
                });
            }
        }
        cursor = result
            .get("nextCursor")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if cursor.is_none() {
            break;
        }
    }

    let count = tools.len();
    ExternalMcpServerState {
        server: server.clone(),
        session_id,
        tools,
        status: format!("Connected ({count} tool{})", if count == 1 { "" } else { "s" }),
        connected: true,
    }
}

/// Calls a tool on an external MCP server. Returns `(content_blocks, is_error, updated_session_id)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn call_tool(
    server: &ExternalMcpServer,
    session_id: Option<&str>,
    raw_tool_name: &str,
    args: &J,
) -> (Vec<J>, bool, Option<String>) {
    let url = server.url.trim();
    let mut sid = session_id.map(str::to_string);

    for attempt in 0..2 {
        let req = json!({
            "jsonrpc": "2.0",
            "id": next_id(),
            "method": "tools/call",
            "params": {
                "name": raw_tool_name,
                "arguments": args
            }
        });
        match post_jsonrpc(url, &server.bearer_token, sid.as_deref(), &req, 60) {
            Ok((_, new_sid, resp)) => {
                if let Some(ns) = new_sid {
                    sid = Some(ns);
                }
                let Some(val) = resp else {
                    return (
                        vec![json!({ "type": "text", "text": "(empty MCP response)" })],
                        false,
                        sid,
                    );
                };
                if let Some(err) = val.get("error") {
                    return (
                        vec![json!({ "type": "text", "text": format!("MCP error: {err}") })],
                        true,
                        sid,
                    );
                }
                let result = val.get("result").unwrap_or(&val);
                let is_error = result
                    .get("isError")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let mut blocks = Vec::new();
                if let Some(arr) = result.get("content").and_then(|v| v.as_array()) {
                    for b in arr {
                        let btype = b.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                        if btype == "image" {
                            if let Some(data) = b.get("data").and_then(|v| v.as_str()) {
                                let mime = b
                                    .get("mimeType")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("image/png");
                                blocks.push(json!({
                                    "type": "image",
                                    "mimeType": mime,
                                    "data": data
                                }));
                            }
                        } else if btype == "text" {
                            if let Some(text) = b.get("text").and_then(|v| v.as_str()) {
                                blocks.push(json!({ "type": "text", "text": text }));
                            }
                        } else {
                            blocks.push(json!({
                                "type": "text",
                                "text": serde_json::to_string_pretty(b).unwrap_or_default()
                            }));
                        }
                    }
                }
                if blocks.is_empty() {
                    blocks.push(json!({
                        "type": "text",
                        "text": serde_json::to_string_pretty(result).unwrap_or_default()
                    }));
                }
                return (blocks, is_error, sid);
            }
            Err(e) => {
                // Retry once after re-initializing if the session expired (HTTP 404/400).
                if attempt == 0 && (e.contains("HTTP 404") || e.contains("HTTP 400")) {
                    let re = connect_and_list_tools(server);
                    if re.connected {
                        sid = re.session_id;
                        continue;
                    }
                }
                return (
                    vec![json!({ "type": "text", "text": format!("External MCP call failed: {e}") })],
                    true,
                    sid,
                );
            }
        }
    }

    (
        vec![json!({ "type": "text", "text": "External MCP call failed after retry." })],
        true,
        sid,
    )
}
