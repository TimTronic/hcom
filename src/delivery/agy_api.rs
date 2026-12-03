//! Antigravity (`agy`): wake an agent through its own language-server API
//! instead of typing into the TUI.
//!
//! Every `agy` process runs a local language server that serves Connect
//! HTTP+JSON on a random loopback port. hcom launches `agy` with:
//!
//! - `ANTIGRAVITY_SERVER_CSRF_TOKEN` set to a per-launch token, which the
//!   server requires on every call (agy ignores a token for its server given
//!   any other way), and
//! - `--log-file <path>` (unless the user passed one), where the server logs
//!   `Language server listening on random port at N for HTTP`.
//!
//! The delivery thread then calls `SendAgentMessage` on the agent's
//! conversation. An idle conversation starts a turn; a running one takes the
//! message into the current turn. Either way the turn's `PreInvocation` hook
//! (`gemini-beforeagent`) delivers the pending batch and acknowledges it, so
//! this API carries only the short wake, exactly like the typed `<hcom>` wake
//! it replaces, and delivery stays at-least-once through the hook's ack.
//!
//! Nothing here reads the screen, so a draft in the prompt, a mode hint, a
//! custom status line or a menu cannot hold mail back.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result, bail};

/// Env var `agy` reads for its language server's CSRF token.
const SERVER_TOKEN_ENV: &str = "ANTIGRAVITY_SERVER_CSRF_TOKEN";
const LOG_FILE_FLAG: &str = "--log-file";
const LISTEN_MARKER: &str = "Language server listening on random port at ";
const IO_TIMEOUT: Duration = Duration::from_secs(5);

/// This process's `agy` launch. A PTY wrapper runs exactly one tool, so one
/// value per process is the whole truth; it is set once before the delivery
/// thread starts.
static LAUNCH: OnceLock<Launch> = OnceLock::new();

pub(crate) fn launch() -> Option<&'static Launch> {
    LAUNCH.get()
}

/// Run state of a conversation, as `GetConversation` reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunState {
    Idle,
    Running,
    Other,
}

#[derive(Debug)]
pub(crate) struct Launch {
    token: String,
    log_file: PathBuf,
    /// Whether hcom added `--log-file` (false when the user passed their own).
    adds_log_flag: bool,
    /// `host:port` once read from the log; cleared when a call can't connect,
    /// since a restarted server logs a new port.
    addr: Mutex<Option<String>>,
}

impl Launch {
    /// Prepare an `agy` launch and register it for this process's delivery thread.
    pub(crate) fn install(args: &[&str]) -> &'static Launch {
        LAUNCH.get_or_init(|| Self::new(args, std::env::temp_dir()))
    }

    fn new(args: &[&str], tmp: PathBuf) -> Self {
        let token = uuid::Uuid::new_v4().simple().to_string();
        let user_log = user_log_file(args);
        let adds_log_flag = user_log.is_none();
        let log_file = user_log
            .unwrap_or_else(|| tmp.join(format!("hcom-agy-{}.log", uuid::Uuid::new_v4().simple())));
        Self {
            token,
            log_file,
            adds_log_flag,
            addr: Mutex::new(None),
        }
    }

    pub(crate) fn child_env(&self) -> Vec<(String, String)> {
        vec![(SERVER_TOKEN_ENV.to_string(), self.token.clone())]
    }

    pub(crate) fn tui_args(&self) -> Vec<String> {
        if self.adds_log_flag {
            vec![
                LOG_FILE_FLAG.to_string(),
                self.log_file.to_string_lossy().into_owned(),
            ]
        } else {
            vec![]
        }
    }

    /// Remove the log hcom created (never a log the user asked for).
    pub(crate) fn cleanup(&self) {
        if self.adds_log_flag {
            let _ = std::fs::remove_file(&self.log_file);
        }
    }

    fn addr(&self) -> Option<String> {
        let mut cached = self.addr.lock().ok()?;
        if cached.is_none() {
            *cached = read_listen_addr(&self.log_file);
        }
        cached.clone()
    }

    fn forget_addr(&self) {
        if let Ok(mut cached) = self.addr.lock() {
            *cached = None;
        }
    }

    /// Whether the language server's address is known yet.
    pub(crate) fn ready(&self) -> bool {
        self.addr().is_some()
    }

    fn call(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value> {
        let Some(addr) = self.addr() else {
            bail!("agy language server address not logged yet");
        };
        match post_json(&addr, path, &self.token, body) {
            Ok(v) => Ok(v),
            Err(e) => {
                if e.downcast_ref::<std::io::Error>().is_some() {
                    self.forget_addr();
                }
                Err(e)
            }
        }
    }

    pub(crate) fn run_state(&self, conversation_id: &str) -> Result<RunState> {
        let v = self.call(
            "/product.v1.ConversationService/GetConversation",
            &serde_json::json!({ "conversationId": conversation_id }),
        )?;
        Ok(parse_run_state(&v))
    }

    /// Post `content` to the conversation as an agent message.
    pub(crate) fn send_agent_message(&self, conversation_id: &str, content: &str) -> Result<()> {
        self.call(
            "/exa.language_server_pb.LanguageServerService/SendAgentMessage",
            &serde_json::json!({ "recipient": conversation_id, "content": content }),
        )?;
        Ok(())
    }
}

fn parse_run_state(v: &serde_json::Value) -> RunState {
    // agy 1.5 returns the Conversation itself; its docs show it wrapped in
    // `conversation`. Accept both.
    let state = v
        .pointer("/state/runState")
        .or_else(|| v.pointer("/conversation/state/runState"));
    match state.and_then(|s| s.as_str()) {
        Some("RUN_STATE_IDLE") => RunState::Idle,
        Some("RUN_STATE_RUNNING") => RunState::Running,
        // proto3 JSON omits a zero enum; agy's zero is unspecified, not idle.
        _ => RunState::Other,
    }
}

/// `--log-file` the user already passed (`--log-file X` or `--log-file=X`),
/// before any `--` prompt marker.
fn user_log_file(args: &[&str]) -> Option<PathBuf> {
    let mut it = args.iter().take_while(|a| **a != "--");
    while let Some(arg) = it.next() {
        if *arg == LOG_FILE_FLAG {
            return it.next().map(PathBuf::from);
        }
        if let Some(v) = arg.strip_prefix("--log-file=") {
            return Some(PathBuf::from(v));
        }
    }
    None
}

/// Last HTTP port the language server logged. A log reused across runs (a
/// user's own `--log-file`) keeps older lines, so the last one wins.
fn read_listen_addr(log_file: &Path) -> Option<String> {
    let text = std::fs::read_to_string(log_file).ok()?;
    let port = text.lines().rev().find_map(|line| {
        let rest = line.split_once(LISTEN_MARKER)?.1;
        let port = rest.strip_suffix(" for HTTP")?;
        port.trim().parse::<u16>().ok()
    })?;
    Some(format!("127.0.0.1:{port}"))
}

/// Minimal HTTP/1.1 Connect unary call. The server is loopback-only and
/// answers small JSON bodies, so a dependency-free client is enough.
fn post_json(
    addr: &str,
    path: &str,
    token: &str,
    body: &serde_json::Value,
) -> Result<serde_json::Value> {
    let payload = serde_json::to_vec(body)?;
    let sock = addr
        .to_socket_addrs()?
        .next()
        .context("agy language server address did not resolve")?;
    let mut stream = TcpStream::connect_timeout(&sock, IO_TIMEOUT)?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Connect-Protocol-Version: 1\r\nx-antigravity-csrf-token: {token}\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let mut request = head.into_bytes();
    request.extend_from_slice(&payload);
    stream.write_all(&request)?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    parse_response(&raw)
}

fn parse_response(raw: &[u8]) -> Result<serde_json::Value> {
    let text = String::from_utf8_lossy(raw);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .context("malformed HTTP response from agy")?;
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .context("malformed HTTP status from agy")?;
    let chunked = head.lines().any(|l| {
        let l = l.to_ascii_lowercase();
        l.starts_with("transfer-encoding:") && l.contains("chunked")
    });
    let body = if chunked {
        dechunk(body)
    } else {
        body.to_string()
    };
    let value: serde_json::Value = if body.trim().is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::from_str(&body).with_context(|| format!("agy returned non-JSON ({status})"))?
    };
    if status != 200 {
        let msg = value
            .get("message")
            .and_then(|m| m.as_str())
            .unwrap_or("no message");
        bail!("agy API error {status}: {msg}");
    }
    Ok(value)
}

fn dechunk(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body;
    while let Some((size, after)) = rest.split_once("\r\n") {
        let Ok(n) = usize::from_str_radix(size.trim(), 16) else {
            break;
        };
        if n == 0 || after.len() < n {
            break;
        }
        out.push_str(&after[..n]);
        rest = after[n..].trim_start_matches("\r\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_log_file_unless_user_passed_one() {
        let ours = Launch::new(&["--model", "pro"], PathBuf::from("/tmp"));
        assert_eq!(ours.tui_args()[0], "--log-file");
        assert!(ours.tui_args()[1].starts_with("/tmp/hcom-agy-"));

        let theirs = Launch::new(&["--log-file", "/x/agy.log"], PathBuf::from("/tmp"));
        assert!(theirs.tui_args().is_empty());
        assert_eq!(theirs.log_file, PathBuf::from("/x/agy.log"));

        let eq = Launch::new(&["--log-file=/y.log"], PathBuf::from("/tmp"));
        assert_eq!(eq.log_file, PathBuf::from("/y.log"));

        // A prompt after `--` is not a flag.
        let prompt = Launch::new(&["--", "--log-file", "z"], PathBuf::from("/tmp"));
        assert!(prompt.adds_log_flag);
    }

    #[test]
    fn child_env_carries_the_server_token() {
        let l = Launch::new(&[], PathBuf::from("/tmp"));
        assert_eq!(
            l.child_env(),
            vec![(SERVER_TOKEN_ENV.to_string(), l.token.clone())]
        );
        assert_eq!(l.token.len(), 32);
    }

    #[test]
    fn reads_the_last_logged_http_port() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("agy.log");
        std::fs::write(
            &log,
            "I1203 server.go:1407] Language server listening on random port at 37913 for HTTPS (gRPC)\n\
             I1203 server.go:1415] Language server listening on random port at 33693 for HTTP\n\
             I1203 server.go:1415] Language server listening on random port at 40111 for HTTP\n",
        )
        .unwrap();
        assert_eq!(read_listen_addr(&log).as_deref(), Some("127.0.0.1:40111"));
        assert_eq!(read_listen_addr(&dir.path().join("missing")), None);
    }

    #[test]
    fn parses_connect_responses() {
        let ok = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{}";
        assert_eq!(parse_response(ok).unwrap(), serde_json::json!({}));

        let err = b"HTTP/1.1 401 Unauthorized\r\n\r\n{\"code\":\"unauthenticated\",\"message\":\"invalid CSRF token\"}";
        let e = parse_response(err).unwrap_err().to_string();
        assert!(e.contains("401") && e.contains("invalid CSRF token"), "{e}");

        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
        assert_eq!(parse_response(chunked).unwrap(), serde_json::json!({}));
    }

    #[test]
    fn run_state_maps_agy_enum() {
        let v = |s: &str| serde_json::json!({"conversation": {"state": {"runState": s}}});
        assert_eq!(parse_run_state(&v("RUN_STATE_IDLE")), RunState::Idle);
        assert_eq!(parse_run_state(&v("RUN_STATE_RUNNING")), RunState::Running);
        assert_eq!(parse_run_state(&v("RUN_STATE_CANCELLING")), RunState::Other);
        assert_eq!(parse_run_state(&serde_json::json!({})), RunState::Other);
        // What agy 1.5.23 actually returns: the Conversation, unwrapped.
        let bare = serde_json::json!({"id": "c", "state": {"runState": "RUN_STATE_IDLE"}});
        assert_eq!(parse_run_state(&bare), RunState::Idle);
    }

    /// One-shot loopback server standing in for agy's language server.
    fn serve_once(response: &'static str) -> (String, std::thread::JoinHandle<String>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            // Read the whole request (headers + Content-Length body) before
            // answering, or closing with unread bytes resets the connection.
            let mut req = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = s.read(&mut buf).unwrap();
                req.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&req);
                if let Some((head, body)) = text.split_once("\r\n\r\n") {
                    let len: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: "))
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    if body.len() >= len {
                        break;
                    }
                }
                if n == 0 {
                    break;
                }
            }
            s.write_all(response.as_bytes()).unwrap();
            String::from_utf8_lossy(&req).into_owned()
        });
        (addr, handle)
    }

    #[test]
    fn send_agent_message_posts_recipient_content_and_token() {
        let (addr, server) = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        let l = Launch::new(&[], PathBuf::from("/tmp"));
        *l.addr.lock().unwrap() = Some(addr);
        l.send_agent_message("conv-1", "<hcom>wake</hcom>").unwrap();
        let req = server.join().unwrap();
        assert!(req.starts_with(
            "POST /exa.language_server_pb.LanguageServerService/SendAgentMessage HTTP/1.1"
        ));
        assert!(req.contains(&format!("x-antigravity-csrf-token: {}", l.token)));
        assert!(req.contains(r#""recipient":"conv-1""#));
        assert!(req.contains(r#""content":"<hcom>wake</hcom>""#));
    }

    #[test]
    fn connection_failure_forgets_the_cached_port() {
        let l = Launch::new(&[], PathBuf::from("/nonexistent-dir"));
        // Bind and drop to get a port nothing listens on.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        *l.addr.lock().unwrap() = Some(format!("127.0.0.1:{port}"));
        assert!(l.send_agent_message("c", "x").is_err());
        assert!(l.addr.lock().unwrap().is_none());
    }
}
