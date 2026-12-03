//! Antigravity (`agy`): wake an agent through its own language-server API
//! instead of typing into the TUI.
//!
//! Every `agy` process runs a local language server that serves Connect
//! HTTP+JSON on a random loopback port. hcom launches `agy` with:
//!
//! - `ANTIGRAVITY_SERVER_CSRF_TOKEN` set to a per-launch token, which the
//!   server requires on every call (agy ignores a token for its server given
//!   any other way, and neither hooks nor MCP servers are given one), and
//! - `--log-file <path>` (unless the user passed one). The log is the only
//!   place agy reports two things hcom needs:
//!   - `Language server listening on random port at N for HTTP`, and
//!   - `Streaming conversation <id>`: the conversation the TUI shows. It
//!     changes on `/resume` and `/new` without any hook firing, so the
//!     conversation hcom's hooks last bound can be a background one.
//!
//! The delivery thread wakes the conversation on screen with
//! `SendAgentMessage`. An idle conversation starts a turn; a running one takes
//! the message into the current turn. Either way the turn's `PreInvocation`
//! hook (`gemini-beforeagent`) delivers the pending batch and acknowledges it,
//! so this API carries only the short wake, exactly like the typed `<hcom>`
//! wake it replaces, and delivery stays at-least-once through the hook's ack.
//!
//! Nothing here reads the screen, so a draft in the prompt, a mode hint, a
//! custom status line or a menu cannot hold mail back.

use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Env var `agy` reads for its language server's CSRF token.
const SERVER_TOKEN_ENV: &str = "ANTIGRAVITY_SERVER_CSRF_TOKEN";
const LOG_FILE_FLAG: &str = "--log-file";
const LISTEN_MARKER: &str = "Language server listening on random port at ";
const LISTEN_SUFFIX: &str = " for HTTP";
const STREAM_MARKER: &str = "Streaming conversation ";
const STREAM_STOP_MARKER: &str = "Stopping conversation stream";
/// Loopback calls answer in milliseconds; these bound how long a hung server
/// can hold the delivery thread (two calls per pass).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(1);
const IO_TIMEOUT: Duration = Duration::from_secs(3);
/// Responses here are a few hundred bytes; never buffer an unbounded body.
const MAX_RESPONSE_BYTES: u64 = 1 << 20;
/// Most new log bytes read per poll, so a huge reused log can't stall a pass.
const MAX_LOG_READ_BYTES: u64 = 8 << 20;
/// hcom-created logs older than this are left over from killed launches.
const STALE_LOG_AGE: Duration = Duration::from_secs(7 * 24 * 3600);
const LOG_PREFIX: &str = "hcom-agy-";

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
    /// Mid-turn (running or cancelling): its own hooks deliver.
    Busy,
    /// Missing or unrecognized: not a state to wait on.
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Conversation {
    pub run_state: RunState,
    /// Set for a subagent's (child) conversation.
    pub parent: Option<String>,
    /// Whether it has run a turn. A conversation fresh from `/new` accepts
    /// `SendAgentMessage` but does not start a turn for it (agy 1.5.23).
    pub has_turns: bool,
}

/// Why an API call failed, as far as delivery cares.
#[derive(Debug)]
pub(crate) enum CallError {
    /// Nothing was sent: no address yet, or the connection was refused.
    NotSent(String),
    /// The server answered with an error; the request had no effect.
    Rejected { status: u16, message: String },
    /// The request went out but no usable answer came back: it may have
    /// taken effect.
    Unconfirmed(String),
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CallError::NotSent(m) => write!(f, "not sent: {m}"),
            CallError::Rejected { status, message } => write!(f, "rejected ({status}): {message}"),
            CallError::Unconfirmed(m) => write!(f, "unconfirmed: {m}"),
        }
    }
}

#[derive(Debug, Default)]
struct LogState {
    /// Bytes of the log already parsed. A user's own reused log starts at its
    /// size at launch, so an earlier run's lines are never read.
    offset: u64,
    /// Bytes after the last newline, kept until the line completes.
    partial: Vec<u8>,
    addr: Option<SocketAddr>,
    foreground: Option<String>,
}

#[derive(Debug)]
pub(crate) struct Launch {
    token: String,
    log_file: PathBuf,
    /// Whether hcom added `--log-file` (false when the user passed their own).
    adds_log_flag: bool,
    log: Mutex<LogState>,
}

impl Launch {
    /// Prepare an `agy` launch and register it for this process's delivery thread.
    pub(crate) fn install(args: &[&str]) -> &'static Launch {
        LAUNCH.get_or_init(|| {
            let dir = crate::paths::hcom_path(&[".tmp", "logs", "agy"]);
            let _ = crate::paths::ensure_private_directory(&dir);
            sweep_stale_logs(&dir, STALE_LOG_AGE);
            Self::new(args, dir)
        })
    }

    fn new(args: &[&str], log_dir: PathBuf) -> Self {
        let token = uuid::Uuid::new_v4().simple().to_string();
        let user_log = user_log_file(args);
        let adds_log_flag = user_log.is_none();
        let log_file = user_log.unwrap_or_else(|| {
            log_dir.join(format!("{LOG_PREFIX}{}.log", uuid::Uuid::new_v4().simple()))
        });
        let offset = std::fs::metadata(&log_file).map(|m| m.len()).unwrap_or(0);
        Self {
            token,
            log_file,
            adds_log_flag,
            log: Mutex::new(LogState {
                offset,
                ..LogState::default()
            }),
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

    /// Read log lines written since the last poll; return the server address
    /// and the conversation the TUI shows, as last logged.
    fn poll_log(&self) -> (Option<SocketAddr>, Option<String>) {
        let Ok(mut st) = self.log.lock() else {
            return (None, None);
        };
        if let Ok(mut file) = std::fs::File::open(&self.log_file) {
            let len = file.metadata().map(|m| m.len()).unwrap_or(0);
            if len < st.offset {
                // Truncated or replaced: start over.
                st.offset = 0;
                st.partial.clear();
            }
            if len > st.offset && file.seek(SeekFrom::Start(st.offset)).is_ok() {
                let mut chunk = Vec::new();
                if let Ok(n) = (&mut file).take(MAX_LOG_READ_BYTES).read_to_end(&mut chunk) {
                    st.offset += n as u64;
                    let mut buf = std::mem::take(&mut st.partial);
                    buf.extend_from_slice(&chunk);
                    let complete = buf.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
                    st.partial = buf.split_off(complete);
                    for line in String::from_utf8_lossy(&buf).lines() {
                        apply_log_line(&mut st, line);
                    }
                }
            }
        }
        (st.addr, st.foreground.clone())
    }

    /// The conversation the TUI shows, once the server is up.
    pub(crate) fn foreground(&self) -> Option<String> {
        match self.poll_log() {
            (Some(_), fg) => fg,
            _ => None,
        }
    }

    fn call(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value, CallError> {
        let (Some(addr), _) = self.poll_log() else {
            return Err(CallError::NotSent("server address not logged yet".into()));
        };
        post_json(addr, path, &self.token, body)
    }

    pub(crate) fn conversation(&self, id: &str) -> Result<Conversation, CallError> {
        let v = self.call(
            "/product.v1.ConversationService/GetConversation",
            &serde_json::json!({ "conversationId": id }),
        )?;
        Ok(parse_conversation(&v))
    }

    /// Post `content` to the conversation as an agent message.
    pub(crate) fn send_agent_message(&self, id: &str, content: &str) -> Result<(), CallError> {
        self.call(
            "/exa.language_server_pb.LanguageServerService/SendAgentMessage",
            &serde_json::json!({ "recipient": id, "content": content }),
        )
        .map(|_| ())
    }
}

fn apply_log_line(st: &mut LogState, line: &str) {
    if let Some(rest) = line.split_once(LISTEN_MARKER).map(|(_, r)| r) {
        if let Some(port) = rest
            .strip_suffix(LISTEN_SUFFIX)
            .and_then(|p| p.trim().parse::<u16>().ok())
        {
            // A restarted server logs again; the newest port wins.
            st.addr = Some(SocketAddr::from(([127, 0, 0, 1], port)));
        }
    } else if let Some(rest) = line.split_once(STREAM_MARKER).map(|(_, r)| r) {
        let id = rest.split_whitespace().next().unwrap_or("");
        if is_conversation_id(id) {
            st.foreground = Some(id.to_string());
        }
    } else if line.contains(STREAM_STOP_MARKER) {
        st.foreground = None;
    }
}

fn is_conversation_id(s: &str) -> bool {
    s.len() == 36
        && s.chars().enumerate().all(|(i, c)| {
            matches!(i, 8 | 13 | 18 | 23) == (c == '-') && (c == '-' || c.is_ascii_hexdigit())
        })
}

fn parse_conversation(v: &serde_json::Value) -> Conversation {
    // agy 1.5 returns the Conversation itself; its docs show it wrapped in
    // `conversation`. Accept both.
    let conv = v.get("conversation").unwrap_or(v);
    let run_state = match conv.pointer("/state/runState").and_then(|s| s.as_str()) {
        Some("RUN_STATE_IDLE") => RunState::Idle,
        Some("RUN_STATE_RUNNING") | Some("RUN_STATE_CANCELLING") => RunState::Busy,
        // proto3 JSON omits a zero enum; agy's zero is unspecified, not idle.
        _ => RunState::Unknown,
    };
    let parent = conv
        .pointer("/metadata/parentConversationId")
        .and_then(|p| p.as_str())
        .filter(|p| !p.is_empty())
        .map(str::to_string);
    let has_turns = conv.pointer("/state/updateTime").is_some();
    Conversation {
        run_state,
        parent,
        has_turns,
    }
}

/// `--log-file` the user already passed (`--log-file X`, `--log-file=X`, or
/// the single-dash forms Go's `flag` also accepts), before any `--` marker.
fn user_log_file(args: &[&str]) -> Option<PathBuf> {
    let mut it = args.iter().take_while(|a| **a != "--");
    while let Some(arg) = it.next() {
        let Some(flag) = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-')) else {
            continue;
        };
        if flag == "log-file" {
            return it.next().map(PathBuf::from);
        }
        if let Some(v) = flag.strip_prefix("log-file=") {
            return Some(PathBuf::from(v));
        }
    }
    None
}

/// Delete hcom-created agy logs left by launches that never cleaned up.
fn sweep_stale_logs(dir: &Path, max_age: Duration) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !(name.starts_with(LOG_PREFIX) && name.ends_with(".log")) {
            continue;
        }
        let old = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > max_age);
        if old {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Minimal HTTP/1.1 Connect unary call. The server is loopback-only and
/// answers small JSON bodies, so a dependency-free client is enough.
fn post_json(
    addr: SocketAddr,
    path: &str,
    token: &str,
    body: &serde_json::Value,
) -> Result<serde_json::Value, CallError> {
    let payload = serde_json::to_vec(body).map_err(|e| CallError::NotSent(e.to_string()))?;
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
        .map_err(|e| CallError::NotSent(format!("connect {addr}: {e}")))?;
    let unconfirmed = |e: std::io::Error| CallError::Unconfirmed(e.to_string());
    stream
        .set_read_timeout(Some(IO_TIMEOUT))
        .map_err(unconfirmed)?;
    stream
        .set_write_timeout(Some(IO_TIMEOUT))
        .map_err(unconfirmed)?;
    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Connect-Protocol-Version: 1\r\nx-antigravity-csrf-token: {token}\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    )
    .into_bytes();
    request.extend_from_slice(&payload);
    stream.write_all(&request).map_err(unconfirmed)?;
    let mut raw = Vec::new();
    (&mut stream)
        .take(MAX_RESPONSE_BYTES)
        .read_to_end(&mut raw)
        .map_err(unconfirmed)?;
    parse_response(&raw)
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_response(raw: &[u8]) -> Result<serde_json::Value, CallError> {
    let bad = |m: &str| CallError::Unconfirmed(m.to_string());
    let split = find(raw, b"\r\n\r\n").ok_or_else(|| bad("malformed HTTP response"))?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let body = &raw[split + 4..];
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| bad("malformed HTTP status"))?;
    let chunked = head.lines().any(|l| {
        let l = l.to_ascii_lowercase();
        l.starts_with("transfer-encoding:") && l.contains("chunked")
    });
    let body = if chunked {
        dechunk(body)
    } else {
        body.to_vec()
    };
    let value: serde_json::Value = if body.iter().all(u8::is_ascii_whitespace) {
        serde_json::Value::Null
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(_) if status != 200 => serde_json::Value::Null,
            Err(e) => return Err(bad(&format!("non-JSON response: {e}"))),
        }
    };
    if status != 200 {
        let message = value
            .get("message")
            .and_then(|m| m.as_str())
            .unwrap_or("no message")
            .to_string();
        return Err(CallError::Rejected { status, message });
    }
    Ok(value)
}

/// Decode a chunked body as bytes (chunk sizes count bytes, not characters).
fn dechunk(mut rest: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(eol) = find(rest, b"\r\n") {
        let size = String::from_utf8_lossy(&rest[..eol]);
        let size = size.split(';').next().unwrap_or("").trim();
        let Ok(n) = usize::from_str_radix(size, 16) else {
            break;
        };
        let data = &rest[eol + 2..];
        if n == 0 || data.len() < n {
            break;
        }
        out.extend_from_slice(&data[..n]);
        rest = data[n..].strip_prefix(b"\r\n").unwrap_or(&data[n..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch_in(dir: &Path, args: &[&str]) -> Launch {
        Launch::new(args, dir.to_path_buf())
    }

    fn append(path: &Path, text: &str) {
        use std::fs::OpenOptions;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        f.write_all(text.as_bytes()).unwrap();
    }

    const CONV_A: &str = "334b211d-0bf6-4470-b839-c1413c8d4a96";
    const CONV_B: &str = "6913b97e-cd57-4084-920f-4a986a5e8644";

    #[test]
    fn adds_log_file_unless_user_passed_one() {
        let dir = tempfile::tempdir().unwrap();
        let ours = launch_in(dir.path(), &["--model", "pro"]);
        assert_eq!(ours.tui_args()[0], "--log-file");
        assert!(ours.tui_args()[1].contains("hcom-agy-"));

        for args in [
            &["--log-file", "/x/agy.log"][..],
            &["--log-file=/x/agy.log"],
            &["-log-file", "/x/agy.log"],
            &["-log-file=/x/agy.log"],
        ] {
            let theirs = launch_in(dir.path(), args);
            assert!(theirs.tui_args().is_empty(), "{args:?}");
            assert_eq!(theirs.log_file, PathBuf::from("/x/agy.log"), "{args:?}");
        }

        // A prompt after `--` is not a flag.
        let prompt = launch_in(dir.path(), &["--", "--log-file", "z"]);
        assert!(prompt.adds_log_flag);
    }

    #[test]
    fn child_env_carries_the_server_token() {
        let dir = tempfile::tempdir().unwrap();
        let l = launch_in(dir.path(), &[]);
        assert_eq!(
            l.child_env(),
            vec![(SERVER_TOKEN_ENV.to_string(), l.token.clone())]
        );
        assert_eq!(l.token.len(), 32);
    }

    #[test]
    fn log_gives_newest_port_and_the_conversation_on_screen() {
        let dir = tempfile::tempdir().unwrap();
        let l = launch_in(dir.path(), &[]);
        assert_eq!(l.poll_log(), (None, None));
        append(
            &l.log_file,
            "I1203 server.go:1407] Language server listening on random port at 37913 for HTTPS (gRPC)\n\
             I1203 server.go:1415] Language server listening on random port at 33693 for HTTP\n",
        );
        assert_eq!(l.poll_log().0, Some("127.0.0.1:33693".parse().unwrap()));
        // Not streaming a conversation yet: nothing to wake.
        assert_eq!(l.foreground(), None);

        append(
            &l.log_file,
            &format!("I1203 conversation_manager.go:1293] Streaming conversation {CONV_A}\n"),
        );
        assert_eq!(l.foreground().as_deref(), Some(CONV_A));

        // `/resume` B: stop, then stream B. A half-written line waits.
        append(
            &l.log_file,
            "I1203 conversation_manager.go:1229] Stopping conversation stream\n",
        );
        assert_eq!(l.foreground(), None);
        append(
            &l.log_file,
            "I1203 conversation_manager.go:1293] Streaming conv",
        );
        assert_eq!(l.foreground(), None);
        append(&l.log_file, &format!("ersation {CONV_B}\n"));
        assert_eq!(l.foreground().as_deref(), Some(CONV_B));

        // A restarted server logs a new port, which replaces the old one.
        append(
            &l.log_file,
            "I1203 server.go:1415] Language server listening on random port at 40111 for HTTP\n",
        );
        assert_eq!(l.poll_log().0, Some("127.0.0.1:40111".parse().unwrap()));
    }

    #[test]
    fn a_reused_user_log_ignores_earlier_runs() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("mine.log");
        append(
            &log,
            "] Language server listening on random port at 11111 for HTTP\n",
        );
        let path = log.to_string_lossy().into_owned();
        let l = launch_in(dir.path(), &["--log-file", &path]);
        assert_eq!(l.poll_log().0, None);
        append(
            &log,
            "] Language server listening on random port at 22222 for HTTP\n",
        );
        assert_eq!(l.poll_log().0, Some("127.0.0.1:22222".parse().unwrap()));
    }

    #[test]
    fn sweeps_only_stale_hcom_logs() {
        let dir = tempfile::tempdir().unwrap();
        let ours = dir.path().join("hcom-agy-old.log");
        let other = dir.path().join("keep.log");
        append(&ours, "x");
        append(&other, "x");
        sweep_stale_logs(dir.path(), Duration::from_secs(3600));
        assert!(ours.exists());
        sweep_stale_logs(dir.path(), Duration::ZERO);
        assert!(!ours.exists());
        assert!(other.exists());
    }

    #[test]
    fn parses_connect_responses() {
        let ok = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{}";
        assert_eq!(parse_response(ok).unwrap(), serde_json::json!({}));

        let err = b"HTTP/1.1 401 Unauthorized\r\n\r\n{\"code\":\"unauthenticated\",\"message\":\"invalid CSRF token\"}";
        match parse_response(err) {
            Err(CallError::Rejected {
                status: 401,
                message,
            }) => assert_eq!(message, "invalid CSRF token"),
            other => panic!("{other:?}"),
        }
        // A non-JSON error page is still a rejection, not a crash.
        assert!(matches!(
            parse_response(b"HTTP/1.1 404 Not Found\r\n\r\n404 page not found"),
            Err(CallError::Rejected { status: 404, .. })
        ));

        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
        assert_eq!(parse_response(chunked).unwrap(), serde_json::json!({}));
    }

    #[test]
    fn dechunk_splits_on_bytes_inside_a_multibyte_character() {
        // `é` is 2 bytes; split it across chunks. Decoding as text first
        // panicked on a non-char boundary.
        let json = "{\"t\":\"café\"}".as_bytes();
        let cut = json.iter().position(|b| *b == 0xC3).unwrap() + 1;
        let mut body = Vec::new();
        for part in [&json[..cut], &json[cut..]] {
            body.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            body.extend_from_slice(part);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"0\r\n\r\n");
        let mut raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        raw.extend_from_slice(&body);
        assert_eq!(
            parse_response(&raw).unwrap(),
            serde_json::json!({"t": "café"})
        );
    }

    #[test]
    fn conversation_state_maps_agy_enum_and_parent() {
        let v = |s: &str| serde_json::json!({"conversation": {"state": {"runState": s}}});
        assert_eq!(
            parse_conversation(&v("RUN_STATE_IDLE")).run_state,
            RunState::Idle
        );
        assert_eq!(
            parse_conversation(&v("RUN_STATE_RUNNING")).run_state,
            RunState::Busy
        );
        assert_eq!(
            parse_conversation(&v("RUN_STATE_CANCELLING")).run_state,
            RunState::Busy
        );
        assert_eq!(
            parse_conversation(&serde_json::json!({})).run_state,
            RunState::Unknown
        );
        // What agy 1.5.23 actually returns: the Conversation, unwrapped.
        let bare = serde_json::json!({"id": "c", "metadata": {"rootConversationId": "c"},
                                      "state": {"runState": "RUN_STATE_IDLE",
                                                "updateTime": "2026-12-03T20:41:37Z"}});
        assert_eq!(
            parse_conversation(&bare),
            Conversation {
                run_state: RunState::Idle,
                parent: None,
                has_turns: true,
            }
        );
        // Fresh from `/new`: idle, but no turn has run yet.
        let fresh = serde_json::json!({"id": "n", "state": {"runState": "RUN_STATE_IDLE"}});
        assert!(!parse_conversation(&fresh).has_turns);
        let child = serde_json::json!({"metadata": {"parentConversationId": "p"}});
        assert_eq!(parse_conversation(&child).parent.as_deref(), Some("p"));
    }

    /// One-shot loopback server standing in for agy's language server.
    fn serve_once(response: &'static str) -> (SocketAddr, std::thread::JoinHandle<String>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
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
        let dir = tempfile::tempdir().unwrap();
        let l = launch_in(dir.path(), &[]);
        l.log.lock().unwrap().addr = Some(addr);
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
    fn errors_say_whether_the_request_went_out() {
        let dir = tempfile::tempdir().unwrap();
        let l = launch_in(dir.path(), &[]);
        assert!(matches!(
            l.send_agent_message("c", "x"),
            Err(CallError::NotSent(_))
        ));

        // Bind and drop to get a port nothing listens on.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        l.log.lock().unwrap().addr = Some(SocketAddr::from(([127, 0, 0, 1], port)));
        assert!(matches!(
            l.send_agent_message("c", "x"),
            Err(CallError::NotSent(_))
        ));

        // Accepted, then the connection drops without an answer.
        let (addr, server) = serve_once("");
        l.log.lock().unwrap().addr = Some(addr);
        assert!(matches!(
            l.send_agent_message("c", "x"),
            Err(CallError::Unconfirmed(_))
        ));
        server.join().unwrap();
    }
}
