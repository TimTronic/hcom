//! Antigravity (`agy`) launch preprocessing: workspace trust.
//!
//! agy asks "Do you trust the contents of this project?" on the first run in
//! a folder and has no flag to skip it. A headless launch sits on that dialog
//! with nobody to answer, and an agent launching another agent should not have
//! to. agy keeps the answer in `trustedWorkspaces` in
//! `<gemini dir>/antigravity-cli/settings.json`, matched by exact path (a
//! trusted parent does not cover a subfolder, verified on agy 1.5.23), so the
//! launch dir is added there, as hcom does for Copilot and Qoder. Like theirs,
//! the entry persists.

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde_json::Value;

fn settings_path() -> PathBuf {
    crate::runtime_env::gemini_family_config_dir()
        .join("antigravity-cli")
        .join("settings.json")
}

/// Pre-seed agy's trusted workspaces with the launch dir.
pub(crate) fn ensure_antigravity_workspace_trusted(workspace: &Path) -> anyhow::Result<()> {
    ensure_trusted_at(&settings_path(), workspace)
}

fn ensure_trusted_at(path: &Path, workspace: &Path) -> anyhow::Result<()> {
    let normalized = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());
    let folder = normalized.to_string_lossy().to_string();
    let existing = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            return Err(e)
                .with_context(|| format!("failed to read agy settings {}", path.display()));
        }
    };
    let Some(updated) = settings_with_trusted_folder(&existing, &folder)
        .with_context(|| format!("agy settings {}", path.display()))?
    else {
        return Ok(());
    };
    eprintln!(
        "[hcom] Auto-approving Antigravity folder trust prompt for {} (config: {})",
        normalized.display(),
        path.display()
    );
    crate::paths::atomic_write_io(path, &updated)?;
    Ok(())
}

/// `existing` with `folder` added to `trustedWorkspaces`, or `None` when it
/// is already there. Every other setting is kept as is.
fn settings_with_trusted_folder(existing: &str, folder: &str) -> anyhow::Result<Option<String>> {
    let mut root: serde_json::Map<String, Value> = if existing.trim().is_empty() {
        serde_json::Map::new()
    } else {
        serde_json::from_str::<Value>(existing)
            .context("invalid JSON")?
            .as_object()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("settings must be a JSON object"))?
    };
    let list = root
        .entry("trustedWorkspaces")
        .or_insert_with(|| Value::Array(vec![]));
    let Some(list) = list.as_array_mut() else {
        anyhow::bail!("trustedWorkspaces must be an array");
    };
    if list.iter().any(|v| v.as_str() == Some(folder)) {
        return Ok(None);
    }
    list.push(Value::String(folder.to_string()));
    let mut out = serde_json::to_string_pretty(&Value::Object(root))?;
    out.push('\n');
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_folder_and_keeps_other_settings() {
        let existing =
            r#"{"model": "pro", "trustedWorkspaces": ["/a"], "permissions": {"allow": ["x"]}}"#;
        let out = settings_with_trusted_folder(existing, "/b")
            .unwrap()
            .unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["trustedWorkspaces"], serde_json::json!(["/a", "/b"]));
        assert_eq!(v["model"], "pro");
        assert_eq!(v["permissions"]["allow"], serde_json::json!(["x"]));
    }

    #[test]
    fn already_trusted_is_left_alone() {
        let existing = r#"{"trustedWorkspaces": ["/a"]}"#;
        assert!(
            settings_with_trusted_folder(existing, "/a")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn creates_list_or_file_when_missing() {
        let out = settings_with_trusted_folder("", "/a").unwrap().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&out).unwrap(),
            serde_json::json!({"trustedWorkspaces": ["/a"]})
        );
        let out = settings_with_trusted_folder(r#"{"model":"m"}"#, "/a")
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&out).unwrap()["trustedWorkspaces"],
            serde_json::json!(["/a"])
        );
    }

    #[test]
    fn malformed_settings_are_an_error_not_overwritten() {
        assert!(settings_with_trusted_folder("{not json", "/a").is_err());
        assert!(settings_with_trusted_folder("[]", "/a").is_err());
        assert!(settings_with_trusted_folder(r#"{"trustedWorkspaces": "/a"}"#, "/a").is_err());
    }

    #[test]
    fn writes_canonical_path_once() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir(&ws).unwrap();
        let settings = dir.path().join("cfg").join("settings.json");
        ensure_trusted_at(&settings, &ws.join(".")).unwrap();
        ensure_trusted_at(&settings, &ws).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&settings).unwrap()).unwrap();
        let canonical = ws.canonicalize().unwrap().to_string_lossy().to_string();
        assert_eq!(v["trustedWorkspaces"], serde_json::json!([canonical]));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&settings).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "agy settings must stay private");
        }
    }
}
