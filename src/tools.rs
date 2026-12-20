use crate::openai::truncate_chars;
use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const MAX_LIST_ENTRIES: usize = 500;
const MAX_SEARCH_MATCHES: usize = 120;
const MAX_SEARCH_FILE_SIZE: u64 = 2 * 1024 * 1024;
const MAX_READ_LINES: usize = 400;
const MAX_TOOL_OUTPUT_CHARS: usize = 12_000;

#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub content: String,
    pub is_error: bool,
}

pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files and directories inside the workspace. Use recursive=true to see a project tree. Common build/vendor folders are skipped when recursive.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path relative to the workspace root. Defaults to '.'."
                        },
                        "recursive": {
                            "type": "boolean",
                            "description": "Whether to descend into subdirectories. Defaults to false."
                        }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search text files in the workspace for lines containing a plain-text query (not a regex). Returns file path, line number, and matching line.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Plain text to search for."
                        },
                        "path": {
                            "type": "string",
                            "description": "File or directory to search, relative to the workspace root. Defaults to '.'."
                        },
                        "case_sensitive": {
                            "type": "boolean",
                            "description": "Defaults to false."
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file from the workspace. Returns numbered lines. Use start_line and max_lines for large files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root."
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "1-based first line to read. Defaults to 1."
                        },
                        "max_lines": {
                            "type": "integer",
                            "description": "Maximum number of lines to return. Defaults to 250, max 400."
                        }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file in the workspace with the provided content. Parent directories are created automatically. Prefer edit_file for small targeted changes to existing files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root."
                        },
                        "content": {
                            "type": "string",
                            "description": "Full new contents of the file."
                        }
                    },
                    "required": ["path", "content"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace an exact text snippet in an existing file. old_text must match exactly once unless replace_all is true. Include enough surrounding context to make the match unique.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root."
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text to replace."
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text."
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence instead of requiring exactly one. Defaults to false."
                        }
                    },
                    "required": ["path", "old_text", "new_text"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a non-interactive shell command in the workspace and return exit status, stdout and stderr. Use this to build, test, format, inspect git state, or run project tooling. Long output is truncated in the middle.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute."
                        },
                        "cwd": {
                            "type": "string",
                            "description": "Optional working directory relative to the workspace root."
                        },
                        "timeout_secs": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (1-600). Defaults to the app setting."
                        }
                    },
                    "required": ["command"],
                    "additionalProperties": false
                }
            }
        }),
    ]
}

pub fn execute_tool(
    workspace: &Path,
    name: &str,
    arguments: &str,
    default_timeout_secs: u64,
    cancel: &Arc<AtomicBool>,
) -> ToolOutcome {
    let result = (|| -> Result<String> {
        let args = if arguments.trim().is_empty() {
            json!({})
        } else {
            match serde_json::from_str::<Value>(arguments) {
                Ok(value @ Value::Object(_)) => value,
                Ok(_) => bail!("Tool arguments must be a JSON object."),
                Err(error) => bail!("Invalid JSON arguments: {error}"),
            }
        };

        match name {
            "list_files" => list_files(workspace, &args),
            "search_files" => search_files(workspace, &args),
            "read_file" => read_file(workspace, &args),
            "write_file" => write_file(workspace, &args),
            "edit_file" => edit_file(workspace, &args),
            "run_command" => run_command(workspace, &args, default_timeout_secs, cancel),
            other => bail!("Unknown tool: {other}"),
        }
    })();

    match result {
        Ok(content) => ToolOutcome {
            content,
            is_error: false,
        },
        Err(error) => ToolOutcome {
            content: format!("Error: {error:#}"),
            is_error: true,
        },
    }
}

/// A short single-line summary of a tool call for display in the transcript.
pub fn tool_summary(name: &str, arguments: &str) -> String {
    let args = serde_json::from_str::<Value>(arguments).unwrap_or(Value::Null);
    let s = |key: &str| args.get(key).and_then(Value::as_str).unwrap_or("");
    let summary = match name {
        "run_command" => {
            let command = s("command");
            let first_line = command.lines().next().unwrap_or(command);
            format!("$ {first_line}")
        }
        "read_file" => {
            let path = s("path");
            let start = args.get("start_line").and_then(Value::as_u64);
            let max = args.get("max_lines").and_then(Value::as_u64);
            match (start, max) {
                (Some(start), Some(max)) => format!("{path} (lines {start}–{})", start + max - 1),
                (Some(start), None) => format!("{path} (from line {start})"),
                _ => path.to_string(),
            }
        }
        "write_file" => {
            let bytes = s("content").len();
            format!("{} ({bytes} bytes)", s("path"))
        }
        "edit_file" => s("path").to_string(),
        "search_files" => {
            let query = s("query");
            let path = s("path");
            if path.is_empty() {
                format!("\"{query}\"")
            } else {
                format!("\"{query}\" in {path}")
            }
        }
        "list_files" => {
            let path = s("path");
            let path = if path.is_empty() { "." } else { path };
            if args
                .get("recursive")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                format!("{path} (recursive)")
            } else {
                path.to_string()
            }
        }
        _ => String::new(),
    };
    truncate_chars(summary.trim(), 140)
}

fn list_files(workspace: &Path, args: &Value) -> Result<String> {
    let path_arg = opt_str(args, "path").unwrap_or(".");
    let recursive = args
        .get("recursive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let root = fs::canonicalize(workspace)
        .with_context(|| format!("Workspace not accessible: {}", workspace.display()))?;
    let dir = resolve_path(workspace, path_arg)?;
    if !dir.exists() {
        bail!("Path does not exist: {path_arg}");
    }
    if !dir.is_dir() {
        bail!("Not a directory: {path_arg}");
    }

    let mut entries = Vec::new();
    if recursive {
        let mut stack = vec![dir];
        'walk: while let Some(current) = stack.pop() {
            let Ok(read_dir) = fs::read_dir(&current) else {
                continue;
            };
            let mut children: Vec<_> = read_dir.filter_map(|e| e.ok()).collect();
            children.sort_by_key(|entry| entry.file_name());
            for entry in children {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if should_skip_dir(&name_str) {
                    continue;
                }
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                let rel = path.strip_prefix(&root).unwrap_or(&path);
                if meta.is_dir() {
                    entries.push(format!("{}/", rel.display()));
                    stack.push(path);
                } else {
                    entries.push(rel.display().to_string());
                }
                if entries.len() >= MAX_LIST_ENTRIES {
                    break 'walk;
                }
            }
        }
        entries.sort();
    } else {
        let read_dir =
            fs::read_dir(&dir).with_context(|| format!("Cannot list directory: {path_arg}"))?;
        let mut children: Vec<_> = read_dir.filter_map(|e| e.ok()).collect();
        children.sort_by_key(|entry| entry.file_name());
        for entry in children {
            let path = entry.path();
            let rel = path.strip_prefix(&root).unwrap_or(&path);
            let is_dir = fs::symlink_metadata(&path)
                .map(|m| m.is_dir())
                .unwrap_or(false);
            if is_dir {
                entries.push(format!("{}/", rel.display()));
            } else {
                entries.push(rel.display().to_string());
            }
        }
    }

    if entries.is_empty() {
        return Ok("(empty directory)".to_string());
    }
    let truncated = entries.len() >= MAX_LIST_ENTRIES;
    let mut output = entries.join("\n");
    if truncated {
        output.push_str(&format!(
            "\n... (truncated at {MAX_LIST_ENTRIES} entries; list a subdirectory for more)"
        ));
    }
    Ok(output)
}

fn search_files(workspace: &Path, args: &Value) -> Result<String> {
    let query = required_str(args, "query")?;
    if query.trim().is_empty() {
        bail!("query must not be empty");
    }
    let path_arg = opt_str(args, "path").unwrap_or(".");
    let case_sensitive = args
        .get("case_sensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let root = fs::canonicalize(workspace)
        .with_context(|| format!("Workspace not accessible: {}", workspace.display()))?;
    let target = resolve_path(workspace, path_arg)?;
    if !target.exists() {
        bail!("Path does not exist: {path_arg}");
    }

    let needle_lower = query.to_lowercase();
    let mut files = Vec::new();
    if target.is_file() {
        files.push(target);
    } else if target.is_dir() {
        let mut stack = vec![target];
        while let Some(dir) = stack.pop() {
            if files.len() >= 20_000 {
                break;
            }
            let Ok(read_dir) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in read_dir.filter_map(|e| e.ok()) {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if should_skip_dir(&name_str) {
                    continue;
                }
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.is_dir() {
                    stack.push(path);
                } else if meta.is_file() {
                    files.push(path);
                }
            }
        }
        files.sort();
    } else {
        bail!("Unsupported path: {path_arg}");
    }

    let mut matches = Vec::new();
    let mut files_searched = 0usize;
    'outer: for file in files {
        files_searched += 1;
        let Ok(meta) = fs::metadata(&file) else {
            continue;
        };
        if meta.len() == 0 || meta.len() > MAX_SEARCH_FILE_SIZE {
            continue;
        }
        let Ok(mut handle) = fs::File::open(&file) else {
            continue;
        };
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        if handle.read_to_end(&mut bytes).is_err() {
            continue;
        }
        if bytes.iter().take(4096).any(|b| *b == 0) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let rel = file.strip_prefix(&root).unwrap_or(&file);
        for (index, line) in text.lines().enumerate() {
            let is_match = if case_sensitive {
                line.contains(query)
            } else {
                line.to_lowercase().contains(&needle_lower)
            };
            if is_match {
                let trimmed = line.trim();
                matches.push(format!(
                    "{}:{}: {}",
                    rel.display(),
                    index + 1,
                    truncate_chars(trimmed, 240)
                ));
                if matches.len() >= MAX_SEARCH_MATCHES {
                    break 'outer;
                }
            }
        }
    }

    if matches.is_empty() {
        return Ok(format!(
            "No matches for \"{query}\" ({files_searched} files searched)."
        ));
    }
    let mut output = matches.join("\n");
    if matches.len() >= MAX_SEARCH_MATCHES {
        output.push_str(&format!(
            "\n... (limited to {MAX_SEARCH_MATCHES} matches; narrow the search path or query)"
        ));
    }
    Ok(output)
}

fn read_file(workspace: &Path, args: &Value) -> Result<String> {
    let path_arg = required_str(args, "path")?;
    let start_line = args
        .get("start_line")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let max_lines = args
        .get("max_lines")
        .and_then(Value::as_u64)
        .unwrap_or(250)
        .clamp(1, MAX_READ_LINES as u64) as usize;
    let root = fs::canonicalize(workspace)
        .with_context(|| format!("Workspace not accessible: {}", workspace.display()))?;
    let path = resolve_path(workspace, path_arg)?;
    if !path.exists() {
        bail!("File does not exist: {path_arg}");
    }
    if path.is_dir() {
        bail!("{path_arg} is a directory; use list_files instead");
    }
    let bytes = fs::read(&path).with_context(|| format!("Cannot read {path_arg}"))?;
    if bytes.iter().take(8192).any(|b| *b == 0) {
        bail!("{path_arg} appears to be a binary file");
    }
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();
    if total_lines == 0 {
        return Ok(format!("(empty file: {})", relative_display(&root, &path)));
    }
    if start_line > total_lines {
        return Ok(format!(
            "(start_line {start_line} is past the end of the file; file has {total_lines} lines)"
        ));
    }

    let mut output = String::new();
    let mut shown = 0usize;
    let mut char_budget = MAX_TOOL_OUTPUT_CHARS;
    for (offset, line) in lines
        .iter()
        .skip(start_line - 1)
        .take(max_lines)
        .enumerate()
    {
        let number = start_line + offset;
        let line_text = truncate_chars(line, 2000);
        let rendered = format!("{number:>6} | {line_text}\n");
        if rendered.len() > char_budget && shown > 0 {
            output.push_str("... (output truncated; use start_line to read further)\n");
            break;
        }
        char_budget = char_budget.saturating_sub(rendered.len());
        output.push_str(&rendered);
        shown += 1;
    }
    let last_shown = start_line + shown.saturating_sub(1);
    if last_shown < total_lines && !output.contains("output truncated") {
        output.push_str(&format!(
            "... (showing lines {start_line}-{last_shown} of {total_lines}; call read_file again with start_line={} to continue)\n",
            last_shown + 1
        ));
    }
    let _ = root;
    Ok(output.trim_end().to_string())
}

fn write_file(workspace: &Path, args: &Value) -> Result<String> {
    let path_arg = required_str(args, "path")?;
    let content = required_str(args, "content")?;
    if content.len() > 10 * 1024 * 1024 {
        bail!("Content is too large (limit 10 MB)");
    }
    let root = fs::canonicalize(workspace)
        .with_context(|| format!("Workspace not accessible: {}", workspace.display()))?;
    let path = resolve_path(workspace, path_arg)?;
    if path.is_dir() {
        bail!("{path_arg} is a directory");
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Cannot create parent directory for {path_arg}"))?;
    }
    fs::write(&path, content.as_bytes()).with_context(|| format!("Cannot write {path_arg}"))?;
    let lines = content.lines().count();
    Ok(format!(
        "Wrote {} bytes ({lines} lines) to {}",
        content.len(),
        relative_display(&root, &path)
    ))
}

fn edit_file(workspace: &Path, args: &Value) -> Result<String> {
    let path_arg = required_str(args, "path")?;
    let old_text = required_str(args, "old_text")?;
    let new_text = required_str(args, "new_text")?;
    let replace_all = args
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if old_text.is_empty() {
        bail!("old_text must not be empty; use write_file to create or overwrite a file");
    }
    let root = fs::canonicalize(workspace)
        .with_context(|| format!("Workspace not accessible: {}", workspace.display()))?;
    let path = resolve_path(workspace, path_arg)?;
    if !path.exists() {
        bail!("File does not exist: {path_arg}");
    }
    if path.is_dir() {
        bail!("{path_arg} is a directory");
    }
    let content = fs::read_to_string(&path)
        .with_context(|| format!("{path_arg} is not readable UTF-8 text"))?;
    let count = content.matches(old_text).count();
    if count == 0 {
        bail!(
            "old_text was not found in {path_arg}. Read the file again and make sure old_text matches exactly, including whitespace."
        );
    }
    if count > 1 && !replace_all {
        bail!(
            "old_text occurs {count} times in {path_arg}. Provide more surrounding context to make it unique, or pass replace_all=true."
        );
    }
    if old_text == new_text {
        return Ok(format!("No changes needed in {path_arg}"));
    }
    let updated = if replace_all {
        content.replace(old_text, new_text)
    } else {
        content.replacen(old_text, new_text, 1)
    };
    fs::write(&path, updated.as_bytes()).with_context(|| format!("Cannot write {path_arg}"))?;
    Ok(format!(
        "Replaced {} occurrence(s) in {}",
        count,
        relative_display(&root, &path)
    ))
}

fn run_command(
    workspace: &Path,
    args: &Value,
    default_timeout_secs: u64,
    cancel: &Arc<AtomicBool>,
) -> Result<String> {
    let command = required_str(args, "command")?;
    if command.trim().is_empty() {
        bail!("command must not be empty");
    }
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(default_timeout_secs)
        .clamp(1, 600);
    let cwd = match opt_str(args, "cwd") {
        Some(cwd) if !cwd.trim().is_empty() => resolve_path(workspace, cwd)?,
        _ => resolve_path(workspace, ".")?,
    };
    if !cwd.exists() {
        bail!("Working directory does not exist");
    }
    if !cwd.is_dir() {
        bail!("Working directory is not a directory");
    }

    let mut process = shell_command(command);
    process
        .current_dir(&cwd)
        .env("NO_COLOR", "1")
        .env("CLICOLOR", "0")
        .env("PAGER", "cat")
        .env("GIT_PAGER", "cat")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        process.process_group(0);
    }

    let mut child = process
        .spawn()
        .with_context(|| format!("Failed to start command: {command}"))?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = std::thread::spawn(move || read_pipe(stdout_pipe));
    let stderr_reader = std::thread::spawn(move || read_pipe(stderr_pipe));

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let mut timed_out = false;
    let mut canceled = false;
    let status = loop {
        if cancel.load(Ordering::SeqCst) {
            canceled = true;
            kill_process_tree(&mut child);
            break child.wait().ok();
        }
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    kill_process_tree(&mut child);
                    break child.wait().ok();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(error) => {
                kill_process_tree(&mut child);
                let _ = child.wait();
                bail!("Failed while waiting for command: {error}");
            }
        }
    };

    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    let stdout = strip_ansi(&String::from_utf8_lossy(&stdout));
    let stderr = strip_ansi(&String::from_utf8_lossy(&stderr));

    if canceled {
        bail!("Command canceled by user.");
    }
    if timed_out {
        bail!("Command timed out after {timeout_secs}s and was terminated.");
    }

    let status_label = match status {
        Some(status) => match status.code() {
            Some(code) => format!("exit code {code}"),
            None => "terminated by signal".to_string(),
        },
        None => "unknown exit status".to_string(),
    };
    let success = status.map(|s| s.success()).unwrap_or(false);

    let mut output = format!("[{status_label}]\n");
    if !stdout.trim().is_empty() {
        output.push_str("stdout:\n");
        output.push_str(stdout.trim_end());
        output.push('\n');
    }
    if !stderr.trim().is_empty() {
        output.push_str("stderr:\n");
        output.push_str(stderr.trim_end());
        output.push('\n');
    }
    if stdout.trim().is_empty() && stderr.trim().is_empty() {
        output.push_str("(no output)\n");
    }
    let output = truncate_middle(output.trim_end(), MAX_TOOL_OUTPUT_CHARS);
    if success {
        Ok(output)
    } else {
        Err(anyhow!("{output}"))
    }
}

fn shell_command(command: &str) -> Command {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(command);
        cmd
    }
    #[cfg(not(windows))]
    {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    }
}

fn read_pipe(pipe: Option<impl Read>) -> Vec<u8> {
    let mut bytes = Vec::new();
    if let Some(mut pipe) = pipe {
        let _ = pipe.read_to_end(&mut bytes);
    }
    bytes
}

fn kill_process_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pid = child.id() as i32;
        if pid > 0 {
            // The child is a process-group leader (process_group(0)), so kill
            // the whole group to avoid leaving grandchildren holding the pipes.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    let _ = child.kill();
}

/// Resolve a path relative to the workspace, rejecting traversal and symlink
/// escapes. Absolute paths are accepted only when they are inside the
/// workspace.
pub fn resolve_path(workspace: &Path, input: &str) -> Result<PathBuf> {
    let root = fs::canonicalize(workspace)
        .with_context(|| format!("Workspace not accessible: {}", workspace.display()))?;
    let trimmed = input.trim();
    let path = if trimmed.is_empty() || trimmed == "." {
        Path::new(".")
    } else {
        Path::new(trimmed)
    };
    let relative: PathBuf = if path.is_absolute() {
        path.strip_prefix(&root)
            .map_err(|_| anyhow!("Path is outside the workspace: {input}"))?
            .to_path_buf()
    } else {
        path.to_path_buf()
    };
    for component in relative.components() {
        match component {
            Component::ParentDir => bail!("Path may not contain '..': {input}"),
            Component::RootDir | Component::Prefix(_) => bail!("Invalid path: {input}"),
            _ => {}
        }
    }
    let candidate = root.join(&relative);
    let mut existing = candidate.clone();
    let mut tail = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        if !existing.pop() {
            break;
        }
    }
    let canonical_existing = if existing.exists() {
        fs::canonicalize(&existing).with_context(|| format!("Cannot resolve path: {input}"))?
    } else {
        root.clone()
    };
    if !canonical_existing.starts_with(&root) {
        bail!("Path escapes the workspace: {input}");
    }
    let mut resolved = canonical_existing;
    for name in tail.into_iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

fn relative_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | ".hg" | ".svn" | "target" | "node_modules" | ".venv" | "venv" | "__pycache__"
    )
}

fn required_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Missing required string argument '{key}'"))
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

/// Remove ANSI CSI/OSC escape sequences and carriage returns from terminal
/// output so tool results stay readable in the transcript and for the model.
#[allow(clippy::while_let_on_iterator)]
fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\u{1b}' => match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for next in chars.by_ref() {
                        if ('@'..='~').contains(&next) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(next) = chars.next() {
                        if next == '\u{7}' {
                            break;
                        }
                        if next == '\u{1b}' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            },
            '\r' => {}
            other => out.push(other),
        }
    }
    out
}

fn truncate_middle(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let head_chars = max_chars * 2 / 3;
    let tail_chars = max_chars.saturating_sub(head_chars);
    let omitted = total.saturating_sub(head_chars + tail_chars);
    let head: String = text.chars().take(head_chars).collect();
    let tail: String = text.chars().skip(total - tail_chars).collect();
    format!("{head}\n... [{omitted} characters omitted] ...\n{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn temp_workspace(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "forge-tools-test-{}-{name}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn path_traversal_is_rejected() {
        let ws = temp_workspace("traversal");
        assert!(resolve_path(&ws, "../etc/passwd").is_err());
        assert!(resolve_path(&ws, "/etc/passwd").is_err());
        assert_eq!(resolve_path(&ws, "a/b.txt").unwrap(), ws.join("a/b.txt"));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn write_read_edit_search_list() {
        let ws = temp_workspace("ops");
        let cancel = Arc::new(AtomicBool::new(false));
        let out = execute_tool(
            &ws,
            "write_file",
            r#"{"path":"src/hello.txt","content":"hello world\nsecond line\n"}"#,
            5,
            &cancel,
        );
        assert!(!out.is_error, "{}", out.content);

        let out = execute_tool(&ws, "read_file", r#"{"path":"src/hello.txt"}"#, 5, &cancel);
        assert!(!out.is_error);
        assert!(out.content.contains("hello world"));

        let out = execute_tool(
            &ws,
            "edit_file",
            r#"{"path":"src/hello.txt","old_text":"world","new_text":"forge"}"#,
            5,
            &cancel,
        );
        assert!(!out.is_error, "{}", out.content);

        let out = execute_tool(&ws, "search_files", r#"{"query":"FORGE"}"#, 5, &cancel);
        assert!(!out.is_error);
        assert!(out.content.contains("src/hello.txt:1"));

        let out = execute_tool(&ws, "list_files", r#"{"recursive":true}"#, 5, &cancel);
        assert!(!out.is_error);
        assert!(out.content.contains("src/hello.txt"));

        let out = execute_tool(&ws, "run_command", r#"{"command":"echo ok"}"#, 5, &cancel);
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("ok"));

        let _ = fs::remove_dir_all(&ws);
    }
}
