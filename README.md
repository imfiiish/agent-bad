# Forge — a Rust + GPUI coding agent

Forge is a native desktop coding agent built with **Rust** and **[GPUI](https://gpui.rs)** (the GPU-accelerated UI framework behind Zed). It talks to any **OpenAI-compatible** Chat Completions endpoint and works autonomously inside a local workspace using tool calling.

```
cargo run --release
```

Set your credentials via environment variables or the in-app **Settings** dialog:

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional
export OPENAI_MODEL="gpt-4o-mini"                     # optional
export FORGE_WORKSPACE="/path/to/your/project"        # optional
cargo run --release
```

### DeepSeek

Forge also works directly with the [DeepSeek API](https://api-docs.deepseek.com/):

```bash
export DEEPSEEK_API_KEY="sk-..."
export DEEPSEEK_BASE_URL="https://api.deepseek.com"   # optional
export DEEPSEEK_MODEL="deepseek-flash"                # optional (or deepseek-v4-pro)
cargo run --release
```

## Features

- **Native GPUI desktop UI** — dark chat transcript, streamed assistant/reasoning output, tool-call cards, auto-scrolling transcript, token counter, and a settings modal.
- **OpenAI API compatible** — standard `POST /chat/completions` request format with `messages`, `tools`, `tool_choice: "auto"`, and `tool` role results. Works with OpenAI, Azure OpenAI gateways, Ollama, vLLM, LM Studio, OpenRouter, and other compatible servers.
- **DeepSeek thinking mode** — preserves `reasoning_content` across assistant/tool turns (required by DeepSeek when tools are supplied), renders the chain of thought in the transcript, and accepts `DEEPSEEK_*` environment variables.
- **Autonomous coding loop** — the model can inspect files, edit code, run commands, and continue until the task is done (up to 25 model turns per prompt).
- **Built-in tools**
  - `list_files` — list files/directories (optionally recursive)
  - `search_files` — plain-text content search with file/line results
  - `read_file` — numbered line ranges with sensible truncation
  - `write_file` — create or overwrite files (creates parent directories)
  - `edit_file` — exact snippet replacement with uniqueness check
  - `run_command` — non-interactive shell command execution with timeout, process-group kill, and output truncation
- **Workspace sandboxing for file tools** — paths are resolved relative to the workspace root; `..` traversal, absolute paths outside the workspace, and symlink escapes are rejected.
- **Cancel / New chat** — stop an in-flight agent run (`Stop` button or `Esc`); commands running at cancel time are killed.
- **Copy / paste** — `Ctrl/Cmd+C`, `Ctrl/Cmd+V`, `Ctrl/Cmd+X`, and `Ctrl/Cmd+A` work in every text field, and transcript items (messages, reasoning, code blocks, tool output, errors) have one-click **Copy** buttons.
- **Persistent settings** — saved to `~/.config/forge/config.json` (mode `0600` on Unix) and overridable by environment variables.
- **Markdown-ish rendering** — fenced code blocks in assistant responses are rendered in a monospace code block.
- **ANSI-safe command output** — terminal escape sequences are stripped before returning output to the UI and the model.

## Configuration

The settings dialog (header → **Settings**, or `Esc` to close) edits:

| Field | Environment override | Default |
| --- | --- | --- |
| API base URL | `OPENAI_BASE_URL`, `DEEPSEEK_BASE_URL` | `https://api.openai.com/v1` |
| API key | `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` | _(empty; allowed for local servers)_ |
| Model | `OPENAI_MODEL`, `DEEPSEEK_MODEL` | `gpt-4o-mini` (`deepseek-flash` when the base URL is DeepSeek) |
| Workspace path | `FORGE_WORKSPACE` | current directory |

A base URL can be given as either a root (`https://api.openai.com`), a versioned base (`https://api.openai.com/v1`), or a full endpoint (`.../chat/completions`); Forge normalizes it to `/v1/chat/completions` when needed.

Config file: `$XDG_CONFIG_HOME/forge/config.json` or `~/.config/forge/config.json`.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Enter` | Send message from the composer |
| `Esc` | Close settings, or cancel the running agent |
| `Cmd/Ctrl+Q` | Quit |
| Standard text editing | Arrows, Home/End, Shift+arrow selection, copy/cut/paste |

## How it works

```
src/
├── main.rs        GPUI app: layout, transcript, composer, settings, async agent loop
├── text_input.rs  Custom single-line GPUI text input (IME, selection, clipboard)
├── openai.rs      OpenAI Chat Completions client + message/tool-call types
├── tools.rs       Tool schemas, workspace path sandbox, tool execution
└── config.rs      Config load/save/validate and environment overrides
```

On each user message Forge:

1. Appends the user message and a system prompt describing the workspace to the conversation.
2. Calls `POST {base_url}/chat/completions` with the tool definitions.
3. If the assistant returns `tool_calls`, executes each call sequentially in the background, appends `role: "tool"` messages with the results, and calls the model again.
4. Stops when the model responds without tool calls, an error occurs, the user cancels, or the turn limit is reached.

The UI stays responsive while network requests and commands run on GPUI's background executor.

## Testing

```bash
cargo test        # OpenAI parsing/endpoint normalization + tool sandbox/execution tests
cargo clippy
```

For scripted smoke tests you can set `FORGE_AUTO_PROMPT="..."` when launching; Forge fills the composer and submits that prompt once the window opens.

## Notes and limits

- Requests use streaming Chat Completions (`stream: true` with SSE) so assistant text and reasoning appear incrementally. If a compatible server ignores streaming and returns a normal JSON response, Forge still accepts it.
- Dialog-based agent actions are not sandboxed at the OS level: `run_command` executes a real shell in the workspace, so review command output and be careful about what you ask the agent to run.
- The composer is a single-line input (pasted newlines are converted to spaces).

## License

MIT
