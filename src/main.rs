mod config;
mod openai;
mod text_input;
mod tools;

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

use config::Config;
use gpui::{
    AnyElement, App, AsyncApp, Bounds, ClipboardItem, Context, Entity, Focusable, FontWeight,
    KeyBinding, ScrollHandle, SharedString, TitlebarOptions, WeakEntity, Window, WindowBounds,
    WindowOptions, actions, div, prelude::*, px, rgb, rgba, size,
};
use gpui_platform::application;
use openai::{ChatCompletionResult, ChatMessage, OpenAiClient, StreamDelta, Usage};
use text_input::TextInput;
use tools::{ToolOutcome, tool_definitions, tool_summary};

actions!(forge, [SubmitMessage, QuitApp, Dismiss]);

const BG: u32 = 0x0f1115;
const PANEL: u32 = 0x151922;
const PANEL_ALT: u32 = 0x1a202b;
const INPUT_BG: u32 = 0x11151c;
const BORDER: u32 = 0x2a3242;
const BORDER_SOFT: u32 = 0x222938;
const TEXT: u32 = 0xe8eaf0;
const MUTED: u32 = 0x8d96aa;
const FAINT: u32 = 0x626b7e;
const ACCENT: u32 = 0x6ea8fe;
const ACCENT_DARK: u32 = 0x3d6fb8;
const USER_BG: u32 = 0x1c2b42;
const USER_BORDER: u32 = 0x2d4466;
const CODE_BG: u32 = 0x0b0e13;
const CODE_FG: u32 = 0xd5dae6;
const GREEN: u32 = 0x5fd38d;
const RED: u32 = 0xf87171;
const RED_BG: u32 = 0x2a1719;
const RED_BORDER: u32 = 0x5a2a2e;
const YELLOW: u32 = 0xf5c26b;

#[cfg(target_os = "macos")]
const SANS_FONT: &str = "Helvetica Neue";
#[cfg(target_os = "windows")]
const SANS_FONT: &str = "Segoe UI";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const SANS_FONT: &str = "Noto Sans";

#[cfg(target_os = "macos")]
const MONO_FONT: &str = "Menlo";
#[cfg(target_os = "windows")]
const MONO_FONT: &str = "Consolas";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const MONO_FONT: &str = "Noto Sans Mono";

#[derive(Clone)]
enum TranscriptKind {
    User(String),
    Assistant(String),
    Reasoning(String),
    Tool {
        name: String,
        summary: String,
        output: Option<String>,
        is_error: bool,
    },
    Error(String),
    Info(String),
}

#[derive(Clone)]
struct TranscriptItem {
    id: u64,
    kind: TranscriptKind,
}

struct ForgeApp {
    config: Config,
    history: Vec<ChatMessage>,
    transcript: Vec<TranscriptItem>,
    next_item_id: u64,
    input: Entity<TextInput>,
    settings_open: bool,
    settings_error: Option<String>,
    base_url_input: Entity<TextInput>,
    api_key_input: Entity<TextInput>,
    model_input: Entity<TextInput>,
    workspace_input: Entity<TextInput>,
    is_running: bool,
    status: SharedString,
    cancel_flag: Arc<AtomicBool>,
    scroll: ScrollHandle,
    total_tokens: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
}

impl ForgeApp {
    fn new(cx: &mut Context<Self>) -> Self {
        let input = cx.new(|cx| {
            TextInput::new(
                cx,
                "Ask Forge to build, fix, or explain something…",
                "Composer",
            )
        });
        let base_url_input = cx.new(|cx| TextInput::new(cx, "https://api.openai.com/v1", "Field"));
        let api_key_input =
            cx.new(|cx| TextInput::new(cx, "sk-… (optional for local servers)", "Field"));
        let model_input = cx.new(|cx| TextInput::new(cx, "gpt-4o-mini", "Field"));
        let workspace_input = cx.new(|cx| TextInput::new(cx, "/path/to/workspace", "Field"));

        Self {
            config: Config::load(),
            history: Vec::new(),
            transcript: Vec::new(),
            next_item_id: 0,
            input,
            settings_open: false,
            settings_error: None,
            base_url_input,
            api_key_input,
            model_input,
            workspace_input,
            is_running: false,
            status: "Ready".into(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            scroll: ScrollHandle::new(),
            total_tokens: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
        }
    }

    fn push_item(&mut self, kind: TranscriptKind) -> u64 {
        self.next_item_id += 1;
        let id = self.next_item_id;
        self.transcript.push(TranscriptItem { id, kind });
        id
    }

    fn update_tool_item(&mut self, id: u64, output: String, is_error: bool) {
        if let Some(item) = self.transcript.iter_mut().rev().find(|item| item.id == id)
            && let TranscriptKind::Tool {
                output: slot,
                is_error: err,
                ..
            } = &mut item.kind
        {
            *slot = Some(output);
            *err = is_error;
        }
    }

    fn append_stream_text(&mut self, id: &mut Option<u64>, text: &str, reasoning: bool) {
        let item_id = match *id {
            Some(id) => id,
            None => {
                let kind = if reasoning {
                    TranscriptKind::Reasoning(String::new())
                } else {
                    TranscriptKind::Assistant(String::new())
                };
                let new_id = self.push_item(kind);
                *id = Some(new_id);
                new_id
            }
        };
        if let Some(item) = self.transcript.iter_mut().find(|item| item.id == item_id) {
            match (&mut item.kind, reasoning) {
                (TranscriptKind::Reasoning(slot), true) => slot.push_str(text),
                (TranscriptKind::Assistant(slot), false) => slot.push_str(text),
                _ => {}
            }
        }
    }

    fn set_stream_text(&mut self, id: u64, text: String, reasoning: bool) {
        if let Some(item) = self.transcript.iter_mut().find(|item| item.id == id) {
            match (&mut item.kind, reasoning) {
                (TranscriptKind::Reasoning(slot), true) => *slot = text,
                (TranscriptKind::Assistant(slot), false) => *slot = text,
                _ => {}
            }
        }
    }

    fn add_usage(&mut self, usage: &Usage) {
        self.prompt_tokens += usage.prompt_tokens;
        self.completion_tokens += usage.completion_tokens;
        if usage.total_tokens > 0 {
            self.total_tokens += usage.total_tokens;
        } else {
            self.total_tokens += usage.prompt_tokens + usage.completion_tokens;
        }
    }

    fn focus_composer(&self, window: &mut Window, cx: &mut Context<Self>) {
        let handle = self.input.focus_handle(cx);
        window.focus(&handle, cx);
    }

    fn fill_prompt(&mut self, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_running {
            return;
        }
        self.input
            .update(cx, |input, cx| input.set_value(text, window, cx));
        self.focus_composer(window, cx);
        cx.notify();
    }

    fn submit_message(&mut self, _: &SubmitMessage, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_running || self.settings_open {
            return;
        }
        let text = self.input.read(cx).value().trim().to_string();
        if text.is_empty() {
            return;
        }
        self.input.update(cx, |input, cx| input.reset(window, cx));
        self.push_item(TranscriptKind::User(text.clone()));
        self.history.push(ChatMessage::user(text));
        self.focus_composer(window, cx);
        self.start_agent(cx);
    }

    fn send_from_button(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.submit_message(&SubmitMessage, window, cx);
    }

    fn start_agent(&mut self, cx: &mut Context<Self>) {
        self.is_running = true;
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        self.status = "Thinking…".into();
        self.scroll.scroll_to_bottom();
        cx.notify();

        let config = self.config.clone();
        let history = self.history.clone();
        let cancel = self.cancel_flag.clone();
        cx.spawn(async move |this, cx| {
            run_agent_loop(this, cx, config, history, cancel).await;
        })
        .detach();
    }

    fn dismiss(&mut self, _: &Dismiss, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings_open {
            self.close_settings(window, cx);
        } else if self.is_running {
            self.cancel_run(cx);
        }
    }

    fn cancel_run(&mut self, cx: &mut Context<Self>) {
        if self.is_running {
            self.cancel_flag.store(true, Ordering::SeqCst);
            self.is_running = false;
            self.status = "Stopped".into();
            for item in &mut self.transcript {
                if let TranscriptKind::Tool {
                    output, is_error, ..
                } = &mut item.kind
                    && output.is_none()
                {
                    *output = Some("Canceled by user.".into());
                    *is_error = true;
                }
            }
            self.push_item(TranscriptKind::Info("Stopped by user.".into()));
            self.scroll.scroll_to_bottom();
            cx.notify();
        }
    }

    fn new_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_running {
            self.cancel_flag.store(true, Ordering::SeqCst);
        }
        self.is_running = false;
        self.history.clear();
        self.transcript.clear();
        self.total_tokens = 0;
        self.prompt_tokens = 0;
        self.completion_tokens = 0;
        self.status = "Ready".into();
        self.input.update(cx, |input, cx| input.reset(window, cx));
        self.focus_composer(window, cx);
        self.scroll.scroll_to_bottom();
        cx.notify();
    }

    fn open_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_running {
            return;
        }
        let config = self.config.clone();
        self.base_url_input
            .update(cx, |input, cx| input.set_value(config.base_url, window, cx));
        self.api_key_input
            .update(cx, |input, cx| input.set_value(config.api_key, window, cx));
        self.model_input
            .update(cx, |input, cx| input.set_value(config.model, window, cx));
        self.workspace_input.update(cx, |input, cx| {
            input.set_value(config.workspace, window, cx)
        });
        self.settings_open = true;
        self.settings_error = None;
        let handle = self.base_url_input.focus_handle(cx);
        window.focus(&handle, cx);
        cx.notify();
    }

    fn close_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.settings_open = false;
        self.settings_error = None;
        self.focus_composer(window, cx);
        cx.notify();
    }

    fn save_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let mut next = self.config.clone();
        next.base_url = self.base_url_input.read(cx).value();
        next.api_key = self.api_key_input.read(cx).value();
        next.model = self.model_input.read(cx).value();
        next.workspace = self.workspace_input.read(cx).value();
        next.max_tool_iterations = self.config.max_tool_iterations.max(1);
        next.command_timeout_secs = self.config.command_timeout_secs.max(1);

        if let Err(error) = next.validate() {
            self.settings_error = Some(format!("{error:#}"));
            cx.notify();
            return;
        }
        if let Err(error) = next.save() {
            self.settings_error = Some(format!("Could not save settings: {error:#}"));
            cx.notify();
            return;
        }
        let workspace_changed = self.config.workspace != next.workspace;
        self.config = next;
        if workspace_changed {
            self.history.clear();
            self.transcript.clear();
            self.total_tokens = 0;
            self.prompt_tokens = 0;
            self.completion_tokens = 0;
            self.status = "Ready".into();
            self.scroll.scroll_to_bottom();
        }
        self.settings_open = false;
        self.settings_error = None;
        self.focus_composer(window, cx);
        cx.notify();
    }

    fn render_header(&self, cx: &mut Context<Self>) -> AnyElement {
        let workspace = self.config.workspace.clone();
        let model = self.config.model.clone();
        let dot_color = if self.is_running { YELLOW } else { GREEN };
        let token_label = if self.total_tokens > 0 {
            format!("{} tok", format_count(self.total_tokens))
        } else {
            String::new()
        };

        div()
            .flex()
            .flex_shrink_0()
            .items_center()
            .justify_between()
            .h(px(58.))
            .px(px(20.))
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(32.))
                            .rounded_md()
                            .bg(rgb(ACCENT))
                            .text_color(rgb(0x0b1220))
                            .text_base()
                            .font_weight(FontWeight::BOLD)
                            .child("F"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT))
                                    .child("Forge"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(MUTED))
                                    .child("OpenAI-compatible coding agent"),
                            ),
                    )
                    .child(
                        div()
                            .ml_2()
                            .flex()
                            .items_center()
                            .gap_2()
                            .px_2()
                            .py(px(3.))
                            .rounded_full()
                            .bg(rgb(PANEL_ALT))
                            .child(div().size(px(7.)).rounded_full().bg(rgb(dot_color)))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(MUTED))
                                    .child(self.status.clone()),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .max_w(px(300.))
                            .truncate()
                            .text_xs()
                            .text_color(rgb(FAINT))
                            .child(workspace),
                    )
                    .when(!token_label.is_empty(), |el| {
                        el.child(pill(token_label, FAINT))
                    })
                    .child(pill(model, ACCENT))
                    .child(
                        header_button("settings-button", "Settings")
                            .when(self.is_running, |el| el.opacity(0.45))
                            .on_click(
                                cx.listener(|this, _, window, cx| this.open_settings(window, cx)),
                            ),
                    )
                    .child(
                        header_button("new-chat-button", "New chat")
                            .on_click(cx.listener(|this, _, window, cx| this.new_chat(window, cx))),
                    ),
            )
            .into_any_element()
    }

    fn render_welcome(&self, cx: &mut Context<Self>) -> AnyElement {
        let suggestions = [
            (
                "Inspect the project",
                "Give me an overview of this project and how it is structured.",
            ),
            (
                "Run the tests",
                "Find and run the test suite. Fix any failures you find.",
            ),
            ("Write docs", "Add a clear README.md for this project."),
        ];

        div()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_6()
            .py(px(64.))
            .w_full()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_3xl()
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(TEXT))
                            .child("Forge"),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(MUTED))
                            .child("An autonomous coding agent for your local workspace"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .flex_wrap()
                    .justify_center()
                    .child(pill(self.config.model.clone(), ACCENT))
                    .child(pill("read • write • edit • search • shell", FAINT)),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .w_full()
                    .max_w(px(640.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(FAINT))
                            .child("Try one of these"),
                    )
                    .children(suggestions.into_iter().map(|(title, prompt)| {
                        div()
                            .id(SharedString::from(format!("suggestion-{title}")))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_4()
                            .w_full()
                            .px(px(14.))
                            .py(px(10.))
                            .rounded_lg()
                            .bg(rgb(PANEL))
                            .border_1()
                            .border_color(rgb(BORDER_SOFT))
                            .cursor_pointer()
                            .hover(|style| style.bg(rgb(PANEL_ALT)).border_color(rgb(BORDER)))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(TEXT))
                                            .child(title),
                                    )
                                    .child(div().text_xs().text_color(rgb(MUTED)).child(prompt)),
                            )
                            .child(div().text_sm().text_color(rgb(FAINT)).child("→"))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.fill_prompt(prompt, window, cx)
                            }))
                    })),
            )
            .into_any_element()
    }

    fn render_composer(&self, cx: &mut Context<Self>) -> AnyElement {
        let has_text = !self.input.read(cx).value().trim().is_empty();
        let footer_right = if self.is_running {
            format!("{} · {} tok", self.status, format_count(self.total_tokens))
        } else if self.total_tokens > 0 {
            format!(
                "{} sent · {} received · {} total",
                format_count(self.prompt_tokens),
                format_count(self.completion_tokens),
                format_count(self.total_tokens)
            )
        } else {
            format!("{} · ready", self.config.model)
        };

        div()
            .flex_shrink_0()
            .w_full()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .px(px(24.))
            .py(px(14.))
            .child(
                div()
                    .w_full()
                    .max_w(px(980.))
                    .mx_auto()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .flex_1()
                                    .h(px(46.))
                                    .px(px(14.))
                                    .bg(rgb(INPUT_BG))
                                    .border_1()
                                    .border_color(rgb(if self.is_running {
                                        BORDER_SOFT
                                    } else {
                                        BORDER
                                    }))
                                    .rounded_lg()
                                    .overflow_hidden()
                                    .child(self.input.clone()),
                            )
                            .when(self.is_running, |el| {
                                el.child(
                                    action_button("stop-button", "Stop", RED_BG, RED, RED_BORDER)
                                        .on_click(
                                            cx.listener(|this, _, _window, cx| this.cancel_run(cx)),
                                        ),
                                )
                            })
                            .when(!self.is_running, |el| {
                                el.child(
                                    action_button(
                                        "send-button",
                                        "Send",
                                        if has_text { ACCENT } else { ACCENT_DARK },
                                        if has_text { 0x0b1220 } else { 0xb8c4d9 },
                                        if has_text { ACCENT } else { ACCENT_DARK },
                                    )
                                    .on_click(cx.listener(
                                        |this, _, window, cx| this.send_from_button(window, cx),
                                    )),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_3()
                            .text_xs()
                            .text_color(rgb(FAINT))
                            .child(div().truncate().child(
                                "Enter to send · tools operate inside the configured workspace",
                            ))
                            .child(div().flex_shrink_0().child(footer_right)),
                    ),
            )
            .into_any_element()
    }

    fn render_settings(&self, cx: &mut Context<Self>) -> AnyElement {
        let saved_path = config::config_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "~/.config/forge/config.json".into());

        div()
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x0507_0ab8))
            .occlude()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_4()
                    .w(px(640.))
                    .p_6()
                    .rounded_xl()
                    .bg(rgb(PANEL))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .shadow_lg()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("Settings"),
                                    )
                                    .child(div().text_xs().text_color(rgb(MUTED)).child(
                                        "Uses the OpenAI Chat Completions tool-calling format",
                                    )),
                            )
                            .child(header_button("settings-close-x", "✕").on_click(
                                cx.listener(|this, _, window, cx| this.close_settings(window, cx)),
                            )),
                    )
                    .child(settings_field("API base URL", &self.base_url_input))
                    .child(settings_field("API key", &self.api_key_input))
                    .child(
                        div()
                            .flex()
                            .gap_3()
                            .child(
                                div()
                                    .flex_1()
                                    .child(settings_field("Model", &self.model_input)),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .child(settings_field("Workspace", &self.workspace_input)),
                            ),
                    )
                    .when_some(self.settings_error.clone(), |el, error| {
                        el.child(
                            div()
                                .w_full()
                                .px(px(12.))
                                .py(px(9.))
                                .rounded_md()
                                .bg(rgb(RED_BG))
                                .border_1()
                                .border_color(rgb(RED_BORDER))
                                .text_sm()
                                .text_color(rgb(RED))
                                .child(error),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_4()
                            .child(
                                div()
                                    .flex_1()
                                    .truncate()
                                    .text_xs()
                                    .text_color(rgb(FAINT))
                                    .child(format!("Saved to {saved_path}")),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_shrink_0()
                                    .items_center()
                                    .gap_2()
                                    .child(header_button("settings-cancel", "Cancel").on_click(
                                        cx.listener(|this, _, window, cx| {
                                            this.close_settings(window, cx)
                                        }),
                                    ))
                                    .child(
                                        action_button(
                                            "settings-save",
                                            "Save",
                                            ACCENT,
                                            0x0b1220,
                                            ACCENT,
                                        )
                                        .on_click(
                                            cx.listener(|this, _, window, cx| {
                                                this.save_settings(window, cx)
                                            }),
                                        ),
                                    ),
                            ),
                    ),
            )
            .into_any_element()
    }
}

impl Render for ForgeApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let items: Vec<AnyElement> = if self.transcript.is_empty() {
            vec![self.render_welcome(cx)]
        } else {
            self.transcript
                .iter()
                .map(|item| render_transcript_item(item, cx))
                .collect()
        };

        let mut root = div()
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .font_family(SANS_FONT)
            .on_action(cx.listener(Self::submit_message))
            .on_action(cx.listener(Self::dismiss))
            .on_action(cx.listener(|_, _: &QuitApp, _window, cx| cx.quit()))
            .child(self.render_header(cx))
            .child(
                div()
                    .id("transcript")
                    .flex_1()
                    .w_full()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll)
                    .child(
                        div()
                            .w_full()
                            .max_w(px(980.))
                            .mx_auto()
                            .flex()
                            .flex_col()
                            .gap_4()
                            .px(px(24.))
                            .py(px(24.))
                            .children(items),
                    ),
            )
            .child(self.render_composer(cx));

        if self.settings_open {
            root = root.child(self.render_settings(cx));
        }
        root
    }
}

enum StreamMessage {
    Delta(StreamDelta),
    Done(anyhow::Result<ChatCompletionResult>),
}

async fn run_agent_loop(
    this: WeakEntity<ForgeApp>,
    cx: &mut AsyncApp,
    config: Config,
    history: Vec<ChatMessage>,
    cancel: Arc<AtomicBool>,
) {
    let mut messages = Vec::with_capacity(history.len() + 3);
    messages.push(ChatMessage::system(system_prompt(&config)));
    messages.extend(history);

    let client = OpenAiClient::new(config.base_url.clone(), config.api_key.clone());
    let tool_defs = tool_definitions();
    let workspace = PathBuf::from(&config.workspace);
    let mut turn = 0usize;

    loop {
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        turn += 1;
        if turn > config.max_tool_iterations {
            let limit = config.max_tool_iterations;
            let _ = this.update(cx, |app, cx| {
                app.is_running = false;
                app.status = "Stopped".into();
                app.push_item(TranscriptKind::Error(format!(
                    "Stopped after reaching the {limit}-turn limit. Send another message to continue."
                )));
                app.scroll.scroll_to_bottom();
                cx.notify();
            });
            return;
        }

        let _ = this.update(cx, |app, cx| {
            app.status = "Thinking…".into();
            cx.notify();
        });

        let model = config.model.clone();
        let req_messages = messages.clone();
        let req_tools = tool_defs.clone();
        let req_client = client.clone();
        let cancel_request = cancel.clone();
        let (stream_tx, stream_rx) = mpsc::channel::<StreamMessage>();
        std::thread::spawn(move || {
            let result =
                req_client.chat_completion_stream(&model, &req_messages, &req_tools, |delta| {
                    if cancel_request.load(Ordering::SeqCst) {
                        return false;
                    }
                    stream_tx.send(StreamMessage::Delta(delta)).is_ok()
                });
            let _ = stream_tx.send(StreamMessage::Done(result));
        });

        let mut streamed_reasoning_id = None;
        let mut streamed_content_id = None;
        let result = loop {
            if cancel.load(Ordering::SeqCst) {
                return;
            }
            let mut pending_reasoning = String::new();
            let mut pending_content = String::new();
            let mut finished: Option<anyhow::Result<ChatCompletionResult>> = None;
            loop {
                match stream_rx.try_recv() {
                    Ok(StreamMessage::Delta(delta)) => {
                        if let Some(reasoning) = delta.reasoning_content
                            && !reasoning.is_empty()
                        {
                            pending_reasoning.push_str(&reasoning);
                        }
                        if let Some(content) = delta.content
                            && !content.is_empty()
                        {
                            pending_content.push_str(&content);
                        }
                    }
                    Ok(StreamMessage::Done(result)) => {
                        finished = Some(result);
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        finished = Some(Err(anyhow::anyhow!(
                            "Streaming response ended unexpectedly"
                        )));
                        break;
                    }
                }
            }
            if !pending_reasoning.is_empty() || !pending_content.is_empty() {
                let _ = this.update(cx, |app, cx| {
                    if !pending_reasoning.is_empty() {
                        app.append_stream_text(
                            &mut streamed_reasoning_id,
                            &pending_reasoning,
                            true,
                        );
                    }
                    if !pending_content.is_empty() {
                        app.append_stream_text(&mut streamed_content_id, &pending_content, false);
                    }
                    app.status = "Streaming…".into();
                    app.scroll.scroll_to_bottom();
                    cx.notify();
                });
            }
            if let Some(result) = finished {
                break result;
            }
            cx.background_executor()
                .timer(Duration::from_millis(20))
                .await;
        };

        if cancel.load(Ordering::SeqCst) {
            return;
        }

        let completion = match result {
            Ok(completion) => completion,
            Err(error) => {
                let message = format!("{error:#}");
                let _ = this.update(cx, |app, cx| {
                    app.is_running = false;
                    app.status = "Error".into();
                    app.push_item(TranscriptKind::Error(message));
                    app.scroll.scroll_to_bottom();
                    cx.notify();
                });
                return;
            }
        };

        if let Some(usage) = completion.usage.clone() {
            let _ = this.update(cx, |app, cx| {
                app.add_usage(&usage);
                cx.notify();
            });
        }

        let assistant_content = completion.content;
        let reasoning_content = completion.reasoning_content;
        let tool_calls = completion.tool_calls;
        messages.push(ChatMessage::assistant(
            assistant_content.clone(),
            reasoning_content.clone(),
            tool_calls.clone(),
        ));
        let history_snapshot = messages[1..].to_vec();
        let ui_content = assistant_content.clone();
        let ui_reasoning = reasoning_content;
        let ui_calls = tool_calls.clone();

        let tool_item_ids = this
            .update(cx, |app, cx| {
                app.history = history_snapshot;
                let mut ids = Vec::new();
                if let Some(reasoning) = ui_reasoning {
                    if let Some(id) = streamed_reasoning_id {
                        app.set_stream_text(id, reasoning, true);
                    } else {
                        app.push_item(TranscriptKind::Reasoning(reasoning));
                    }
                }
                if let Some(content) = ui_content {
                    if let Some(id) = streamed_content_id {
                        app.set_stream_text(id, content, false);
                    } else {
                        app.push_item(TranscriptKind::Assistant(content));
                    }
                }
                for call in &ui_calls {
                    let summary = tool_summary(&call.function.name, &call.function.arguments);
                    let id = app.push_item(TranscriptKind::Tool {
                        name: call.function.name.clone(),
                        summary,
                        output: None,
                        is_error: false,
                    });
                    ids.push(id);
                }
                app.scroll.scroll_to_bottom();
                cx.notify();
                ids
            })
            .unwrap_or_default();

        if tool_calls.is_empty() {
            let finish_reason = completion.finish_reason;
            let _ = this.update(cx, |app, cx| {
                app.is_running = false;
                app.status = "Ready".into();
                if finish_reason.as_deref() == Some("length") {
                    app.push_item(TranscriptKind::Info(
                        "The model stopped because it reached its output token limit.".into(),
                    ));
                }
                app.scroll.scroll_to_bottom();
                cx.notify();
            });
            return;
        }

        for (call, item_id) in tool_calls.into_iter().zip(tool_item_ids) {
            if cancel.load(Ordering::SeqCst) {
                return;
            }
            let name = call.function.name.clone();
            let status_name = name.clone();
            let _ = this.update(cx, |app, cx| {
                app.status = format!("Running {status_name}…").into();
                cx.notify();
            });

            let workspace = workspace.clone();
            let arguments = call.function.arguments.clone();
            let timeout_secs = config.command_timeout_secs;
            let cancel_tool = cancel.clone();
            let outcome: ToolOutcome = cx
                .background_spawn(async move {
                    tools::execute_tool(&workspace, &name, &arguments, timeout_secs, &cancel_tool)
                })
                .await;

            if cancel.load(Ordering::SeqCst) {
                return;
            }

            messages.push(ChatMessage::tool(call.id.clone(), outcome.content.clone()));
            let history_snapshot = messages[1..].to_vec();
            let output = outcome.content;
            let is_error = outcome.is_error;
            let _ = this.update(cx, |app, cx| {
                app.history = history_snapshot;
                app.update_tool_item(item_id, output, is_error);
                app.scroll.scroll_to_bottom();
                cx.notify();
            });
        }
    }
}

fn system_prompt(config: &Config) -> String {
    format!(
        r#"You are Forge, an autonomous coding agent working inside the user's local workspace.

Workspace root: {workspace}
Operating system: {os}

You have tools to list files, search files, read files, write files, edit files, and run shell commands. All file paths are resolved relative to the workspace root. Use the tools to inspect the real code instead of guessing.

How to work:
- For requests about a codebase, inspect the workspace first with list_files, search_files, and read_file before making changes.
- Use edit_file for focused edits to existing files (include enough context for a unique match) and write_file for new files or full rewrites.
- Use run_command for builds, tests, formatters, linters, git inspection, and other project tooling. Prefer non-interactive commands and pass cwd when you need a subdirectory.
- After changing code, verify your work by running the relevant build, tests, or checks when possible.
- Continue using tools until the task is complete. If something is ambiguous, make a reasonable assumption and state it.
- Never claim that a command or test succeeded unless the tool output confirms it.
- Keep the final response concise: summarize what changed, where, and how you verified it.

The shell has access to the machine, so be careful and stay focused on the workspace unless the user explicitly asks otherwise."#,
        workspace = config.workspace,
        os = std::env::consts::OS,
    )
}

fn render_transcript_item(item: &TranscriptItem, cx: &mut Context<ForgeApp>) -> AnyElement {
    match &item.kind {
        TranscriptKind::User(text) => div()
            .flex()
            .flex_col()
            .items_end()
            .gap_2()
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(copy_button(
                        format!("copy-user-{}", item.id),
                        text.clone(),
                        cx,
                    ))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(FAINT))
                            .child("You"),
                    ),
            )
            .child(
                div()
                    .max_w(px(780.))
                    .px(px(14.))
                    .py(px(10.))
                    .rounded_lg()
                    .bg(rgb(USER_BG))
                    .border_1()
                    .border_color(rgb(USER_BORDER))
                    .line_height(px(22.))
                    .child(text.clone()),
            )
            .into_any_element(),
        TranscriptKind::Assistant(text) => div()
            .flex()
            .flex_col()
            .gap_2()
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(div().size(px(7.)).rounded_full().bg(rgb(ACCENT)))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(MUTED))
                                    .child("Forge"),
                            ),
                    )
                    .child(copy_button(
                        format!("copy-assistant-{}", item.id),
                        text.clone(),
                        cx,
                    )),
            )
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .line_height(px(22.))
                    .text_color(rgb(TEXT))
                    .children(render_rich_text(text, item.id, cx)),
            )
            .into_any_element(),
        TranscriptKind::Reasoning(text) => div()
            .w_full()
            .flex()
            .flex_col()
            .gap_2()
            .rounded_lg()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER_SOFT))
            .px(px(12.))
            .py(px(10.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(FAINT))
                            .child("Thinking"),
                    )
                    .child(copy_button(
                        format!("copy-thinking-{}", item.id),
                        text.clone(),
                        cx,
                    )),
            )
            .child(
                div()
                    .w_full()
                    .text_sm()
                    .line_height(px(20.))
                    .text_color(rgb(MUTED))
                    .child(text.clone()),
            )
            .into_any_element(),
        TranscriptKind::Tool {
            name,
            summary,
            output,
            is_error,
        } => {
            let status_color = match (output.is_none(), *is_error) {
                (true, _) => YELLOW,
                (false, true) => RED,
                (false, false) => GREEN,
            };
            let status_text = match (output.is_none(), *is_error) {
                (true, _) => "running…",
                (false, true) => "error",
                (false, false) => "done",
            };
            let name_color = if *is_error { RED } else { ACCENT };
            let copy_tool = output
                .as_ref()
                .map(|text| copy_button(format!("copy-tool-{}", item.id), text.clone(), cx));
            let preview = output.as_ref().map(|text| {
                let trimmed = text.trim_end();
                let body = if trimmed.chars().count() > 2400 {
                    format!(
                        "{}\n… (output truncated in view)",
                        trimmed.chars().take(2400).collect::<String>()
                    )
                } else {
                    trimmed.to_string()
                };
                div()
                    .border_t_1()
                    .border_color(rgb(BORDER_SOFT))
                    .px(px(12.))
                    .py(px(10.))
                    .font_family(MONO_FONT)
                    .text_xs()
                    .line_height(px(18.))
                    .text_color(rgb(if *is_error { 0xfca5a5 } else { CODE_FG }))
                    .child(body)
            });

            div()
                .w_full()
                .flex()
                .flex_col()
                .rounded_lg()
                .bg(rgb(PANEL))
                .border_1()
                .border_color(rgb(if *is_error { RED_BORDER } else { BORDER_SOFT }))
                .overflow_hidden()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_3()
                        .px(px(12.))
                        .py(px(8.))
                        .bg(rgb(PANEL_ALT))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .min_w_0()
                                .flex_1()
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .font_family(MONO_FONT)
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(name_color))
                                        .child(name.clone()),
                                )
                                .child(
                                    div()
                                        .truncate()
                                        .text_xs()
                                        .text_color(rgb(MUTED))
                                        .child(summary.clone()),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_shrink_0()
                                .items_center()
                                .gap_2()
                                .when_some(copy_tool, |el, button| el.child(button))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(status_color))
                                        .child(status_text),
                                ),
                        ),
                )
                .when_some(preview, |el, preview| el.child(preview))
                .into_any_element()
        }
        TranscriptKind::Error(text) => div()
            .w_full()
            .flex()
            .items_start()
            .gap_2()
            .px(px(14.))
            .py(px(10.))
            .rounded_lg()
            .bg(rgb(RED_BG))
            .border_1()
            .border_color(rgb(RED_BORDER))
            .text_sm()
            .line_height(px(21.))
            .text_color(rgb(0xfecaca))
            .child(
                div()
                    .flex_shrink_0()
                    .font_weight(FontWeight::BOLD)
                    .child("!"),
            )
            .child(div().flex_1().min_w_0().child(text.clone()))
            .child(copy_button(
                format!("copy-error-{}", item.id),
                text.clone(),
                cx,
            ))
            .into_any_element(),
        TranscriptKind::Info(text) => div()
            .flex()
            .justify_center()
            .w_full()
            .child(
                div()
                    .px(px(10.))
                    .py(px(4.))
                    .rounded_full()
                    .bg(rgb(PANEL_ALT))
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(text.clone()),
            )
            .into_any_element(),
    }
}

fn render_rich_text(text: &str, item_id: u64, cx: &mut Context<ForgeApp>) -> Vec<AnyElement> {
    let mut blocks = Vec::new();
    let mut buffer = String::new();
    let mut in_code = false;
    let mut lang = String::new();
    let mut code_index = 0usize;

    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if in_code {
                code_index += 1;
                blocks.push(render_code_block(
                    &buffer,
                    &lang,
                    format!("copy-code-{item_id}-{code_index}"),
                    cx,
                ));
                buffer.clear();
                lang.clear();
                in_code = false;
            } else {
                if !buffer.trim().is_empty() {
                    blocks.push(render_text_block(&buffer));
                }
                buffer.clear();
                lang = rest.trim().to_string();
                in_code = true;
            }
        } else {
            buffer.push_str(line);
            buffer.push('\n');
        }
    }
    if in_code {
        code_index += 1;
        blocks.push(render_code_block(
            &buffer,
            &lang,
            format!("copy-code-{item_id}-{code_index}"),
            cx,
        ));
    } else if !buffer.trim().is_empty() {
        blocks.push(render_text_block(&buffer));
    }
    if blocks.is_empty() && !text.trim().is_empty() {
        blocks.push(render_text_block(text));
    }
    blocks
}

fn render_text_block(text: &str) -> AnyElement {
    div()
        .w_full()
        .child(text.trim_end().to_string())
        .into_any_element()
}

fn render_code_block(
    code: &str,
    lang: &str,
    copy_id: String,
    cx: &mut Context<ForgeApp>,
) -> AnyElement {
    let code = code.trim_end_matches('\n');
    div()
        .w_full()
        .flex()
        .flex_col()
        .rounded_md()
        .bg(rgb(CODE_BG))
        .border_1()
        .border_color(rgb(BORDER_SOFT))
        .overflow_hidden()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .px(px(12.))
                .py(px(5.))
                .border_b_1()
                .border_color(rgb(BORDER_SOFT))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .when(!lang.is_empty(), |el| el.child(lang.to_string())),
                )
                .child(copy_button(copy_id, code.to_string(), cx)),
        )
        .child(
            div()
                .p(px(12.))
                .font_family(MONO_FONT)
                .text_sm()
                .line_height(px(20.))
                .text_color(rgb(CODE_FG))
                .child(code.to_string()),
        )
        .into_any_element()
}

fn copy_button(
    id: impl Into<gpui::ElementId>,
    text: String,
    cx: &mut Context<ForgeApp>,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .flex_shrink_0()
        .px(px(8.))
        .py(px(3.))
        .rounded_md()
        .bg(rgb(PANEL_ALT))
        .border_1()
        .border_color(rgb(BORDER_SOFT))
        .text_xs()
        .text_color(rgb(MUTED))
        .cursor_pointer()
        .hover(|style| style.bg(rgb(BORDER)).text_color(rgb(TEXT)))
        .active(|style| style.opacity(0.75))
        .child("Copy")
        .on_click(cx.listener(move |_this, _event, _window, cx| {
            cx.write_to_clipboard(ClipboardItem::new_string(text.clone()));
        }))
}

fn header_button(id: &'static str, label: impl Into<SharedString>) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .justify_center()
        .h(px(32.))
        .px(px(12.))
        .rounded_md()
        .bg(rgb(PANEL_ALT))
        .border_1()
        .border_color(rgb(BORDER))
        .text_sm()
        .text_color(rgb(TEXT))
        .cursor_pointer()
        .hover(|style| style.bg(rgb(BORDER)).border_color(rgb(0x3a455a)))
        .active(|style| style.opacity(0.8))
        .child(label.into())
}

fn action_button(
    id: &'static str,
    label: &'static str,
    bg: u32,
    fg: u32,
    border: u32,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .flex()
        .flex_shrink_0()
        .items_center()
        .justify_center()
        .h(px(46.))
        .px(px(20.))
        .rounded_lg()
        .bg(rgb(bg))
        .border_1()
        .border_color(rgb(border))
        .text_sm()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(fg))
        .cursor_pointer()
        .hover(|style| style.opacity(0.9))
        .active(|style| style.opacity(0.75))
        .child(label)
}

fn pill(label: impl Into<String>, color: u32) -> gpui::Div {
    div()
        .px_2()
        .py(px(3.))
        .rounded_full()
        .bg(rgb(PANEL_ALT))
        .border_1()
        .border_color(rgb(BORDER_SOFT))
        .text_xs()
        .text_color(rgb(color))
        .child(label.into())
}

fn settings_field(label: &'static str, input: &Entity<TextInput>) -> gpui::Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .w_full()
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(rgb(MUTED))
                .child(label),
        )
        .child(
            div()
                .flex()
                .items_center()
                .w_full()
                .h(px(40.))
                .px(px(12.))
                .bg(rgb(INPUT_BG))
                .border_1()
                .border_color(rgb(BORDER))
                .rounded_md()
                .overflow_hidden()
                .child(input.clone()),
        )
}

fn format_count(value: u64) -> String {
    let text = value.to_string();
    let mut out = String::new();
    for (index, ch) in text.chars().rev().enumerate() {
        if index > 0 && index % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn main() {
    application().run(|cx: &mut App| {
        cx.bind_keys(text_input::input_key_bindings());
        cx.bind_keys([
            KeyBinding::new("enter", SubmitMessage, Some("Composer")),
            KeyBinding::new("escape", Dismiss, Some("Composer")),
            KeyBinding::new("escape", Dismiss, Some("Field")),
            KeyBinding::new("cmd-q", QuitApp, None),
            KeyBinding::new("ctrl-q", QuitApp, None),
        ]);
        cx.on_action(|_: &QuitApp, cx| cx.quit());

        let bounds = Bounds::centered(None, size(px(1120.), px(780.)), cx);
        let opening = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Forge — Coding Agent".into()),
                    ..Default::default()
                }),
                app_id: Some("forge".into()),
                ..Default::default()
            },
            |_window, cx| cx.new(ForgeApp::new),
        );
        cx.spawn(async move |cx| {
            let window = opening.await?;
            cx.update(|cx| {
                window.update(cx, |view, window, cx| {
                    view.focus_composer(window, cx);
                    cx.activate(true);
                    if let Ok(prompt) = std::env::var("FORGE_AUTO_PROMPT")
                        && !prompt.trim().is_empty()
                    {
                        view.fill_prompt(&prompt, window, cx);
                        view.submit_message(&SubmitMessage, window, cx);
                    }
                })?;
                anyhow::Ok(())
            })
        })
        .detach_and_log_err(cx);
    });
}
