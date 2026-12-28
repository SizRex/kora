//! Stage 5 collaborative inference and verified, assistant-only SFT targets.
//!
//! One plan, then alternating solver attempts with an advisory review between
//! attempts. Only the external scorer can certify an answer. The board is an
//! audit log, never the training transcript.

use std::fmt::Write as _;
use std::io;

use burn::tensor::Device;

use crate::config::{AmpPrecision, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::generate::{self, BpeTokenizer, CONTROLS, GenerateConfig, Sampler};
use crate::kv_cache::KoraKvCache;
use crate::layers::RopeTable;
use crate::model::KoraModel;
use crate::posttrain_cli::RewardFn;
use crate::server::ChatMessage;
use crate::tool_calling::{
    ParsedToolCall, format_tool_response_message, parse_assistant_tool_calls,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwarmRole {
    Planner,
    SolverA,
    SolverB,
    Verifier,
    Custom(String),
}

const ROLES: [SwarmRole; 4] = [
    SwarmRole::Planner,
    SwarmRole::SolverA,
    SwarmRole::SolverB,
    SwarmRole::Verifier,
];

impl SwarmRole {
    fn name(&self) -> &str {
        match self {
            Self::Planner => "planner",
            Self::SolverA => "solver_a",
            Self::SolverB => "solver_b",
            Self::Verifier => "verifier",
            Self::Custom(name) => name,
        }
    }

    fn instruction(&self) -> &str {
        match self {
            Self::Planner => "Plan a short solution. Do not give the final answer.",
            Self::SolverA => "Solve the task carefully. Give a clear final answer.",
            Self::SolverB => "Check the work independently. Give a clear final answer.",
            Self::Verifier => "Critique the latest solution. Suggest a specific correction.",
            Self::Custom(name) => name,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SwarmConfig {
    /// Solver attempts, excluding the initial plan and intervening reviews.
    pub max_turns: usize,
    /// Shared by all continuations of a turn, including after tool results.
    pub max_tokens_per_turn: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    /// Number of distinct solvers whose latest verified answers must agree.
    pub min_consensus: usize,
}

impl Default for SwarmConfig {
    fn default() -> Self {
        Self {
            max_turns: 4,
            max_tokens_per_turn: 512,
            temperature: 0.7,
            top_p: 0.95,
            seed: 4829,
            min_consensus: 2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BoardMessage {
    pub task_id: String,
    pub turn: usize,
    pub agent_id: String,
    pub role: SwarmRole,
    pub parent_turn: Option<usize>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub verified_answer: Option<String>,
}

#[derive(Default, Debug)]
pub struct MessageBoard {
    messages: Vec<BoardMessage>,
}

fn has_control(text: &str) -> bool {
    CONTROLS[..6].iter().any(|marker| text.contains(marker))
}

impl MessageBoard {
    pub fn messages(&self) -> &[BoardMessage] {
        &self.messages
    }

    /// Turns are zero-based log positions. A board belongs to exactly one task.
    pub fn append(&mut self, message: BoardMessage) -> Result<(), String> {
        if message.turn != self.messages.len()
            || message
                .parent_turn
                .is_some_and(|parent| parent >= message.turn)
            || self
                .messages
                .first()
                .is_some_and(|first| first.task_id != message.task_id)
        {
            return Err("invalid board turn, parent or task".into());
        }
        self.messages.push(message);
        Ok(())
    }

    /// Keep the task intact. Budget peer notes in UTF-8 bytes (an upper
    /// bound for byte BPE) and retain only the latest distinct visible text.
    pub fn render_for_agent(&self, role: SwarmRole, prompt: &str) -> String {
        let mut text = format!(
            "<|bos|><|system|>{}<|end|><|user|>{prompt}",
            role.instruction()
        );
        let mut room = 3072usize.saturating_sub(text.len()).min(1600);
        let mut notes = Vec::new();
        for msg in self.messages.iter().rev() {
            if room < 32 || notes.len() == 6 {
                break;
            }
            if msg.role == role || !msg.tool_calls.is_empty() {
                continue;
            }
            let visible = parse_assistant_tool_calls(&msg.content).visible_text;
            let body = visible.trim();
            if body.is_empty() || has_control(body) {
                continue;
            }
            let name = msg.role.name();
            if name.len() > 32 || has_control(name) {
                continue;
            }
            let excerpt = &body[..body.floor_char_boundary(480)];
            if excerpt.is_empty() || notes.iter().any(|(_, seen)| seen == excerpt) {
                continue;
            }
            let limit = room.saturating_sub(name.len() + 4);
            let note = &excerpt[..excerpt.floor_char_boundary(limit)];
            if !note.is_empty() {
                room -= name.len() + 4 + note.len();
                notes.push((name, note.to_owned()));
            }
        }
        for (name, note) in notes.into_iter().rev() {
            write!(text, "\n[{name}] {note}").unwrap();
        }
        text.push_str("<|end|><|assistant|>");
        text
    }
}

/// Indices 0..4 select planner, solver A, solver B and verifier, respectively.
pub trait SwarmAgentRunner {
    fn generate_turn(
        &mut self,
        agent_idx: usize,
        prompt_text: &str,
        max_tokens: usize,
        seed: u64,
    ) -> Result<(String, usize), String>;

    fn start_task(&mut self, _config: &SwarmConfig) {}

    /// Prompt tokens reused on the most recent call, not a cumulative count.
    fn reused_tokens(&self) -> usize {
        0
    }
}

/// A session owns four decoding histories but borrows a single set of weights.
pub struct KoraSwarmModelRunner<'a> {
    model: &'a KoraModel,
    loads: &'a KoraLoadStates,
    cfg: &'a KoraConfig,
    tokenizer: &'a BpeTokenizer,
    device: &'a Device,
    amp: AmpPrecision,
    rope: RopeTable,
    caches: [KoraKvCache; 4],
    sampling: GenerateConfig,
    reused: usize,
}

impl<'a> KoraSwarmModelRunner<'a> {
    pub fn new(
        model: &'a KoraModel,
        loads: &'a KoraLoadStates,
        cfg: &'a KoraConfig,
        tokenizer: &'a BpeTokenizer,
        device: &'a Device,
        amp: AmpPrecision,
    ) -> Result<Self, String> {
        if cfg.context == 0
            || model.vocab != cfg.vocab
            || model.layers.len() != cfg.layers
            || model.d_model != cfg.d
            || cfg.vocab != tokenizer.vocab_size()
            || cfg.bos_id != 0
            || CONTROLS
                .iter()
                .enumerate()
                .any(|(i, s)| tokenizer.special_id(s) != Some(i as u32))
        {
            return Err("swarm requires a nonempty context and matching Kora ChatML codec".into());
        }
        Ok(Self {
            model,
            loads,
            cfg,
            tokenizer,
            device,
            amp,
            rope: RopeTable::new(cfg),
            caches: std::array::from_fn(|_| KoraKvCache::new(cfg, device)),
            sampling: GenerateConfig {
                stop_ids: (0..=5).collect(),
                ..Default::default()
            },
            reused: 0,
        })
    }
}

impl SwarmAgentRunner for KoraSwarmModelRunner<'_> {
    fn start_task(&mut self, config: &SwarmConfig) {
        self.sampling.temperature = config.temperature;
        self.sampling.top_p = config.top_p;
        self.reused = 0;
        for cache in &mut self.caches {
            cache.reset();
        }
    }

    fn reused_tokens(&self) -> usize {
        self.reused
    }

    fn generate_turn(
        &mut self,
        agent_idx: usize,
        prompt_text: &str,
        max_tokens: usize,
        seed: u64,
    ) -> Result<(String, usize), String> {
        let cache = self
            .caches
            .get_mut(agent_idx)
            .ok_or("invalid swarm agent")?;
        let ids = self.tokenizer.try_encode(prompt_text)?;
        // Never evict the task or decode with a sliding window on each step.
        let room = self.cfg.context.min(4096).saturating_sub(ids.len().max(1));
        if room == 0 || max_tokens == 0 {
            return Err("no context left for swarm generation".into());
        }
        self.sampling.seed = seed;
        self.sampling.max_new_tokens = max_tokens.min(room);
        let output = generate::sample_tokens(
            self.cfg,
            &ids,
            &self.sampling,
            |prefix, step| {
                if step == 0 {
                    let (probs, copy, reused) = cache.prefill_or_continue(
                        self.model,
                        self.loads,
                        self.cfg,
                        &self.rope,
                        prefix,
                        self.amp,
                        self.device,
                    );
                    self.reused = reused;
                    (probs, copy)
                } else {
                    cache.decode_step(
                        self.model,
                        self.loads,
                        self.cfg,
                        &self.rope,
                        prefix[prefix.len() - 1],
                        self.amp,
                        self.device,
                    )
                }
            },
            |_, _| true,
        );
        let tokens = output.generated_ids;
        Ok((
            self.tokenizer.decode_preserving_think(&tokens),
            tokens.len(),
        ))
    }
}

/// Receives the raw candidate (including reasoning or terminal tool calls).
/// Return (passed, score, feedback). Feedback is for peers only.
pub type SwarmVerifier<'a> = dyn FnMut(&str) -> (bool, f32, String) + 'a;
pub type ToolDispatcher<'a> = dyn FnMut(&ParsedToolCall) -> Result<String, String> + 'a;

/// Adapt a Stage 4 scalar reward, validating the reference before inference.
/// Accepts both ToolCallReward and the public verify_math_answer function.
pub fn reward_verifier<'a>(
    reward: &'a dyn RewardFn,
    gold: &'a str,
) -> Result<impl FnMut(&str) -> (bool, f32, String) + 'a, String> {
    reward.validate_gold(gold)?;
    Ok(move |raw: &str| {
        let score = reward.reward(raw, gold);
        (score.is_finite() && score >= 1.0, score, String::new())
    })
}

struct Candidate {
    answer: String,
    messages: Vec<ChatMessage>,
}

pub struct SwarmSession<R> {
    pub runner: R,
    pub board: MessageBoard,
    pub total_tokens_generated: usize,
    pub kv_cache_reused_tokens: usize,
    pub turns_taken: usize,
    pub early_consensus: bool,
    pub trace: Option<SwarmTrace>,
    streams: [Sampler; 4],
    task_id: String,
}

impl<R: SwarmAgentRunner> SwarmSession<R> {
    fn message(&self, role: SwarmRole, content: String) -> BoardMessage {
        let turn = self.board.messages.len();
        BoardMessage {
            task_id: self.task_id.clone(),
            turn,
            agent_id: role.name().into(),
            role,
            parent_turn: turn.checked_sub(1),
            content,
            tool_calls: Vec::new(),
            verified_answer: None,
        }
    }

    fn generate(
        &mut self,
        agent: usize,
        input: &str,
        budget: &mut usize,
    ) -> Result<BoardMessage, String> {
        let seed = self.streams[agent].next();
        let (raw, count) = self.runner.generate_turn(agent, input, *budget, seed)?;
        if count > *budget || (count == 0 && !raw.is_empty()) || has_control(&raw) {
            return Err("invalid swarm completion or token count".into());
        }
        *budget -= count;
        self.total_tokens_generated += count;
        self.kv_cache_reused_tokens += self.runner.reused_tokens();
        let mut msg = self.message(ROLES[agent].clone(), raw);
        msg.tool_calls = parse_assistant_tool_calls(&msg.content).tool_calls;
        for (index, call) in msg.tool_calls.iter_mut().enumerate() {
            call.id = format!("call_kora_{}_{index}", msg.turn);
        }
        Ok(msg)
    }

    fn advise(&mut self, agent: usize, prompt: &str, mut budget: usize) -> Result<(), String> {
        let input = self.board.render_for_agent(ROLES[agent].clone(), prompt);
        let message = self.generate(agent, &input, &mut budget)?;
        self.board.append(message)
    }

    fn attempt(
        &mut self,
        agent: usize,
        prompt: &str,
        mut budget: usize,
        verify: &mut SwarmVerifier<'_>,
        dispatch: &mut Option<&mut ToolDispatcher<'_>>,
    ) -> Result<Option<Candidate>, String> {
        let mut input = self.board.render_for_agent(ROLES[agent].clone(), prompt);
        let mut path = vec![
            chat("system", SwarmRole::SolverA.instruction()),
            chat("user", prompt),
        ];
        loop {
            let mut msg = self.generate(agent, &input, &mut budget)?;
            path.push(chat("assistant", &msg.content));
            // Without a dispatcher the call itself is a terminal prediction
            // (e.g. ToolCallReward). Never execute planner or reviewer output.
            if !msg.tool_calls.is_empty()
                && let Some(run) = dispatch.as_mut()
            {
                if budget == 0 {
                    self.board.append(msg)?;
                    return Ok(None);
                }
                let mut responses = Vec::new();
                for call in &msg.tool_calls {
                    let result = run(call)?;
                    responses.push(format_tool_response_message(
                        Some(&call.name),
                        Some(&call.id),
                        &result,
                    ));
                }
                let reply = responses.join("\n");
                write!(
                    input,
                    "{}<|end|><|user|>{reply}<|end|><|assistant|>",
                    msg.content
                )
                .unwrap();
                path.push(chat("user", &reply));
                self.board.append(msg)?;
                continue;
            }

            let answer = if msg.tool_calls.is_empty() {
                parse_assistant_tool_calls(&msg.content)
                    .visible_text
                    .trim()
                    .to_owned()
            } else {
                // IDs and private reasoning are not part of a vote.
                msg.tool_calls
                    .iter()
                    .map(|call| format!("{}:{}", call.name, call.arguments_json))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            if answer.is_empty() {
                self.board.append(msg)?;
                return Ok(None);
            }
            let (passed, score, feedback) = verify(&msg.content);
            if passed && score.is_finite() && score >= 1.0 {
                msg.verified_answer = Some(answer.clone());
                self.board.append(msg)?;
                return Ok(Some(Candidate {
                    answer,
                    messages: path,
                }));
            }
            self.board.append(msg)?;
            let feedback = if feedback.trim().is_empty() {
                "Rejected by the external verifier.".into()
            } else {
                feedback
            };
            self.board
                .append(self.message(SwarmRole::Custom("feedback".into()), feedback))?;
            return Ok(None);
        }
    }
}

pub struct KoraSwarm {
    config: SwarmConfig,
}

impl KoraSwarm {
    pub fn new(config: SwarmConfig) -> Result<Self, String> {
        if config.max_turns == 0
            || config.max_tokens_per_turn == 0
            || !(1..=2).contains(&config.min_consensus)
            || !config.temperature.is_finite()
            || config.temperature < 0.0
            || !(0.0..=1.0).contains(&config.top_p)
        {
            return Err("invalid swarm budget, consensus or sampling settings".into());
        }
        Ok(Self { config })
    }

    /// The returned session owns its runner. Move it into another solve to
    /// reuse allocations. A failed search is inspectable but has no SFT trace.
    pub fn solve<R: SwarmAgentRunner>(
        &self,
        mut runner: R,
        task_id: &str,
        prompt: &str,
        verify: &mut SwarmVerifier<'_>,
        mut dispatch: Option<&mut ToolDispatcher<'_>>,
    ) -> Result<SwarmSession<R>, String> {
        if prompt.trim().is_empty() || has_control(prompt) {
            return Err("expected a nonempty task without ChatML controls".into());
        }
        let cfg = &self.config;
        runner.start_task(cfg);
        let mut seed = Sampler::new(cfg.seed);
        let mut session = SwarmSession {
            runner,
            board: MessageBoard::default(),
            total_tokens_generated: 0,
            kv_cache_reused_tokens: 0,
            turns_taken: 0,
            early_consensus: false,
            trace: None,
            streams: std::array::from_fn(|_| Sampler::new(seed.next())),
            task_id: task_id.into(),
        };
        let budget = cfg.max_tokens_per_turn;
        session.advise(0, prompt, budget)?;
        let mut votes = [None, None];
        for turn in 0..cfg.max_turns {
            let slot = turn % 2;
            session.turns_taken += 1;
            votes[slot] = None;
            if let Some(Candidate { answer, messages }) =
                session.attempt(slot + 1, prompt, budget, verify, &mut dispatch)?
            {
                votes[slot] = Some(answer);
                if cfg.min_consensus == 1 || votes[0] == votes[1] {
                    session.trace = Some(SwarmTrace { messages });
                    session.early_consensus = session.turns_taken < cfg.max_turns;
                    break;
                }
            }
            if session.turns_taken < cfg.max_turns {
                session.advise(3, prompt, budget)?;
            }
        }
        Ok(session)
    }
}

fn chat(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: content.into(),
    }
}

/// Constructed only after a passing score and quorum. No peer prompts,
/// unsuccessful attempts, verifier hints or reward labels enter the record.
#[derive(Clone, Debug)]
pub struct SwarmTrace {
    messages: Vec<ChatMessage>,
}

impl SwarmTrace {
    pub fn to_sft_jsonl_line(&self) -> String {
        let mut out = String::from(r#"{"messages":["#);
        for (i, message) in self.messages.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            write!(out, r#"{{"role":"{}","content":""#, message.role).unwrap();
            for c in message.content.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\0'..='\u{1f}' => write!(out, "\\u{:04x}", c as u32).unwrap(),
                    _ => out.push(c),
                }
            }
            out.push_str("\"}");
        }
        out.push_str("]}");
        out
    }
}

/// Write one Stage 3 conversation per verified task to a file or buffer.
pub fn export_verified_sft_jsonl(
    traces: &[SwarmTrace],
    mut writer: impl io::Write,
) -> io::Result<()> {
    for trace in traces {
        writeln!(writer, "{}", trace.to_sft_jsonl_line())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;
    use crate::generate::Json;
    use crate::posttrain_cli::{parse_sft_jsonl_line, verify_math_answer};
    use crate::tool_calling::ToolCallReward;

    const GOLD: &str = r#"{"name":"add","arguments":{"x":2}}"#;
    const CALL: &str =
        r#"<think>compute</think><tool_call>{"name":"add","arguments":{"x":2}}</tool_call>"#;

    struct Mock {
        outputs: Vec<&'static str>,
        calls: Vec<(usize, String, usize, u64)>,
    }

    impl Mock {
        fn new(outputs: &[&'static str]) -> Self {
            Self {
                outputs: outputs.to_vec(),
                calls: Vec::new(),
            }
        }
    }

    impl SwarmAgentRunner for Mock {
        fn generate_turn(
            &mut self,
            agent: usize,
            input: &str,
            max_tokens: usize,
            seed: u64,
        ) -> Result<(String, usize), String> {
            let text = self.outputs[self.calls.len()];
            self.calls.push((agent, input.into(), max_tokens, seed));
            Ok((text.into(), 2))
        }
    }

    fn math(raw: &str) -> (bool, f32, String) {
        let score = verify_math_answer(raw, "4");
        (score >= 1.0, score, "Check the arithmetic.".into())
    }

    fn one_vote() -> KoraSwarm {
        KoraSwarm::new(SwarmConfig {
            min_consensus: 1,
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn four_roles_reach_consensus_after_two_solver_attempts() {
        let swarm = KoraSwarm::new(SwarmConfig::default()).unwrap();
        let solve = || {
            swarm
                .solve(
                    Mock::new(&[
                        "Add",
                        "<think>twice two</think>4",
                        "Check",
                        "<think>sum</think>4",
                    ]),
                    "a",
                    "2+2?",
                    &mut math,
                    None,
                )
                .unwrap()
        };
        let session = solve();
        assert_eq!(session.turns_taken, 2);
        assert!(session.early_consensus);
        assert_eq!(session.total_tokens_generated, 8);
        let calls = &session.runner.calls;
        assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1, 3, 2]);
        assert_eq!(calls, &solve().runner.calls);
        assert_ne!(calls[1].3, calls[3].3);
        assert!(calls[3].1.contains("[verifier] Check"));
        assert!(!calls[3].1.contains("twice two"));
        assert_eq!(
            session.board.messages()[3].verified_answer.as_deref(),
            Some("4")
        );
        assert!(
            session
                .trace
                .unwrap()
                .to_sft_jsonl_line()
                .contains("<think>sum</think>4")
        );
    }

    #[test]
    fn critique_reaches_solver_b_but_only_recovery_is_exported() {
        let prompt = "Add \"2\"\n+ 2\\\t";
        let session = one_vote()
            .solve(
                Mock::new(&["Plan", "wrong", "Try addition", "<think>fixed</think>4"]),
                "b",
                prompt,
                &mut math,
                None,
            )
            .unwrap();
        assert_eq!(session.turns_taken, 2);
        assert!(session.runner.calls[2].1.contains("wrong"));
        let retry = &session.runner.calls[3].1;
        assert!(retry.contains("Check the arithmetic.") && retry.contains("Try addition"));
        let mut bytes = Vec::new();
        export_verified_sft_jsonl(session.trace.as_slice(), &mut bytes).unwrap();
        let line = String::from_utf8(bytes).unwrap();
        assert_eq!(line.lines().count(), 1);
        assert!(
            !line.contains("wrong") && !line.contains("Try addition") && !line.contains("Plan")
        );
        let row = Json::parse(&line).unwrap();
        let messages = row.field("messages").unwrap().array().unwrap();
        assert_eq!(messages.len(), 3);
        for (msg, role) in messages.iter().zip(["system", "user", "assistant"]) {
            assert_eq!(msg.field("role").unwrap().string().unwrap(), role);
        }
        assert_eq!(
            messages[1].field("content").unwrap().string().unwrap(),
            prompt
        );
        assert_eq!(
            messages[2].field("content").unwrap().string().unwrap(),
            "<think>fixed</think>4"
        );
        parse_sft_jsonl_line(&line, &BpeTokenizer::mini_ascii()).unwrap();
    }

    #[test]
    fn tool_continuation_preserves_chatml_and_shares_budget() {
        let mut dispatches = 0;
        let session = one_vote()
            .solve(
                Mock::new(&["Plan", CALL, "4"]),
                "tool",
                "2+2?",
                &mut math,
                Some(&mut |call| {
                    dispatches += 1;
                    assert_eq!(call.name, "add");
                    assert_eq!(call.arguments_json, r#"{"x":2}"#);
                    Ok("4\n\"<|end|>\"".into())
                }),
            )
            .unwrap();
        assert_eq!(dispatches, 1);
        assert_eq!(session.turns_taken, 1);
        assert_eq!(session.total_tokens_generated, 6);
        let calls = &session.runner.calls;
        assert_eq!(calls[2].0, 1);
        assert_ne!(calls[1].3, calls[2].3);
        assert_eq!(calls[2].2, calls[1].2 - 2);
        let call = &session.board.messages()[1].tool_calls[0];
        let response = format_tool_response_message(Some("add"), Some(&call.id), "4\n\"<|end|>\"");
        assert_eq!(
            calls[2].1,
            format!(
                "{}{CALL}<|end|><|user|>{response}<|end|><|assistant|>",
                calls[1].1
            )
        );
        let line = session.trace.unwrap().to_sft_jsonl_line();
        let row = Json::parse(&line).unwrap();
        let messages = row.field("messages").unwrap().array().unwrap();
        assert_eq!(messages.len(), 5);
        assert_eq!(
            messages[2].field("content").unwrap().string().unwrap(),
            CALL
        );
        assert_eq!(
            messages[3].field("content").unwrap().string().unwrap(),
            response
        );
        parse_sft_jsonl_line(&line, &BpeTokenizer::mini_ascii()).unwrap();
    }

    #[test]
    fn terminal_tool_predictions_use_stage_four_reward() {
        assert!(reward_verifier(&ToolCallReward, "bad gold").is_err());
        let mut verify = reward_verifier(&ToolCallReward, GOLD).unwrap();
        let session = one_vote()
            .solve(Mock::new(&["Plan", CALL]), "tool", "Add", &mut verify, None)
            .unwrap();
        let line = session.trace.unwrap().to_sft_jsonl_line();
        assert!(line.contains("<tool_call>"));
        parse_sft_jsonl_line(&line, &BpeTokenizer::mini_ascii()).unwrap();
    }

    #[test]
    fn failed_tasks_and_repeated_votes_never_become_traces() {
        let swarm = KoraSwarm::new(SwarmConfig::default()).unwrap();
        let session = swarm
            .solve(
                Mock::new(&[
                    "Plan", "4", "Review", "partial", "Review", "4", "Review", "reject",
                ]),
                "failed",
                "2+2?",
                &mut |text| match text {
                    "partial" => (true, 0.99, String::new()),
                    "reject" => (false, 1.0, String::new()),
                    _ => math(text),
                },
                None,
            )
            .unwrap();
        assert_eq!(session.turns_taken, 4);
        assert!(!session.early_consensus);
        assert!(session.trace.is_none());
        let mut bytes = Vec::new();
        export_verified_sft_jsonl(session.trace.as_slice(), &mut bytes).unwrap();
        assert!(bytes.is_empty());
    }

    #[test]
    fn exhausted_budget_cannot_dispatch_or_claim_a_pass() {
        let swarm = KoraSwarm::new(SwarmConfig {
            max_turns: 1,
            max_tokens_per_turn: 2,
            min_consensus: 1,
            ..Default::default()
        })
        .unwrap();
        let session = swarm
            .solve(
                Mock::new(&["Plan", CALL]),
                "cap",
                "Add",
                &mut |_| panic!("no final answer"),
                Some(&mut |_| panic!("no tokens left")),
            )
            .unwrap();
        assert_eq!(session.total_tokens_generated, 4);
        assert!(session.trace.is_none());
        assert!(
            KoraSwarm::new(SwarmConfig {
                max_tokens_per_turn: 1,
                ..Default::default()
            })
            .unwrap()
            .solve(Mock::new(&["too long"]), "cap", "Add", &mut math, None)
            .is_err()
        );
    }

    #[test]
    fn board_is_append_only_compact_and_deterministic() {
        let mut board = MessageBoard::default();
        for turn in 0..10 {
            let msg = BoardMessage {
                task_id: "id".into(),
                turn,
                agent_id: "planner".into(),
                role: SwarmRole::Planner,
                parent_turn: turn.checked_sub(1),
                content: format!("{}{}", turn / 2, "\u{20ac}".repeat(900)),
                tool_calls: vec![],
                verified_answer: None,
            };
            board.append(msg.clone()).unwrap();
            assert!(board.append(msg).is_err());
        }
        let text = board.render_for_agent(SwarmRole::Verifier, "Task");
        assert_eq!(text, board.render_for_agent(SwarmRole::Verifier, "Task"));
        assert!(text.len() < 1800);
        assert_eq!(text.matches("[planner] 4").count(), 1);
        assert!(
            !board
                .render_for_agent(SwarmRole::Planner, "Task")
                .contains("[planner]")
        );
    }

    #[test]
    fn flex_mini_shares_weights_but_reuses_only_its_own_prefix() {
        let device = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &device);
        let loads = KoraLoadStates::new(&cfg, &device);
        let tok = BpeTokenizer::mini_ascii();
        let mut runner =
            KoraSwarmModelRunner::new(&model, &loads, &cfg, &tok, &device, AmpPrecision::F32)
                .unwrap();
        let prompts = ["<|bos|>A", "<|bos|>B", "<|bos|>C", "<|bos|>D"];
        for (agent, prompt) in prompts.iter().enumerate() {
            let (_, count) = runner.generate_turn(agent, prompt, 1, 42).unwrap();
            assert_eq!(count, 1);
            assert_eq!(runner.reused_tokens(), 0);
        }
        for (cache, prompt) in runner.caches.iter().zip(prompts) {
            assert_eq!(cache.window(), tok.encode(prompt));
        }
        runner.generate_turn(1, "<|bos|>B!", 1, 42).unwrap();
        assert_eq!(runner.reused_tokens(), 2);
        assert_eq!(runner.caches[0].window(), tok.encode(prompts[0]));
        assert_eq!(runner.caches[1].window(), tok.encode("<|bos|>B!"));
    }
}
