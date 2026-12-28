//! Text-only tool calling for ChatML, OpenAI chat completions and Stage 4 RLVR.
//! Tags use the existing vocabulary. This module never executes a tool.

use std::collections::HashMap;
use std::fmt::Write;

use crate::generate::Json;
use crate::posttrain_cli::RewardFn;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const INSTRUCTIONS: &str = r#"You have access to the following tools. To invoke one or more tools, respond with:
<tool_call>[{"name": "<tool_name>", "arguments": {<json_args>}}]</tool_call>
If no tool is needed, answer the user directly without emitting <tool_call>.

<tools>
"#;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub visible_text: String,
    pub thought_text: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

// Keep number lexemes and array order, but make HashMap iteration deterministic.
fn compact(value: &Json) -> String {
    match value {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Number(n) => n.clone(),
        Json::Str(s) => quote(s),
        Json::Array(items) => {
            let items = items.iter().map(compact).collect::<Vec<_>>();
            format!("[{}]", items.join(","))
        }
        Json::Object(fields) => {
            let mut fields: Vec<_> = fields.iter().collect();
            fields.sort_unstable_by_key(|(key, _)| *key);
            let fields = fields
                .into_iter()
                .map(|(key, value)| format!("{}:{}", quote(key), compact(value)))
                .collect::<Vec<_>>();
            format!("{{{}}}", fields.join(","))
        }
    }
}

fn name(value: &Json) -> Result<&str, String> {
    let name = value.field("name")?.string()?;
    if name.trim().is_empty() {
        return Err("tool name cannot be blank".into());
    }
    Ok(name)
}

/// Parse the OpenAI tools array using the shared tokenizer/post-training JSON type.
#[allow(private_interfaces)] // generate::Json is currently crate-visible.
pub fn parse_openai_tools(tools_json: &Json) -> Result<Vec<ToolDef>, String> {
    tools_json
        .array()?
        .iter()
        .map(|item| {
            if item.field("type")?.string()? != "function" {
                return Err("only function tools are supported".into());
            }
            let function = item.field("function")?;
            let parameters_json = match function.get("parameters") {
                None => "{}".into(),
                Some(p @ Json::Object(_)) => compact(p),
                Some(_) => return Err("tool parameters must be a JSON object".into()),
            };
            Ok(ToolDef {
                name: name(function)?.into(),
                description: function
                    .get("description")
                    .map(Json::string)
                    .transpose()?
                    .unwrap_or_default()
                    .into(),
                parameters_json,
            })
        })
        .collect()
}

/// Preserve the base prompt unchanged when no tools are supplied.
pub fn render_tools_system_prompt(base_system: Option<&str>, tools: &[ToolDef]) -> String {
    let mut out = base_system.unwrap_or_default().to_owned();
    if tools.is_empty() {
        return out;
    }
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(INSTRUCTIONS);
    out.push('[');
    for (i, tool) in tools.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let schema = format!(
            r#"{{"type":"function","function":{{"name":{},"description":{},"parameters":{}}}}}"#,
            quote(&tool.name),
            quote(&tool.description),
            tool.parameters_json
        );
        // A description or schema string must not close the tools block.
        out.push_str(&schema.replace('<', "\\u003c"));
    }
    out.push_str("]\n</tools>");
    out
}

/// Return the content of a user turn. Preserve tool output as an opaque string.
pub fn format_tool_response_message(
    name: Option<&str>,
    tool_call_id: Option<&str>,
    content: &str,
) -> String {
    let mut fields = String::new();
    for (key, value) in [("name", name), ("tool_call_id", tool_call_id)] {
        if let Some(value) = value {
            write!(fields, r#""{key}":{},"#, quote(value)).unwrap();
        }
    }
    write!(fields, r#""content":{}"#, quote(content)).unwrap();
    format!(
        "<tool_response>{{{}}}</tool_response>",
        fields.replace('<', "\\u003c")
    )
}

struct Call {
    name: String,
    arguments: HashMap<String, Json>,
}

// A malformed member invalidates its whole block. Never dispatch a partial batch.
fn parse_calls(text: &str, gold: bool) -> Result<Vec<Call>, String> {
    let items = match Json::parse(text)? {
        Json::Array(items) if !items.is_empty() => items,
        obj @ Json::Object(_) => vec![obj],
        _ => return Err("expected a tool call or a nonempty array of calls".into()),
    };
    items
        .into_iter()
        .map(|item| {
            let name = name(&item)?.to_owned();
            let Json::Object(mut fields) = item else {
                return Err("expected a tool call object".into());
            };
            if gold && fields.len() != 2 {
                return Err("gold calls must have exactly name and arguments".into());
            }
            let mut args = fields.remove("arguments").ok_or("missing tool arguments")?;
            if !gold && let Json::Str(encoded) = &args {
                args = Json::parse(encoded)?;
            }
            let Json::Object(arguments) = args else {
                return Err("tool arguments must be a JSON object".into());
            };
            Ok(Call { name, arguments })
        })
        .collect()
}

// Ignore literal tool tags in JSON strings, including escaped quotes. Stop
// at a new opening tag so a broken block cannot swallow the next valid one.
fn block_end(body: &str) -> usize {
    let mut quoted = false;
    let mut escaped = false;
    for (i, b) in body.bytes().enumerate() {
        if escaped {
            escaped = false;
        } else if b == b'\\' && quoted {
            escaped = true;
        } else if b == b'"' {
            quoted = !quoted;
        } else if b == b'<'
            && !quoted
            && (body[i..].starts_with(CLOSE) || body[i..].starts_with(OPEN))
        {
            return i;
        }
    }
    body.len()
}

// Match the server's nesting behavior. Never dispatch calls from unfinished
// reasoning, even if an inner thought has already closed.
fn split_thought(raw: &str) -> (Option<&str>, &str) {
    let Some(body) = raw.trim_start().strip_prefix("<think>") else {
        return (None, raw);
    };
    let mut depth = 1;
    for (i, _) in body.match_indices('<') {
        if body[i..].starts_with("<think>") {
            depth += 1;
        } else if let Some(after) = body[i..].strip_prefix("</think>") {
            depth -= 1;
            if depth == 0 {
                return (Some(body[..i].trim()), after.trim_start());
            }
        }
    }
    (Some(body.trim()), "")
}

fn extract(raw: &str) -> (String, Option<&str>, Vec<Call>) {
    let (thought, mut rest) = split_thought(raw);
    let mut visible = String::new();
    let mut calls = Vec::new();
    while let Some((before, body)) = rest.split_once(OPEN) {
        visible.push_str(before);
        let (json, tail) = body.split_at(block_end(body));
        if let Some(after) = tail.strip_prefix(CLOSE)
            && let Ok(batch) = parse_calls(json, false)
        {
            calls.extend(batch);
            rest = after;
        } else {
            visible.push_str(OPEN);
            visible.push_str(json);
            rest = tail;
        }
    }
    visible.push_str(rest);
    (visible, thought, calls)
}

/// Extract calls in generation order. Invalid blocks remain visible verbatim.
pub fn parse_assistant_tool_calls(raw_output: &str) -> ParsedAssistantOutput {
    parse_tool_calls_for_turn(raw_output, None)
}

/// HTTP responses use the completion serial. Standalone parsing stays deterministic.
pub(crate) fn parse_tool_calls_for_turn(
    raw_output: &str,
    turn: Option<u64>,
) -> ParsedAssistantOutput {
    let (visible_text, thought, calls) = extract(raw_output);
    ParsedAssistantOutput {
        visible_text,
        thought_text: thought.map(str::to_owned),
        tool_calls: calls
            .into_iter()
            .enumerate()
            .map(|(i, call)| ParsedToolCall {
                id: match turn {
                    Some(seq) => format!("call_kora_{seq}_{i}"),
                    None => format!("call_kora_{i}"),
                },
                name: call.name,
                arguments_json: compact(&Json::Object(call.arguments)),
            })
            .collect(),
    }
}

fn render_calls(calls: &[ParsedToolCall], streaming: bool) -> String {
    let mut out = String::from("[");
    for (i, call) in calls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        if streaming {
            write!(out, r#""index":{i},"#).unwrap();
        }
        write!(
            out,
            r#""id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
            quote(&call.id),
            quote(&call.name),
            quote(&call.arguments_json)
        )
        .unwrap();
    }
    out.push(']');
    out
}

/// JSON array for choices[i].message.tool_calls.
pub fn render_openai_tool_calls_json(calls: &[ParsedToolCall]) -> String {
    render_calls(calls, false)
}

/// JSON array for choices[i].delta.tool_calls, with a zero-based index per call.
pub fn render_openai_tool_calls_sse_delta(calls: &[ParsedToolCall]) -> String {
    render_calls(calls, true)
}

// Compare decimals without rounding large integer IDs through f64 or expanding
// exponents into powers of ten. Both inputs are validated JSON numbers.
fn same_number(a: &str, b: &str) -> bool {
    fn parts(n: &str) -> (bool, String, i128, &str) {
        let (base, exp) = n.split_once(['e', 'E']).unwrap_or((n, ""));
        let unsigned = base.trim_start_matches('-');
        let point = unsigned.find('.').unwrap_or(unsigned.len());
        let digits = unsigned.replace('.', "");
        let leading = digits.len() - digits.trim_start_matches('0').len();
        (
            base.starts_with('-'),
            digits.trim_matches('0').into(),
            point as i128 - leading as i128,
            exp,
        )
    }

    fn exponent_digits(exp: &str) -> impl Iterator<Item = i128> + '_ {
        let sign = if exp.starts_with('-') { -1 } else { 1 };
        exp.trim_start_matches(['+', '-'])
            .bytes()
            .rev()
            .map(move |d| sign * i128::from(d - b'0'))
    }

    if a == b {
        return true;
    }
    let (neg_a, digits_a, point_a, exp_a) = parts(a);
    let (neg_b, digits_b, point_b, exp_b) = parts(b);
    if digits_a != digits_b {
        return false;
    }
    if digits_a.is_empty() {
        return true; // Signed zeros with any exponent.
    }
    if neg_a != neg_b {
        return false;
    }
    // Subtract arbitrarily long signed exponents one decimal place at a time.
    let mut carry = point_a - point_b;
    let mut left = exponent_digits(exp_a);
    let mut right = exponent_digits(exp_b);
    for _ in 0..exp_a.len().max(exp_b.len()) {
        carry += left.next().unwrap_or(0) - right.next().unwrap_or(0);
        if carry % 10 != 0 {
            return false;
        }
        carry /= 10;
    }
    carry == 0
}

fn same_value(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Null, Json::Null) => true,
        (Json::Bool(a), Json::Bool(b)) => a == b,
        (Json::Str(a), Json::Str(b)) => a == b,
        (Json::Number(a), Json::Number(b)) => same_number(a, b),
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_value(x, y))
        }
        (Json::Object(a), Json::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| same_value(v, w)))
        }
        _ => false,
    }
}

/// Stage 4 verifier. Each top-level argument in the union of predicted and
/// expected keys contributes one vote, scoped to its call index.
pub struct ToolCallReward;

impl RewardFn for ToolCallReward {
    fn validate_gold(&self, gold: &str) -> Result<(), String> {
        if gold == "NO_TOOL" {
            return Ok(());
        }
        parse_calls(gold, true).map(|_| ())
    }

    fn reward(&self, completion: &str, gold: &str) -> f32 {
        let (visible, _, calls) = extract(completion);
        if gold == "NO_TOOL" {
            let direct = calls.is_empty()
                && !visible.trim().is_empty()
                && !completion.contains("<tool_call")
                && !completion.contains("</tool_call");
            return if direct { 1.0 } else { 0.0 };
        }
        let Ok(expected) = parse_calls(gold, true) else {
            return 0.0;
        };
        if calls.len() != expected.len() {
            return 0.0;
        }
        let mut matched = 0;
        let mut total = 0;
        for (call, target) in calls.iter().zip(&expected) {
            if call.name != target.name {
                return 0.0;
            }
            total += target.arguments.len();
            for (key, value) in &call.arguments {
                match target.arguments.get(key) {
                    None => total += 1,
                    Some(reference) if same_value(value, reference) => matched += 1,
                    Some(_) => {}
                }
            }
        }
        if matched == total {
            return 1.0;
        }
        (0.25 + 0.75 * matched as f32 / total as f32).min(1.0_f32.next_down())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ChatMessage, format_chatml_prompt};

    const LOOKUP: &str = r#"{"name":"lookup","arguments":{"city":"Tokyo","days":1}}"#;
    const NOW: &str = r#"{"name":"now","arguments":{}}"#;

    fn block(json: &str) -> String {
        format!("{OPEN}{json}{CLOSE}")
    }

    fn tools(json: &str) -> Result<Vec<ToolDef>, String> {
        parse_openai_tools(&Json::parse(json)?)
    }

    #[test]
    fn openai_tools_and_system_round_trip() {
        let input = r#"[{"type":"function","function":{"name":"lookup",
            "description":"Find \"city\" </tools>","parameters":{"type":"object",
            "properties":{"days":{"minimum":1,"type":"integer"},"city":{"type":"string"}}}}},
            {"type":"function","function":{"name":"now"}}]"#;
        let defs = tools(input).unwrap();
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0].name, "lookup");
        assert_eq!(
            defs[0].parameters_json,
            r#"{"properties":{"city":{"type":"string"},"days":{"minimum":1,"type":"integer"}},"type":"object"}"#
        );
        assert_eq!(defs[1].description, "");
        assert_eq!(defs[1].parameters_json, "{}");
        let prompt = render_tools_system_prompt(Some("Be concise."), &defs);
        assert!(prompt.starts_with(&format!("Be concise.\n\n{INSTRUCTIONS}")));
        assert_eq!(prompt.matches("</tools>").count(), 1);
        let body = prompt
            .split_once("<tools>\n")
            .unwrap()
            .1
            .strip_suffix("\n</tools>")
            .unwrap();
        assert_eq!(tools(body).unwrap(), defs);
        assert_eq!(render_tools_system_prompt(None, &[]), "");
        assert_eq!(render_tools_system_prompt(Some("base"), &[]), "base");
        assert_eq!(
            tools(r#"[{"type":"function","function":{"name":"now"}}]"#).unwrap(),
            defs[1..]
        );
    }

    #[test]
    fn reject_invalid_tool_definitions() {
        for bad in [
            "null",
            "{}",
            "[{}]",
            r#"[{"type":"other","function":{"name":"ok"}}]"#,
            r#"[{"type":"function","function":{"name":" "}}]"#,
            r#"[{"type":"function","function":{"name":""}}]"#,
            r#"[{"type":"function","function":{"name":"x","description":5}}]"#,
            r#"[{"type":"function","function":{"name":"x","parameters":[]}}]"#,
        ] {
            assert!(tools(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn response_is_a_safe_chatml_user_turn() {
        let text = "a\n\"\\\u{1} </tool_response><|end|> 🌦";
        for (name, id) in [
            (Some("lookup"), Some("call_kora_0")),
            (None, Some("id")),
            (None, None),
        ] {
            let content = format_tool_response_message(name, id, text);
            assert_eq!(content.matches("</tool_response>").count(), 1);
            let body = content
                .strip_prefix("<tool_response>")
                .unwrap()
                .strip_suffix("</tool_response>")
                .unwrap();
            let json = Json::parse(body).unwrap();
            assert_eq!(json.field("content").unwrap().string().unwrap(), text);
            assert_eq!(json.get("name").map(|v| v.string().unwrap()), name);
            assert_eq!(json.get("tool_call_id").map(|v| v.string().unwrap()), id);
            assert!(
                format_chatml_prompt(&[ChatMessage {
                    role: "user".into(),
                    content
                }])
                .is_ok()
            );
        }
    }

    #[test]
    fn single_call_and_encoded_arguments() {
        let parsed = parse_assistant_tool_calls(&block(LOOKUP));
        assert_eq!(parsed.visible_text, "");
        assert_eq!(parsed.thought_text, None);
        assert_eq!(
            parsed.tool_calls,
            [ParsedToolCall {
                id: "call_kora_0".into(),
                name: "lookup".into(),
                arguments_json: r#"{"city":"Tokyo","days":1}"#.into(),
            }]
        );
        let encoded = block(r#"{"name":"lookup","arguments":"{\"days\":1, \"city\":\"Tokyo\"}"}"#);
        assert_eq!(parse_assistant_tool_calls(&encoded), parsed);
        assert_eq!(ToolCallReward.reward(&encoded, LOOKUP), 1.0);
    }

    #[test]
    fn reasoning_is_hidden_and_batches_preserve_order_and_prose() {
        let output = format!(
            "  <think>check {}</think>\nFirst {} then {}.",
            block(NOW),
            block(&format!("[{LOOKUP},{NOW}]")),
            block(NOW)
        );
        let parsed = parse_assistant_tool_calls(&output);
        assert_eq!(parsed.thought_text, Some(format!("check {}", block(NOW))));
        assert_eq!(parsed.visible_text, "First  then .");
        assert_eq!(parsed.tool_calls.len(), 3);
        for (i, name) in ["lookup", "now", "now"].iter().enumerate() {
            assert_eq!(parsed.tool_calls[i].id, format!("call_kora_{i}"));
            assert_eq!(parsed.tool_calls[i].name, *name);
        }
        let unfinished =
            parse_assistant_tool_calls(&format!("<think><think>a</think>{}", block(NOW)));
        assert!(unfinished.tool_calls.is_empty() && unfinished.visible_text.is_empty());
    }

    #[test]
    fn malformed_blocks_stay_visible_and_do_not_dispatch_partial_batches() {
        for bad in [
            "<tool_call>".to_owned(),
            format!("{OPEN}{NOW}"),
            block("{"),
            block("[]"),
            block(r#"{"name":"x","arguments":{}} trailing"#),
            block(r#"{"name":"x","arguments":"\uD820"}"#),
            block(r#"{"name":"x","arguments":"{\"q\":"}"#),
            block(r#"{"name":"x","arguments":{"q":1,"q":2}}"#),
            block(r#"{"name":"x","arguments":[]}"#),
            block(r#"{"name":"","arguments":{}}"#),
            block(r#"{"name":"x"}"#),
            block(&format!("[{NOW},null]")),
            block(&"[".repeat(512)),
        ] {
            let parsed = parse_assistant_tool_calls(&bad);
            assert!(parsed.tool_calls.is_empty(), "{bad}");
            assert_eq!(parsed.visible_text, bad);
        }
        let mixed = format!("{}{}", block("oops"), block(NOW));
        let parsed = parse_assistant_tool_calls(&mixed);
        assert_eq!(parsed.visible_text, block("oops"));
        assert_eq!(parsed.tool_calls[0].id, "call_kora_0");
    }

    #[test]
    fn openai_message_and_streaming_arrays_round_trip_escaped_strings() {
        let special =
            r#"{"name":"a\"b","arguments":{"text":"\"</tool_call>\n<tool_call>\\\t\u0000"}}"#;
        let calls = parse_assistant_tool_calls(&block(&format!("[{NOW},{special}]"))).tool_calls;
        assert_eq!(calls.len(), 2);
        assert_eq!(
            render_openai_tool_calls_json(&calls[..1]),
            r#"[{"id":"call_kora_0","type":"function","function":{"name":"now","arguments":"{}"}}]"#
        );
        assert_eq!(
            render_openai_tool_calls_sse_delta(&calls[..1]),
            r#"[{"index":0,"id":"call_kora_0","type":"function","function":{"name":"now","arguments":"{}"}}]"#
        );
        assert_eq!(render_openai_tool_calls_json(&[]), "[]");
        for (stream, rendered) in [
            (false, render_openai_tool_calls_json(&calls)),
            (true, render_openai_tool_calls_sse_delta(&calls)),
        ] {
            let json = Json::parse(&rendered).unwrap();
            assert_eq!(json.array().unwrap().len(), calls.len());
            for (i, item) in json.array().unwrap().iter().enumerate() {
                assert_eq!(
                    item.get("index").map(compact),
                    stream.then(|| i.to_string())
                );
                assert_eq!(item.field("id").unwrap().string().unwrap(), calls[i].id);
                assert_eq!(item.field("type").unwrap().string().unwrap(), "function");
                let f = item.field("function").unwrap();
                assert_eq!(f.field("name").unwrap().string().unwrap(), calls[i].name);
                let args = f.field("arguments").unwrap().string().unwrap();
                assert_eq!(args, calls[i].arguments_json);
                assert!(matches!(Json::parse(args), Ok(Json::Object(_))));
            }
        }
    }

    #[test]
    fn strict_gold_validation() {
        let verifier: &dyn RewardFn = &ToolCallReward;
        for valid in ["NO_TOOL", NOW, &format!("[{NOW},{LOOKUP}]")] {
            verifier.validate_gold(valid).unwrap();
        }
        for bad in [
            "",
            "NO_TOOL ",
            "[]",
            "null",
            "{}",
            "[{}]",
            r#"{"name":" ","arguments":{}}"#,
            r#"{"name":"x","arguments":"{}"}"#,
            r#"{"name":"x","arguments":{},"id":"1"}"#,
            r#"{"name":"x","arguments":null}"#,
            r#"{"name":"x","arguments":{}"#,
        ] {
            assert!(verifier.validate_gold(bad).is_err(), "{bad}");
            assert_eq!(verifier.reward(&block(NOW), bad), 0.0);
        }
    }

    #[test]
    fn graded_reward_counts_missing_and_extra_arguments() {
        let score = |args: &str| {
            ToolCallReward.reward(
                &block(&format!(r#"{{"name":"lookup","arguments":{args}}}"#)),
                LOOKUP,
            )
        };
        assert_eq!(score(r#"{"days":1.0,"city":"Tokyo"}"#), 1.0);
        assert_eq!(score(r#"{"city":"Tokyo","days":2}"#), 0.625);
        assert_eq!(score(r#"{"days":1}"#), 0.625);
        assert_eq!(score(r#"{"days":1,"city":"Tokyo","extra":false}"#), 0.75);
        assert_eq!(score("{}"), 0.25);
        assert_eq!(ToolCallReward.reward(&block(NOW), NOW), 1.0);
        assert_eq!(ToolCallReward.reward(&block(NOW), LOOKUP), 0.0);
        assert_eq!(ToolCallReward.reward("no calls", NOW), 0.0);
        let gold = format!("[{NOW},{LOOKUP}]");
        assert_eq!(ToolCallReward.reward(&block(&gold), &gold), 1.0);
        assert_eq!(ToolCallReward.reward(&block(NOW), &gold), 0.0);
        assert_eq!(
            ToolCallReward.reward(&block(&format!("[{LOOKUP},{NOW}]")), &gold),
            0.0
        );
    }

    #[test]
    fn nested_values_keep_array_order_and_json_types() {
        let gold = r#"{"name":"x","arguments":{"a":[{"n":1,"v":true},null,"2"]}}"#;
        for (array, score) in [
            (r#"[{"v":true,"n":10e-1},null,"2"]"#, 1.0),
            (r#"[{"v":true,"n":1},null,2]"#, 0.25),
            (r#"[{"v":true,"n":1},"2",null]"#, 0.25),
            (r#"[{"v":1,"n":1},null,"2"]"#, 0.25),
        ] {
            let candidate = format!(r#"{{"name":"x","arguments":{{"a":{array}}}}}"#);
            assert_eq!(ToolCallReward.reward(&block(&candidate), gold), score);
        }
    }

    #[test]
    fn numeric_equivalence_is_lossless() {
        for (a, b) in [
            ("1", "1.0"),
            ("-0.00e100", "0"),
            ("-0.005", "-50E-4"),
            ("1000", "1e+003"),
            (
                "10e9999999999999999999999999999999999999999",
                "1e10000000000000000000000000000000000000000",
            ),
        ] {
            assert!(same_number(a, b), "{a} vs {b}");
        }
        for (a, b) in [
            ("1", "-1"),
            ("0", "1"),
            ("1.001", "1.01"),
            ("1e-500", "0"),
            ("9007199254740992", "9007199254740993"),
            ("1e9999", "1e9998"),
        ] {
            assert!(!same_number(a, b), "{a} vs {b}");
        }
    }

    #[test]
    fn abstinence_requires_a_clean_visible_answer() {
        let score = |text| ToolCallReward.reward(text, "NO_TOOL");
        assert_eq!(score("Direct answer."), 1.0);
        assert_eq!(score("<think>plan</think> Yes."), 1.0);
        for bad in [
            "",
            " \n",
            "<think>only</think>",
            "ok <tool_call>",
            "ok <tool_call",
            "ok </tool_call>",
            "ok <tool_call>broken</tool_call>",
            &format!("ok {}", block(NOW)),
        ] {
            assert_eq!(score(bad), 0.0, "{bad}");
        }
    }
}
