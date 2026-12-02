// The board as a tool over stdio (design/HLD.md §8): one JSON request per line in, one JSON answer per line out.
// Requests: {"op": "add_module" | "add_source" | "set" | "ask" | "why" | "retract" | "claim" | "schema" | "save" | "load", ...}.
// Usage: board_tool < requests.jsonl
use std::io::{BufRead, Write};

use reason_lm::engine::tool::{BoardTool, handle_line};

fn main() {
    let mut tool = BoardTool::new();
    let mut output = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        if writeln!(output, "{}", handle_line(&mut tool, &line)).and_then(|_| output.flush()).is_err() {
            break;
        }
    }
}
