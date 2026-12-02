// A session over the claim log (engine/session.rs): knowledge as module claims, the user's records through the data
// pipe, retrieval and thinking for what is still missing, and replies over the solver's notes and the board.
// Lines ending in '?' are questions; other lines are records. Commands:
//   /module FILE    a module (JSON: name, smtlib, variables)       /record FILE   a record from a file
//   /retrieve DIR   documents for missing inputs (*.txt)           /think on|off  thinking producer
//   /mask FILE      board visibility mask (mask.json)              /slots on|off  prompt read's board
//   /live FILE      log live point cuts                            /save FILE, /load FILE, /exit
// Usage: engine_session <model_dir> [--engine-dir ../items/engine-rust] [--module FILE]... [--retrieve DIR]
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use reason_lm::engine::modules::Module;
use reason_lm::engine::retrieve::DirectoryRetriever;
use reason_lm::engine::session::{Session, SessionAnswer};
use reason_lm::gpu::Kernels;
use reason_lm::gpu::weights::GpuModel;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn flag_values(flag: &str) -> Vec<String> {
    let args: Vec<String> = std::env::args().collect();
    (0..args.len().saturating_sub(1)).filter(|&arg_index| args[arg_index] == flag).map(|arg_index| args[arg_index + 1].clone()).collect()
}

fn read_module(path: &Path) -> Result<Module, BoxError> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

fn print_answer(answer: &SessionAnswer) {
    for (producer, variable, value) in &answer.added_values {
        eprintln!("[{producer}: {variable} = {value}]");
    }
    for note in answer.conclusions.iter().chain(&answer.follow_ups) {
        eprintln!("[solver: {note}]");
    }
    eprintln!("[board: {} slots]", answer.slots);
    println!(">> {}", answer.reply.trim());
}

/// One input line: a command, a question or a record. Errors are reported and the session goes on.
fn handle_line(session: &mut Session, input_line: &str, record_count: &mut usize) -> Result<(), BoxError> {
    let (command, argument) = input_line.split_once(' ').map_or((input_line, ""), |(command, argument)| (command, argument.trim()));
    match command {
        "/module" => {
            session.add_module(read_module(Path::new(argument))?)?;
            eprintln!("[{} variables]", session.variables().len());
        }
        "/record" => {
            let text = std::fs::read_to_string(argument)?;
            let record_name = Path::new(argument).file_name().map_or(argument.to_string(), |file_name| file_name.to_string_lossy().to_string());
            for (producer, variable, value) in session.add_record(&record_name, &text)? {
                eprintln!("[{producer}: {variable} = {value}]");
            }
        }
        "/retrieve" => session.retriever = Some(Box::new(DirectoryRetriever::new(Path::new(argument))?)),
        "/think" => session.thinking = argument == "on",
        "/slots" => session.use_slots = argument == "on",
        "/mask" => session.read_visibility(Path::new(argument))?,
        "/live" => session.live_log = Some(PathBuf::from(argument)),
        "/save" => session.save(Path::new(argument))?,
        "/load" => session.load(Path::new(argument))?,
        _ if input_line.trim_end().ends_with('?') => print_answer(&session.ask(input_line.trim())?),
        _ => {
            *record_count += 1;
            for (producer, variable, value) in session.add_record(&format!("user {record_count}"), input_line)? {
                eprintln!("[{producer}: {variable} = {value}]");
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: engine_session <model_dir> [--engine-dir DIR] [--module FILE]... [--retrieve DIR]").into();
    let engine_dir: PathBuf = flag_values("--engine-dir").pop().unwrap_or("../items/engine-rust".to_string()).into();

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let mut session = Session::new(&model, &kernels, &stream, &model_dir, &engine_dir)?;
    for module_path in flag_values("--module") {
        session.add_module(read_module(Path::new(&module_path))?)?;
    }
    if let Some(directory) = flag_values("--retrieve").pop() {
        session.retriever = Some(Box::new(DirectoryRetriever::new(Path::new(&directory))?));
    }

    let mut record_count = 0;
    print!("> ");
    std::io::stdout().flush()?;
    for input_line in std::io::stdin().lock().lines() {
        let input_line = input_line?;
        if input_line == "/exit" || input_line == "/quit" {
            break;
        }
        if !input_line.trim().is_empty() {
            if let Err(error) = handle_line(&mut session, &input_line, &mut record_count) {
                eprintln!("[error: {error}]");
            }
        }
        print!("> ");
        std::io::stdout().flush()?;
    }
    Ok(())
}
