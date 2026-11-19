// the reasoning engine (design/HLD.md, design/LLD.md): read, solve, slots
pub mod edge_read;
pub mod items;
pub mod passes;
pub mod program;
#[cfg(feature = "gpu")]
pub mod run;
pub mod slots;
pub mod solver;
pub mod words;
