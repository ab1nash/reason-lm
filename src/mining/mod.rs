//! Slot mining (ROADMAP Q21): which (layer, head, row type) blocks of the frozen model gain from reading a fact, and
//! which are hurt by a wrong one. Samples come from `items/slot_mining.py`.
#[cfg(feature = "gpu")]
pub mod ablate;
#[cfg(feature = "gpu")]
pub mod board_cut;
