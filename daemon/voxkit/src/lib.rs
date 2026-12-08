//! Local voice daemon for the fcitx5-mcbopomofo proof of concept.
//!
//! The input method talks to this process over a Unix socket. Model weights
//! are downloaded on purpose (`voxkit model install`) and are not embedded.

pub mod audio;
pub mod chunks;
pub mod cjk;
pub mod convert;
pub mod echo;
pub mod engine;
pub mod english_casing;
pub mod gpu_health;
pub mod hf_endpoint;
pub mod lifecycle;
pub mod models;
pub mod models_ctl;
pub mod pause;
pub mod pause_casing;
pub mod protocol;
pub mod server;
pub mod translate;
pub mod vad;
pub mod vocab;

pub use models::{default_socket, default_store};
