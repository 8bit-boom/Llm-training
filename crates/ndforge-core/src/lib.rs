//! ND Lore Forge core: everything that is not the window. Training bundles (`bundle`, `diff`), projects (`project`), app settings
//! (`settings`) and the instruction texts (`help`). No GUI or GPU code lives here, so it builds and tests anywhere.

pub mod bundle;
pub mod dataset;
pub mod diagnose;
pub mod diff;
pub mod envmgr;
pub mod evaluate;
pub mod error;
pub mod export;
pub mod fsx;
pub mod general;
pub mod help;
pub mod instance;
pub mod model;
pub mod notify;
pub mod paths;
pub mod power;
pub mod preflight;
pub mod project;
pub mod queue;
pub mod secrets;
pub mod remote;
pub mod reshape;
pub mod train;
pub mod sample;
pub mod teacher;
pub mod timing;
pub mod unsloth;
pub mod update;
pub mod vllm;
pub mod vllm_image;
pub mod release_watch;
pub mod winhints;
pub mod vllm_plan;
pub mod settings;
pub mod storage;
pub mod memory;
pub mod tune;

pub use error::{Error, Result};
