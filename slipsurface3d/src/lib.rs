//! SlipSurface3D — three-dimensional limit-equilibrium slope stability.
//!
//! Rust port of the Python `slipsurface3d` package.  The Method of Columns
//! discretises the sliding mass into vertical prisms and solves the usual
//! simplified and rigorous 3D limit-equilibrium equations.

pub mod analysis;
pub mod cross_section;
pub mod design;
pub mod exchange;
pub mod geometry;
pub mod lem;
pub mod loads;
pub mod materials;
pub mod optimizer;
pub mod porewater;
pub mod probabilistic;
pub mod project_examples;
pub mod project_import;
pub mod project_model;
pub mod report;
pub mod seepage;
pub mod seismic;
pub mod stages;

pub use project_model::{Project3D, ProjectSummary3D};

pub const APP_NAME: &str = "SlipSurface3D";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
