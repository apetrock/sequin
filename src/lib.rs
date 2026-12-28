//! Implicit minimal, Willmore/biharmonic Dupin, and knotted magnetic scalar fields.
//!
//! Named for **Carlo H. Séquin** (b. 1941), UC Berkeley EECS professor emeritus, sculptor, and
//! computer graphics pioneer celebrated for *SeifertView*, minimal-surface sculptures, and knot
//! visualization — focusing here purely on **computing** the implicit coverage fields
//! (no `asawa` mesh surgery, no streamlines; pair with `lipchitz` to extract isosurfaces).

pub mod biharmonic_solver;
pub mod clebsch;
pub mod curve;
pub mod dual_bundle;
pub mod dupin;
pub mod kernels;
pub mod local_fit;
pub mod magnetic;
pub mod mobius_cocycle;
pub mod plucker;
pub mod probes;
pub mod quadrature;
pub mod seifert;

pub use biharmonic_solver::{BiharmonicSolveStats, BiharmonicSolverMode};

pub use clebsch::{ClebschHopfConfig, ClebschHopfField};
pub use curve::CurveComponents;
pub use dual_bundle::{
    BiharmonicScalarField, DualBundleConfig, DualBundleField, DualBundleSample, RectifyingClosure,
};
pub use dupin::{
    eval_screened_bih_kernel, DupinField, DupinFieldConfig, DupinFieldMode, DupinSample,
    WillmoreConfig,
};
pub use kernels::{
    BiharmonicQuadrupoleKernel, ClebschThetaGradKernel, LieDipoleKernel, MagneticBJacKernel,
    MagneticNegPhiGradKernel, MagneticPhiBKernel, MobiusFrameGradKernel, MobiusFrameMeanKernel,
    MobiusSheetPass1Kernel, MobiusSheetPass2Kernel, PluckerIncoherenceKernel, PluckerSaddleKernel,
    PluckerWebKernel, ShepardQuadricKernel,
};
pub use local_fit::{
    build_local_fit, build_loop_topology, solve_cyclic_tridiag3, LieDipoleParams, LocalFitConfig,
    LocalFitResult, LocalFitShape,
};
pub use magnetic::{
    antipodal_half_omega, phase_color, MagneticEnvelopeConfig, MagneticEnvelopeField,
};
pub use mobius_cocycle::{
    quat_from_axis_angle, rotate_local_frame_dir, MobiusCocycleConfig, MobiusCocycleField,
};
pub use plucker::{PluckerField, PluckerFieldConfig};
pub use probes::{
    build_rolling_probes, collect_farfield_sites, mobius_boost, FarProbe, FarfieldGeom,
    FarfieldShape, ProbeConfig,
};
pub use seifert::{seifert_intensity_color, SeifertField, SeifertFieldConfig};
