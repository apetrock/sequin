//! Harmonic Seifert surface field `Ω(x) ≡ φ₀ (mod 4π)` computed from the boundary-only
//! antipodal half-solid-angle `½Ω(x) mod 2π` and colored by Biot–Savart intensity `|B(x)|`
//! (ported from `gaudi/albers/knot_lightfield_mc.hpp:3280-3385`).

use std::f64::consts::PI;

use arp::Vec3;
use crate::curve::CurveComponents;

use crate::magnetic::{antipodal_half_omega, MagneticEnvelopeConfig, MagneticEnvelopeField};

/// Luminous teal-cyan / warm-amber colormap for `|B(x)|` intensity on Seifert sheets,
/// matching `knot_lightfield_mc.hpp:362-376`.
#[inline]
pub fn seifert_intensity_color(norm_intensity: f64, second_sheet: bool) -> [f64; 3] {
    let u = norm_intensity.clamp(0.0, 1.0);
    if !second_sheet {
        [
            (0.08 + 0.85 * u * u).clamp(0.0, 1.0),
            (0.35 + 0.60 * u.sqrt()).clamp(0.0, 1.0),
            (0.58 + 0.38 * (1.0 - 0.3 * u)).clamp(0.0, 1.0),
        ]
    } else {
        [
            (0.55 + 0.43 * u.sqrt()).clamp(0.0, 1.0),
            (0.28 + 0.58 * u).clamp(0.0, 1.0),
            (0.10 + 0.45 * u * u).clamp(0.0, 1.0),
        ]
    }
}

/// Configuration for [`SeifertField`].
#[derive(Clone, Copy, Debug)]
pub struct SeifertFieldConfig {
    /// Primary Seifert level-set angle `φ₀ ∈ [0, 4π)`.
    pub phase_offset: f64,
    /// Biot–Savart core regularization radius used for intensity coloring.
    pub core_a: f64,
    /// Barnes–Hut opening angle (`<= 0` uses exact dense summation).
    pub bh_eps: f64,
    /// Gain factor inside `log1p(gain * |B| / b_ref) / log(4)`.
    pub color_gain: f64,
}

impl Default for SeifertFieldConfig {
    fn default() -> Self {
        Self {
            phase_offset: 2.0 * PI,
            core_a: 0.055,
            bh_eps: 0.25,
            color_gain: 1.4,
        }
    }
}

/// Boundary-only harmonic Seifert surface field `Ω(x) ≡ φ₀ (mod 4π)` paired with `|B(x)|`
/// intensity coloring. Extract sheets via `lipchitz::extract_branch_cut_surface`.
#[derive(Clone, Debug)]
pub struct SeifertField {
    pub pts: Vec<Vec3<f64>>,
    pub mag: MagneticEnvelopeField,
    pub phase_offset: f64,
    pub color_gain: f64,
}

impl SeifertField {
    pub fn build(
        pts: &[Vec3<f64>],
        comps: Option<&CurveComponents>,
        cfg: &SeifertFieldConfig,
    ) -> Self {
        let mcfg = MagneticEnvelopeConfig {
            core_a: cfg.core_a,
            bh_eps: cfg.bh_eps,
            color_gain: cfg.color_gain,
            ..MagneticEnvelopeConfig::default()
        };
        let mag = MagneticEnvelopeField::build(pts, comps, &mcfg);
        Self {
            pts: pts.to_vec(),
            mag,
            phase_offset: cfg.phase_offset,
            color_gain: cfg.color_gain,
        }
    }

    /// Shifted half-solid-angle `α(p) = ½(Ω(p) − φ₀) (mod 2π)`.
    #[inline]
    pub fn eval_half_angle(&self, p: Vec3<f64>, phi0: f64) -> f64 {
        antipodal_half_omega(p, &self.mag.segs) - 0.5 * phi0
    }

    /// Evaluate `(sin α, cos α)` for branch-cut-aware marching tetrahedra.
    #[inline]
    pub fn eval_sin_cos(&self, p: Vec3<f64>, phi0: f64) -> (f64, f64) {
        let a = self.eval_half_angle(p, phi0);
        (a.sin(), a.cos())
    }

    /// Regularized Biot–Savart intensity `|B(p)|` used for luminous sheet shading.
    #[inline]
    pub fn eval_bmag(&self, p: Vec3<f64>) -> f64 {
        self.mag.eval_phi_and_b(p).1.norm()
    }

    /// Logarithmic `|B|` color matching `knot_lightfield_mc.hpp:3294-3297`.
    #[inline]
    pub fn color_from_bmag(&self, bmag: f64, b_ref: f64, second_sheet: bool) -> [f64; 3] {
        let intensity = (1.0 + self.color_gain * bmag / b_ref.max(1e-6)).ln() / 4.0_f64.ln();
        seifert_intensity_color(intensity, second_sheet)
    }

    /// Bounding box around the knot curve padded by `pad_frac * bbox_diag.max(1.0)`.
    pub fn suggested_extents(&self, pad_frac: f64) -> [f64; 6] {
        if self.pts.is_empty() {
            return [-2.0, -2.0, -2.0, 2.0, 2.0, 2.0];
        }
        let mut bmin = self.pts[0];
        let mut bmax = self.pts[0];
        for &p in &self.pts[1..] {
            for d in 0..3 {
                if p[d] < bmin[d] {
                    bmin[d] = p[d];
                }
                if p[d] > bmax[d] {
                    bmax[d] = p[d];
                }
            }
        }
        let diag = (bmax - bmin).norm().max(1.0);
        let pad = pad_frac.max(0.0) * diag;
        [
            bmin[0] - pad,
            bmin[1] - pad,
            bmin[2] - pad,
            bmax[0] + pad,
            bmax[1] + pad,
            bmax[2] + pad,
        ]
    }
}
