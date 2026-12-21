//! Plücker ruled / hyperbolic saddle line-congruence field (`w_plucker` `K_n + K_b`,
//! `docs/TODO.md` §33) built over smoothed Darboux frames `(T_j, n_j, b_j)`.

use arp::{CovDirTree, Vec3};
use calder::kernel::{CovDirPolicy, SourceHierarchy};
use crate::curve::CurveComponents;

use crate::kernels::{PluckerIncoherenceKernel, PluckerSaddleKernel, PluckerWebKernel};
use crate::local_fit::{build_local_fit, LocalFitConfig};
use crate::quadrature::{CurveQuadSamples, FrameLeaf, FrameMomentOp};

/// Configuration for [`PluckerField`].
#[derive(Clone, Copy, Debug)]
pub struct PluckerFieldConfig {
    /// Minimum core regularization radius `a` in `s = |d|^2 + a^2` (clamped upward to `0.75 * mean_edge_len`).
    pub core_a: f64,
    /// Shepard weighting exponent `p` in `w_j = l_j * s_j^{-p/2}` for the saddle congruence.
    pub shepard_p: f64,
    /// Spatial Barnes–Hut opening angle for `arp::CovDirTree<1>` (`<= 0` for exact leaf sum).
    pub bh_eps: f64,
    /// Directional cone opening width `r_T = 2 sin(θ/2)` for `arp::CovDirTree<1>`.
    pub cone_eps: f64,
    /// Fraction of `max |S_Pl|` used for the paired hyperbolic saddle sheets `S_Pl = ±c`.
    pub saddle_iso_frac: f64,
    /// Quantile isovalue for the closed Plücker line-congruence web `Φ_Pl = iso`.
    pub web_quantile: f64,
    /// Local frame fit config (defaults to `LieDipole` matching `DupinField`).
    pub local_fit: LocalFitConfig,
}

impl Default for PluckerFieldConfig {
    fn default() -> Self {
        Self {
            core_a: 0.08,
            shepard_p: 3.0,
            bh_eps: 0.25,
            cone_eps: 0.45,
            saddle_iso_frac: 0.22,
            web_quantile: 0.90,
            local_fit: LocalFitConfig::default(),
        }
    }
}

/// Plücker ruled / saddle line-congruence field evaluated hierarchically over 3-point
/// Gauss–Legendre edge quadrature via `calder::SourceHierarchy<CovDirTree<1>, FrameMomentOp>`.
#[derive(Clone, Debug)]
pub struct PluckerField {
    pub pts: Vec<Vec3<f64>>,
    pub em: Vec<Vec3<f64>>,
    pub et: Vec<Vec3<f64>>,
    pub en: Vec<Vec3<f64>>,
    pub eb: Vec<Vec3<f64>>,
    pub ew: Vec<f64>,
    pub core_a: f64,
    pub core_a2: f64,
    pub shepard_p: f64,
    pub bh_eps: f64,
    pub cone_eps: f64,
    pub saddle_iso_frac: f64,
    pub web_quantile: f64,
    pub knot_r_rms: f64,
    hier: SourceHierarchy<CovDirTree<1, f64>, FrameMomentOp>,
}

impl PluckerField {
    /// Build a [`PluckerField`] from packed closed loops using `build_local_fit` frames,
    /// 3-point Gauss–Legendre edge quadrature, and `arp::CovDirTree<1>`.
    pub fn build(
        pts: &[Vec3<f64>],
        comps: Option<&CurveComponents>,
        cfg: &PluckerFieldConfig,
    ) -> Self {
        let n = pts.len();
        let resolved = comps.cloned().unwrap_or_else(|| CurveComponents::single(n));
        let lf = build_local_fit(pts, &resolved, &cfg.local_fit, cfg.core_a);
        let samples = CurveQuadSamples::from_frames(pts, &lf.nxt, &lf.n_in, &lf.bitangents);
        let m = samples.len();
        let adj: Vec<usize> = (0..m).collect();
        let tree =
            CovDirTree::<1, f64>::from_simplices_with_dir(samples.pos.clone(), adj, |idx, _| {
                samples.t[idx]
            });
        let leaves: Vec<FrameLeaf> = (0..m)
            .map(|i| FrameLeaf {
                pos: samples.pos[i],
                t: samples.t[i],
                n: samples.n[i],
                b: samples.b[i],
                w: samples.w[i],
            })
            .collect();
        let hier = SourceHierarchy::<CovDirTree<1, f64>, FrameMomentOp>::from_orig(tree, &leaves);
        let core_a_eff = cfg.core_a.max(0.75 * samples.mean_edge_len);

        Self {
            pts: pts.to_vec(),
            em: samples.pos,
            et: samples.t,
            en: samples.n,
            eb: samples.b,
            ew: samples.w,
            core_a: core_a_eff,
            core_a2: core_a_eff * core_a_eff,
            shepard_p: cfg.shepard_p,
            bh_eps: cfg.bh_eps,
            cone_eps: cfg.cone_eps,
            saddle_iso_frac: cfg.saddle_iso_frac,
            web_quantile: cfg.web_quantile,
            knot_r_rms: lf.knot_r_rms,
            hier,
        }
    }

    #[inline]
    fn policy(&self) -> CovDirPolicy<f64> {
        CovDirPolicy::from_eps(self.bh_eps, self.cone_eps)
    }

    /// Closed Plücker line-congruence density `(-Φ_Pl(q), ∇(-Φ_Pl)(q))`, where
    /// `Φ_Pl(q) = Σ l_j |d_j × T_j|^2 / (|d_j|^2 + a^2)^2` (`< -iso` inside, `> -iso` outside).
    pub fn eval_neg_web_and_grad(&self, q: Vec3<f64>) -> (f64, Vec3<f64>) {
        let kernel = PluckerWebKernel {
            core_a2: self.core_a2,
        };
        let (phi, grad) = self.hier.eval(&kernel, &self.policy(), &q).0;
        (-phi, -grad)
    }

    /// Hyperbolic ruled saddle congruence `(S_Pl(q), ∇S_Pl(q))`:
    /// `S_Pl(q) = Σ w_j [2 (n_j·d_j)(b_j·d_j) / s_j] / Σ w_j`.
    pub fn eval_saddle_and_grad(&self, q: Vec3<f64>) -> (f64, Vec3<f64>) {
        let kernel = PluckerSaddleKernel {
            core_a2: self.core_a2,
            shepard_p: self.shepard_p,
        };
        let (w_sum, dw_sum, n_sum, dn_sum) = self.hier.eval(&kernel, &self.policy(), &q).0;
        if w_sum <= 1e-30 {
            return (0.0, Vec3::ZERO);
        }
        let inv_w = 1.0 / w_sum;
        let val = n_sum * inv_w;
        let grad = (dn_sum - dw_sum * val) * inv_w;
        (val, grad)
    }

    /// Plücker Gram incoherence `1 - ½ (||n̄(q)||² + ||b̄(q)||²) ∈ [0, 1]` using the Möbius-reflected
    /// frame normals matching `gabo::conformal_unified`'s `K_n + K_b` term.
    pub fn eval_gram_incoherence(&self, q: Vec3<f64>) -> f64 {
        let kernel = PluckerIncoherenceKernel {
            core_a2: self.core_a2,
            shepard_p: self.shepard_p,
        };
        let (w_sum, mut n_bar, mut b_bar) = self.hier.eval(&kernel, &self.policy(), &q).0;
        if w_sum <= 1e-30 {
            return 0.0;
        }
        let inv_w = 1.0 / w_sum;
        n_bar *= inv_w;
        b_bar *= inv_w;
        (1.0 - 0.5 * (n_bar.norm_sq() + b_bar.norm_sq())).clamp(0.0, 1.0)
    }

    /// Suggested padded bounding box covering the curve.
    pub fn suggested_extents(&self, pad_frac: f64) -> [f64; 6] {
        let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &p in &self.pts {
            for d in 0..3 {
                bmin[d] = bmin[d].min(p[d]);
                bmax[d] = bmax[d].max(p[d]);
            }
        }
        let span = bmax - bmin;
        let max_span = span[0].max(span[1]).max(span[2]).max(1e-3);
        let pad = pad_frac.max(0.0) * max_span;
        [
            bmin[0] - pad,
            bmin[1] - pad,
            bmin[2] - pad,
            bmax[0] + pad,
            bmax[1] + pad,
            bmax[2] + pad,
        ]
    }

    /// Quantile isovalue `iso > 0` for the closed Plücker web `Φ_Pl = iso`.
    pub fn resolve_web_iso(&self, extents: &[f64; 6], grid_n: usize) -> f64 {
        let n = grid_n.clamp(8, 64);
        let step = [
            (extents[3] - extents[0]) / ((n - 1) as f64),
            (extents[4] - extents[1]) / ((n - 1) as f64),
            (extents[5] - extents[2]) / ((n - 1) as f64),
        ];
        let mut vals = Vec::with_capacity(n * n * n);
        for iz in 0..n {
            let z = extents[2] + (iz as f64) * step[2];
            for iy in 0..n {
                let y = extents[1] + (iy as f64) * step[1];
                for ix in 0..n {
                    let x = extents[0] + (ix as f64) * step[0];
                    vals.push(-self.eval_neg_web_and_grad(Vec3::new(x, y, z)).0);
                }
            }
        }
        let q = self.web_quantile.clamp(0.5, 0.995);
        let qidx = ((q * ((vals.len() - 1) as f64)) as usize).min(vals.len() - 1);
        vals.select_nth_unstable_by(qidx, |a, b| a.total_cmp(b));
        vals[qidx]
    }

    /// Positive threshold `c > 0` for the paired hyperbolic saddle sheets `S_Pl = ±c`.
    pub fn resolve_saddle_iso(&self, extents: &[f64; 6], grid_n: usize) -> f64 {
        let n = grid_n.clamp(8, 64);
        let step = [
            (extents[3] - extents[0]) / ((n - 1) as f64),
            (extents[4] - extents[1]) / ((n - 1) as f64),
            (extents[5] - extents[2]) / ((n - 1) as f64),
        ];
        let mut max_abs = 0.0_f64;
        for iz in 0..n {
            let z = extents[2] + (iz as f64) * step[2];
            for iy in 0..n {
                let y = extents[1] + (iy as f64) * step[1];
                for ix in 0..n {
                    let x = extents[0] + (ix as f64) * step[0];
                    let s = self.eval_saddle_and_grad(Vec3::new(x, y, z)).0.abs();
                    if s > max_abs {
                        max_abs = s;
                    }
                }
            }
        }
        (self.saddle_iso_frac.clamp(0.05, 0.8) * max_abs).max(1e-4)
    }

    /// Generate seed points on `{Φ_Pl(q) = iso}`, bracketing outward from the peak radius.
    pub fn seed_points_for_web(&self, iso: f64) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.em.len() / 16).max(1);
        let r_peak = (0.85 * self.core_a).max(0.04);
        for i in (0..self.em.len()).step_by(stride) {
            let p = self.em[i];
            let n = self.en[i];
            let b = self.eb[i];
            for dir in [n, -n, b, -b] {
                let mut prev_r = r_peak;
                let mut prev_v = -self.eval_neg_web_and_grad(p + dir * prev_r).0;
                let mut found = None;
                for step in 1..22 {
                    let r = r_peak + 0.08 * (step as f64);
                    let v = -self.eval_neg_web_and_grad(p + dir * r).0;
                    if (prev_v >= iso && v <= iso) || (prev_v <= iso && v >= iso) {
                        found = Some((prev_r, r, prev_v >= iso));
                        break;
                    }
                    prev_r = r;
                    prev_v = v;
                }
                if let Some((mut lo, mut hi, dec)) = found {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        let v = -self.eval_neg_web_and_grad(p + dir * mid).0;
                        if (dec && v > iso) || (!dec && v < iso) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    seeds.push(p + dir * (0.5 * (lo + hi)));
                    break;
                }
            }
        }
        seeds
    }

    /// Generate seed points on the hyperbolic saddle sheet `{sign * S_Pl(q) = iso_abs}` along
    /// the diagonal rays `±(n ± b) / √2` around the knot.
    pub fn seed_points_for_saddle(&self, iso_abs: f64, sign: f64) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.em.len() / 20).max(1);
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let sgn = if sign >= 0.0 { 1.0 } else { -1.0 };
        for i in (0..self.em.len()).step_by(stride) {
            let p = self.em[i];
            let n = self.en[i];
            let b = self.eb[i];
            let dirs = if sgn > 0.0 {
                [(n + b) * inv_s2, -(n + b) * inv_s2]
            } else {
                [(n - b) * inv_s2, -(n - b) * inv_s2]
            };
            for dir in dirs {
                let mut prev_r = 0.04;
                let mut prev_v = sgn * self.eval_saddle_and_grad(p + dir * prev_r).0;
                let mut found = None;
                for step in 1..20 {
                    let r = 0.04 + 0.07 * (step as f64);
                    let v = sgn * self.eval_saddle_and_grad(p + dir * r).0;
                    if (prev_v <= iso_abs && v >= iso_abs) || (prev_v >= iso_abs && v <= iso_abs) {
                        found = Some((prev_r, r, prev_v >= iso_abs));
                        break;
                    }
                    prev_r = r;
                    prev_v = v;
                }
                if let Some((mut lo, mut hi, dec)) = found {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        let v = sgn * self.eval_saddle_and_grad(p + dir * mid).0;
                        if (dec && v > iso_abs) || (!dec && v < iso_abs) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    seeds.push(p + dir * (0.5 * (lo + hi)));
                }
            }
        }
        seeds
    }

    /// Cool slate-indigo (`0`) to warm rose-crimson (`1`) colormap for Plücker Gram incoherence.
    #[inline]
    pub fn color_from_incoherence(inc: f64) -> [f64; 3] {
        let u = inc.clamp(0.0, 1.0);
        [
            0.22 + 0.68 * u,
            0.30 + 0.14 * (1.0 - (2.0 * u - 1.0).abs()) - 0.10 * u,
            0.62 * (1.0 - u) + 0.24 * u,
        ]
    }
}
