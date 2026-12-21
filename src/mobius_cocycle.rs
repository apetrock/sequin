//! Möbius quaternion-cocycle coherence and medial singular-locus field (`w_mobius` `‖Q_ij‖²`,
//! `docs/TODO.md` §33) built over smoothed Darboux frames `(T_j, n_j, b_j)`.

use arp::{CovDirTree, Vec3};
use calder::kernel::{CovDirPolicy, SourceHierarchy};
use crate::curve::CurveComponents;

use crate::kernels::{
    MobiusFrameGradKernel, MobiusFrameMeanKernel, MobiusSheetPass1Kernel, MobiusSheetPass2Kernel,
};
use crate::local_fit::{build_local_fit, LocalFitConfig};
use crate::quadrature::{CurveQuadSamples, FrameLeaf, FrameMomentOp};

/// Normalize a `[x, y, z, w]` quaternion and rotate `base_local` (`[v_T, v_n, v_b]`) to a unit
/// local Darboux direction.
pub fn rotate_local_frame_dir(q_xyzw: [f64; 4], base_local: [f64; 3]) -> [f64; 3] {
    let n2 = q_xyzw[0] * q_xyzw[0]
        + q_xyzw[1] * q_xyzw[1]
        + q_xyzw[2] * q_xyzw[2]
        + q_xyzw[3] * q_xyzw[3];
    let (qx, qy, qz, qw) = if n2 > 1e-30 && n2.is_finite() {
        let inv = 1.0 / n2.sqrt();
        (q_xyzw[0] * inv, q_xyzw[1] * inv, q_xyzw[2] * inv, q_xyzw[3] * inv)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let [vx, vy, vz] = base_local;
    let tx = 2.0 * (qy * vz - qz * vy);
    let ty = 2.0 * (qz * vx - qx * vz);
    let tz = 2.0 * (qx * vy - qy * vx);
    let rx = vx + qw * tx + (qy * tz - qz * ty);
    let ry = vy + qw * ty + (qz * tx - qx * tz);
    let rz = vz + qw * tz + (qx * ty - qy * tx);
    let rn = (rx * rx + ry * ry + rz * rz).sqrt();
    if rn > 1e-12 && rn.is_finite() {
        [rx / rn, ry / rn, rz / rn]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Build a unit `[x, y, z, w]` quaternion from an axis and angle in radians.
pub fn quat_from_axis_angle(axis: [f64; 3], angle_rad: f64) -> [f64; 4] {
    let an = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if an <= 1e-15 || !an.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let half = 0.5 * angle_rad;
    let s = half.sin() / an;
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

/// Horn's 4×4 Davenport matrix max eigenvector for `M̄ = [t_bar, n_bar, b_bar]` (columns).
/// Returns `(q_xyzw, eigengap_01)` where `eigengap_01 = ((λ₁ - λ₂) / 3).clamp(0, 1)`.
fn horn_max_eigenvector(m_cols: [Vec3<f64>; 3]) -> ([f64; 4], f64) {
    let m00 = m_cols[0][0];
    let m10 = m_cols[0][1];
    let m20 = m_cols[0][2];
    let m01 = m_cols[1][0];
    let m11 = m_cols[1][1];
    let m21 = m_cols[1][2];
    let m02 = m_cols[2][0];
    let m12 = m_cols[2][1];
    let m22 = m_cols[2][2];

    let mut a = [
        [m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01],
        [m21 - m12, m00 - m11 - m22, m01 + m10, m02 + m20],
        [m02 - m20, m01 + m10, -m00 + m11 - m22, m12 + m21],
        [m10 - m01, m02 + m20, m12 + m21, -m00 - m11 + m22],
    ];
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..20 {
        let mut max_off = 0.0_f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }

    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let k0 = order[0];
    let k1 = order[1];
    let gap = ((a[k0][k0] - a[k1][k1]) / 3.0).clamp(0.0, 1.0);
    // v columns are [w, x, y, z]; return [x, y, z, w].
    let mut w = v[0][k0];
    let mut x = v[1][k0];
    let mut y = v[2][k0];
    let mut z = v[3][k0];
    let n = (w * w + x * x + y * y + z * z).sqrt();
    if n > 1e-15 && n.is_finite() {
        let inv = 1.0 / n;
        w *= inv;
        x *= inv;
        y *= inv;
        z *= inv;
    } else {
        return ([0.0, 0.0, 0.0, 1.0], 0.0);
    }
    ([x, y, z, w], gap)
}

#[inline]
fn normalize_dir3(dir: [f64; 3]) -> [f64; 3] {
    let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if n > 1e-15 && n.is_finite() {
        [dir[0] / n, dir[1] / n, dir[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Configuration for [`MobiusCocycleField`].
#[derive(Clone, Copy, Debug)]
pub struct MobiusCocycleConfig {
    /// Minimum core regularization radius `a` in `s = |d|^2 + a^2` (clamped upward to `0.75 * mean_edge_len`).
    pub core_a: f64,
    /// Shepard weighting exponent `p` in `w_j = l_j * s_j^{-p/2}`.
    pub shepard_p: f64,
    /// Spatial Barnes–Hut opening angle for `arp::CovDirTree<1>` (`<= 0` for exact leaf sum).
    pub bh_eps: f64,
    /// Directional cone opening width `r_T = 2 sin(θ/2)` for `arp::CovDirTree<1>`.
    pub cone_eps: f64,
    /// Quantile isovalue for the compact medial singular-locus shell `E_Mob = W * M_Mob = iso`.
    pub medial_quantile: f64,
    /// Dimensionless cocycle defect threshold `M_Mob = 1 - C_Mob = iso`.
    pub coherence_iso: f64,
    /// Local frame fit config (defaults to `LieDipole` matching `DupinField` & `PluckerField`).
    pub local_fit: LocalFitConfig,
}

impl Default for MobiusCocycleConfig {
    fn default() -> Self {
        Self {
            core_a: 0.08,
            shepard_p: 3.0,
            bh_eps: 0.25,
            cone_eps: 0.45,
            medial_quantile: 0.91,
            coherence_iso: 0.32,
            local_fit: LocalFitConfig::default(),
        }
    }
}

/// Möbius-reflected proper `SO(3)` frame-cocycle defect and medial singular-locus field
/// evaluated hierarchically over 3-point Gauss–Legendre edge quadrature via `arp::CovDirTree<1>`.
#[derive(Clone, Debug)]
pub struct MobiusCocycleField {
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
    pub medial_quantile: f64,
    pub coherence_iso: f64,
    pub knot_r_rms: f64,
    hier: SourceHierarchy<CovDirTree<1, f64>, FrameMomentOp>,
}

impl MobiusCocycleField {
    /// Build a [`MobiusCocycleField`] from packed closed loops using `build_local_fit` frames,
    /// 3-point Gauss–Legendre edge quadrature, and `calder::SourceHierarchy<CovDirTree<1>>`.
    pub fn build(
        pts: &[Vec3<f64>],
        comps: Option<&CurveComponents>,
        cfg: &MobiusCocycleConfig,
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
            medial_quantile: cfg.medial_quantile,
            coherence_iso: cfg.coherence_iso,
            knot_r_rms: lf.knot_r_rms,
            hier,
        }
    }

    #[inline]
    fn policy(&self) -> CovDirPolicy<f64> {
        CovDirPolicy::from_eps(self.bh_eps, self.cone_eps)
    }

    /// Evaluate `(W, M_Mob, ∇W, ∇M_Mob)` where `M_Mob = 1 - ⅓(‖T̄‖² + ‖n̄‖² + ‖b̄‖²) ∈ [0, 1]`.
    fn eval_core(&self, q: Vec3<f64>) -> (f64, f64, Vec3<f64>, Vec3<f64>) {
        let policy = self.policy();
        let mean_kernel = MobiusFrameMeanKernel {
            core_a2: self.core_a2,
            shepard_p: self.shepard_p,
        };
        let (w_sum, t_sum, n_sum, b_sum) = self.hier.eval(&mean_kernel, &policy, &q).0;
        if w_sum <= 1e-30 {
            return (0.0, 0.0, Vec3::ZERO, Vec3::ZERO);
        }

        let inv_w = 1.0 / w_sum;
        let t_bar = t_sum * inv_w;
        let n_bar = n_sum * inv_w;
        let b_bar = b_sum * inv_w;
        let coh = (t_bar.norm_sq() + n_bar.norm_sq() + b_bar.norm_sq()) / 3.0;
        let defect = (1.0 - coh).clamp(0.0, 1.0);

        let grad_kernel = MobiusFrameGradKernel {
            core_a2: self.core_a2,
            shepard_p: self.shepard_p,
            t_bar,
            n_bar,
            b_bar,
        };
        let (dw_sum, g_coh_acc) = self.hier.eval(&grad_kernel, &policy, &q).0;
        let grad_defect = g_coh_acc * (-2.0 * inv_w / 3.0);
        (w_sum, defect, dw_sum, grad_defect)
    }

    /// Dimensionless Möbius quaternion-cocycle defect `M_Mob(q) ∈ [0, 1]` and exact gradient.
    pub fn eval_defect_and_grad(&self, q: Vec3<f64>) -> (f64, Vec3<f64>) {
        let (_, m, _, gm) = self.eval_core(q);
        (m, gm)
    }

    /// Compact medial singular-locus field `(-E_Mob(q), ∇(-E_Mob)(q))`, where
    /// `E_Mob(q) = W(q) * M_Mob(q)` (`< -iso` inside the medial singular locus).
    pub fn eval_neg_medial_and_grad(&self, q: Vec3<f64>) -> (f64, Vec3<f64>) {
        let (w, m, gw, gm) = self.eval_core(q);
        (-(w * m), -(gw * m + gm * w))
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

    /// Quantile isovalue `iso > 0` for the medial singular-locus shell `E_Mob = iso`.
    pub fn resolve_medial_iso(&self, extents: &[f64; 6], grid_n: usize) -> f64 {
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
                    vals.push(-self.eval_neg_medial_and_grad(Vec3::new(x, y, z)).0);
                }
            }
        }
        let q = self.medial_quantile.clamp(0.5, 0.995);
        let qidx = ((q * ((vals.len() - 1) as f64)) as usize).min(vals.len() - 1);
        vals.select_nth_unstable_by(qidx, |a, b| a.total_cmp(b));
        vals[qidx]
    }

    /// Combine outward curve-ray bracketing and coarse-grid crossing detection so disconnected
    /// interior medial cavities are seeded reliably.
    pub fn seed_points_for_medial(
        &self,
        iso: f64,
        extents: &[f64; 6],
        grid_n: usize,
    ) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.em.len() / 16).max(1);
        let r_start = (0.75 * self.core_a).max(0.03);
        for i in (0..self.em.len()).step_by(stride) {
            let p = self.em[i];
            let n = self.en[i];
            let b = self.eb[i];
            for dir in [n, -n, b, -b] {
                let mut prev_r = r_start;
                let mut prev_v = -self.eval_neg_medial_and_grad(p + dir * prev_r).0;
                let mut found = None;
                for step in 1..20 {
                    let r = r_start + 0.08 * (step as f64);
                    let v = -self.eval_neg_medial_and_grad(p + dir * r).0;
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
                        let v = -self.eval_neg_medial_and_grad(p + dir * mid).0;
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

        // Coarse-grid sign-change midpoints to catch interior medial pockets.
        let gn = grid_n.clamp(8, 24);
        let step = [
            (extents[3] - extents[0]) / ((gn - 1) as f64),
            (extents[4] - extents[1]) / ((gn - 1) as f64),
            (extents[5] - extents[2]) / ((gn - 1) as f64),
        ];
        let idx = |ix: usize, iy: usize, iz: usize| -> usize { (iz * gn + iy) * gn + ix };
        let mut grid = vec![0.0; gn * gn * gn];
        for iz in 0..gn {
            let z = extents[2] + (iz as f64) * step[2];
            for iy in 0..gn {
                let y = extents[1] + (iy as f64) * step[1];
                for ix in 0..gn {
                    let x = extents[0] + (ix as f64) * step[0];
                    grid[idx(ix, iy, iz)] =
                        -self.eval_neg_medial_and_grad(Vec3::new(x, y, z)).0 - iso;
                }
            }
        }
        let max_extra = 24usize;
        let mut added = 0usize;
        for iz in 0..(gn - 1) {
            for iy in 0..(gn - 1) {
                for ix in 0..(gn - 1) {
                    if added >= max_extra {
                        break;
                    }
                    let v0 = grid[idx(ix, iy, iz)];
                    let vx = grid[idx(ix + 1, iy, iz)];
                    if (v0 < 0.0) != (vx < 0.0) {
                        let t = (v0 / (v0 - vx)).clamp(0.0, 1.0);
                        seeds.push(Vec3::new(
                            extents[0] + ((ix as f64) + t) * step[0],
                            extents[1] + (iy as f64) * step[1],
                            extents[2] + (iz as f64) * step[2],
                        ));
                        added += 1;
                    }
                }
            }
        }
        seeds
    }

    /// Generate seed points on the dimensionless cocycle defect shell `{M_Mob(q) = iso}`.
    pub fn seed_points_for_defect(&self, iso: f64) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.em.len() / 20).max(1);
        for i in (0..self.em.len()).step_by(stride) {
            let p = self.em[i];
            let n = self.en[i];
            let b = self.eb[i];
            for dir in [n, -n, b, -b] {
                let mut prev_r = 0.02;
                let mut prev_v = self.eval_defect_and_grad(p + dir * prev_r).0;
                let mut found = None;
                for step in 1..20 {
                    let r = 0.02 + 0.08 * (step as f64);
                    let v = self.eval_defect_and_grad(p + dir * r).0;
                    if prev_v < iso && v >= iso {
                        found = Some((prev_r, r));
                        break;
                    }
                    prev_r = r;
                    prev_v = v;
                }
                if let Some((mut lo, mut hi)) = found {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        if self.eval_defect_and_grad(p + dir * mid).0 < iso {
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

    /// Evaluate `(w_sum, [t_bar, n_bar, b_bar])` for the Shepard-averaged Möbius-reflected `SO(3)` frame.
    pub fn eval_frame_mean(&self, q: Vec3<f64>) -> (f64, [Vec3<f64>; 3]) {
        let kernel = MobiusFrameMeanKernel {
            core_a2: self.core_a2,
            shepard_p: self.shepard_p,
        };
        let (w_sum, t_sum, n_sum, b_sum) = self.hier.eval(&kernel, &self.policy(), &q).0;
        if w_sum <= 1e-30 {
            return (0.0, [Vec3::ZERO; 3]);
        }
        let inv_w = 1.0 / w_sum;
        (w_sum, [t_sum * inv_w, n_sum * inv_w, b_sum * inv_w])
    }

    /// Twist a local unit direction in the `(n, b)` normal plane around tangent `e_T`
    /// (`alpha = 0` → binormal `[0, 0, 1]`, `alpha = π/2` → normal `[0, 1, 0]`).
    #[inline]
    pub fn twist_dir_around_tangent(alpha_rad: f64) -> [f64; 3] {
        [0.0, alpha_rad.sin(), alpha_rad.cos()]
    }

    /// Evaluate the intrinsic, `SO(3)`-invariant Möbius quaternion sheet field
    /// `F(q) = (M̄(q) v₀) · d̄(q)` and its exact analytic gradient `∇F(q)`.
    ///
    /// Uses the `C^∞` singularity-free mollified Householder reflection
    /// `(|d|²/s) u - (2(u·d)/s) d` with `s = |d|² + core_a²` (no spurious zero cylinder
    /// and no `1/a_refl` vertex spike), evaluated via `calder::SourceHierarchy`.
    pub fn eval_sheet_and_grad(&self, q: Vec3<f64>, local_dir: [f64; 3]) -> (f64, Vec3<f64>) {
        let policy = self.policy();
        let dir = normalize_dir3(local_dir);
        let p1 = MobiusSheetPass1Kernel {
            core_a2: self.core_a2,
            shepard_p: self.shepard_p,
            dir,
        };
        let (w_sum, a_sum, d_sum) = self.hier.eval(&p1, &policy, &q).0;
        if w_sum <= 1e-30 {
            return (0.0, Vec3::ZERO);
        }

        let inv_w = 1.0 / w_sum;
        let v_bar = a_sum * inv_w;
        let d_bar = d_sum * inv_w;
        let f_val = v_bar.dot(d_bar);

        let p2 = MobiusSheetPass2Kernel {
            core_a2: self.core_a2,
            shepard_p: self.shepard_p,
            dir,
            v_bar,
            d_bar,
        };
        let (dw_sum, grad_a_dot_dbar, grad_d_dot_vbar) = self.hier.eval(&p2, &policy, &q).0;
        let grad_f = (grad_a_dot_dbar + grad_d_dot_vbar - dw_sum * (2.0 * f_val)) * inv_w;
        (f_val, grad_f)
    }

    /// Evaluate the intrinsic Möbius quaternion sheet for a base local direction rotated by
    /// unit quaternion `q_xyzw` (`[x, y, z, w]`).
    pub fn eval_sheet_quat_and_grad(
        &self,
        q: Vec3<f64>,
        q_xyzw: [f64; 4],
        base_local: [f64; 3],
    ) -> (f64, Vec3<f64>) {
        self.eval_sheet_and_grad(q, rotate_local_frame_dir(q_xyzw, base_local))
    }

    /// Seed zero crossings of `eval_sheet_and_grad(q, local_dir) = 0` using knot-ray bracketing
    /// plus a coarse 3D grid sign-change sweep.
    pub fn seed_points_for_sheet(
        &self,
        local_dir: [f64; 3],
        extents: &[f64; 6],
        grid_n: usize,
    ) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.em.len() / 24).max(1);
        for i in (0..self.em.len()).step_by(stride) {
            let p = self.em[i];
            let n = self.en[i];
            let b = self.eb[i];
            for dir in [n, -n, b, -b] {
                let mut prev_r = 0.03;
                let mut prev_v = self.eval_sheet_and_grad(p + dir * prev_r, local_dir).0;
                let mut found = None;
                for step in 1..20 {
                    let r = 0.03 + 0.08 * (step as f64);
                    let v = self.eval_sheet_and_grad(p + dir * r, local_dir).0;
                    if (prev_v <= 0.0 && v >= 0.0) || (prev_v >= 0.0 && v <= 0.0) {
                        found = Some((prev_r, r, prev_v >= 0.0));
                        break;
                    }
                    prev_r = r;
                    prev_v = v;
                }
                if let Some((mut lo, mut hi, dec)) = found {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        let v = self.eval_sheet_and_grad(p + dir * mid, local_dir).0;
                        if (dec && v > 0.0) || (!dec && v < 0.0) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    seeds.push(p + dir * (0.5 * (lo + hi)));
                }
            }
        }

        // Coarse-grid edge crossings to catch detached interior/exterior sheets.
        let gn = grid_n.clamp(10, 24);
        let step = [
            (extents[3] - extents[0]) / ((gn - 1) as f64),
            (extents[4] - extents[1]) / ((gn - 1) as f64),
            (extents[5] - extents[2]) / ((gn - 1) as f64),
        ];
        let idx = |ix: usize, iy: usize, iz: usize| -> usize { (iz * gn + iy) * gn + ix };
        let mut grid = vec![0.0; gn * gn * gn];
        for iz in 0..gn {
            let z = extents[2] + (iz as f64) * step[2];
            for iy in 0..gn {
                let y = extents[1] + (iy as f64) * step[1];
                for ix in 0..gn {
                    let x = extents[0] + (ix as f64) * step[0];
                    grid[idx(ix, iy, iz)] = self
                        .eval_sheet_and_grad(Vec3::new(x, y, z), local_dir)
                        .0;
                }
            }
        }
        let max_extra = 48usize;
        let mut added = 0usize;
        'outer: for iz in 0..(gn - 1) {
            for iy in 0..(gn - 1) {
                for ix in 0..(gn - 1) {
                    let v0 = grid[idx(ix, iy, iz)];
                    for (dx, dy, dz) in [(1usize, 0usize, 0usize), (0, 1, 0), (0, 0, 1)] {
                        let v1 = grid[idx(ix + dx, iy + dy, iz + dz)];
                        if (v0 < 0.0) != (v1 < 0.0) {
                            let t = (v0 / (v0 - v1)).clamp(0.0, 1.0);
                            seeds.push(Vec3::new(
                                extents[0] + ((ix as f64) + t * (dx as f64)) * step[0],
                                extents[1] + ((iy as f64) + t * (dy as f64)) * step[1],
                                extents[2] + ((iz as f64) + t * (dz as f64)) * step[2],
                            ));
                            added += 1;
                            if added >= max_extra {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        seeds
    }

    /// Closest proper `SO(3)` unit quaternion `q̄(q)` (`[x, y, z, w]`) and normalized
    /// Horn eigengap `∈ [0, 1]` for the averaged Möbius-reflected frame `M̄(q)`.
    pub fn eval_quat_frame(&self, q: Vec3<f64>) -> ([f64; 4], f64) {
        let (w_sum, cols) = self.eval_frame_mean(q);
        if w_sum <= 1e-30 {
            return ([0.0, 0.0, 0.0, 1.0], 0.0);
        }
        horn_max_eigenvector(cols)
    }

    /// `±q̄`-invariant doubled-angle `(sin 2φ, cos 2φ)` for the `S³` equator branch-cut surface
    /// `Im(q̄(q) q_twist⁻¹) · u₀ = 0` (`|Re(q̄(q) q_twist⁻¹)| > 0`), ready for
    /// `lipchitz::extract_branch_cut_surface`.
    pub fn eval_s3_equator_sin_cos(
        &self,
        q: Vec3<f64>,
        q_twist_xyzw: [f64; 4],
        u0: Vec3<f64>,
    ) -> (f64, f64) {
        let (qbar, _gap) = self.eval_quat_frame(q);
        let qn2 = q_twist_xyzw[0] * q_twist_xyzw[0]
            + q_twist_xyzw[1] * q_twist_xyzw[1]
            + q_twist_xyzw[2] * q_twist_xyzw[2]
            + q_twist_xyzw[3] * q_twist_xyzw[3];
        let (tx, ty, tz, tw) = if qn2 > 1e-30 && qn2.is_finite() {
            let inv = 1.0 / qn2.sqrt();
            (
                q_twist_xyzw[0] * inv,
                q_twist_xyzw[1] * inv,
                q_twist_xyzw[2] * inv,
                q_twist_xyzw[3] * inv,
            )
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };
        let un = u0.norm();
        let u = if un > 1e-15 && un.is_finite() {
            u0 * (1.0 / un)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };

        // r = qbar * conj(q_twist) with conj(q_twist) = (-tx, -ty, -tz, tw)
        let [qx, qy, qz, qw] = qbar;
        let rx = qw * (-tx) + qx * tw + qy * (-tz) - qz * (-ty);
        let ry = qw * (-ty) - qx * (-tz) + qy * tw + qz * (-tx);
        let rz = qw * (-tz) + qx * (-ty) - qy * (-tx) + qz * tw;
        let rw = qw * tw - qx * (-tx) - qy * (-ty) - qz * (-tz);

        let c = rw;
        let s = rx * u[0] + ry * u[1] + rz * u[2];
        let rho = (c * c + s * s).sqrt();
        if !rho.is_finite() || rho <= 1e-12 {
            return (0.0, 1.0);
        }
        let ch = c / rho;
        let sh = s / rho;
        // Doubled-angle invariant under qbar -> -qbar: sin=0 & cos=+1 marks s=0, |c|>0.
        (2.0 * sh * ch, ch * ch - sh * sh)
    }

    /// Violet-blue (`0`) → cyan-emerald → bright magenta-gold (`1`) colormap for cocycle defect.
    #[inline]
    pub fn color_from_defect(defect: f64) -> [f64; 3] {
        let u = defect.clamp(0.0, 1.0);
        if u < 0.5 {
            let t = 2.0 * u;
            [0.24 - 0.06 * t, 0.24 + 0.46 * t, 0.68 - 0.08 * t]
        } else {
            let t = 2.0 * (u - 0.5);
            [0.18 + 0.72 * t, 0.70 - 0.36 * t, 0.60 - 0.22 * t]
        }
    }
}
