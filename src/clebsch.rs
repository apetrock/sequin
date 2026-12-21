//! Volumetric `S³`-conformal Clebsch Hopf-lobe scalar field (`ρ_S3(x) = const`) ported from
//! `gaudi/albers/knot_lightfield_mc.hpp:clebsch_curve_field` (isosurfaces only — no streamlines).

use arp::{BvhTree, Vec3};
use calder::kernel::{BvhPolicy, SourceHierarchy};
use crate::curve::CurveComponents;

use crate::kernels::ClebschThetaGradKernel;
use crate::local_fit::build_loop_topology;
use crate::quadrature::{FilamentQuadLeaf, FilamentQuadOp, GL3_T, GL3_W};

/// Configuration for [`ClebschHopfField`].
#[derive(Clone, Debug)]
pub struct ClebschHopfConfig {
    /// `S³` chordal smooth-min sharpness `β_S3` (clamped to `[2.0, 20.0]`).
    pub beta_s3: f64,
    /// Core regularization radius in normalized unit-RMS coordinates.
    pub core_a_norm: f64,
    /// Barnes–Hut opening angle for the `|∇θ|` Biot–Savart pyramid (`<= 0` for exact sum).
    pub bh_eps: f64,
    /// Nested Hopf-lobe shell fractions of `[ρ_curve, ρ_ref]`.
    pub shell_fracs: Vec<f64>,
    /// Scales Hopf-lobe inflation (`1.0` = classic Möbius lobes).
    pub lobe_scale: f64,
    /// Gain factor for logarithmic `|∇θ|` color mapping.
    pub color_gain: f64,
}

impl Default for ClebschHopfConfig {
    fn default() -> Self {
        Self {
            beta_s3: 5.0,
            core_a_norm: 0.055,
            bh_eps: 0.25,
            shell_fracs: vec![0.10, 0.30],
            lobe_scale: 1.0,
            color_gain: 1.4,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct S3Seg {
    pa: [f64; 4],
    pab: [f64; 4],
    pab2: f64,
    mid: Vec3<f64>,
    tang: Vec3<f64>,
}

#[inline]
fn lift_s3(u: Vec3<f64>) -> [f64; 4] {
    let r2 = u.norm_sq();
    let inv = 1.0 / (r2 + 1.0);
    [2.0 * u[0] * inv, 2.0 * u[1] * inv, 2.0 * u[2] * inv, (r2 - 1.0) * inv]
}

/// Stereographic lift `P(u)` and its `4x3` Jacobian `dP / du` (rows `0..4`, cols `0..3`).
#[inline]
fn lift_s3_jac(u: Vec3<f64>) -> ([f64; 4], [[f64; 3]; 4]) {
    let r2 = u.norm_sq();
    let inv = 1.0 / (r2 + 1.0);
    let inv2 = inv * inv;
    let p = [2.0 * u[0] * inv, 2.0 * u[1] * inv, 2.0 * u[2] * inv, (r2 - 1.0) * inv];
    let mut jac = [[0.0; 3]; 4];
    for r in 0..3 {
        for c in 0..3 {
            jac[r][c] = (if r == c { 2.0 * inv } else { 0.0 }) - 4.0 * inv2 * u[r] * u[c];
        }
    }
    jac[3] = [4.0 * inv2 * u[0], 4.0 * inv2 * u[1], 4.0 * inv2 * u[2]];
    (p, jac)
}

/// `S³`-conformal radial distance field `ρ_S3(x)` forming sweeping Hopf lobes around any live knot,
/// with a `calder::SourceHierarchy<BvhTree<1>, FilamentQuadOp>` Barnes–Hut evaluator for `|∇θ|`.
#[derive(Clone, Debug)]
pub struct ClebschHopfField {
    segs: Vec<S3Seg>,
    curve_norm: Vec<Vec3<f64>>,
    pub beta_s3: f64,
    pub core_a2: f64,
    pub bh_eps: f64,
    pub center: Vec3<f64>,
    pub r_rms: f64,
    pub inv_r: f64,
    pub shell_fracs: Vec<f64>,
    pub lobe_scale: f64,
    pub color_gain: f64,
    hier: SourceHierarchy<BvhTree<1>, FilamentQuadOp>,
}

impl ClebschHopfField {
    pub fn build(
        pts: &[Vec3<f64>],
        comps: Option<&CurveComponents>,
        cfg: &ClebschHopfConfig,
    ) -> Self {
        let n = pts.len();
        let beta_s3 = cfg.beta_s3.clamp(2.0, 20.0);
        let core_a2 = cfg.core_a_norm * cfg.core_a_norm;
        if n < 3 {
            let bvh = BvhTree::<1>::new();
            let hier = SourceHierarchy::<BvhTree<1>, FilamentQuadOp>::from_orig(bvh, &[]);
            return Self {
                segs: Vec::new(),
                curve_norm: Vec::new(),
                beta_s3,
                core_a2,
                bh_eps: cfg.bh_eps,
                center: Vec3::ZERO,
                r_rms: 1.0,
                inv_r: 1.0,
                shell_fracs: cfg.shell_fracs.clone(),
                lobe_scale: cfg.lobe_scale.clamp(0.4, 1.45),
                color_gain: cfg.color_gain,
                hier,
            };
        }

        let mut center = Vec3::ZERO;
        for &p in pts {
            center += p;
        }
        center *= 1.0 / (n as f64);

        let mut r2_acc = 0.0;
        for &p in pts {
            r2_acc += (p - center).norm_sq();
        }
        let r_rms = (r2_acc / (n as f64)).sqrt().max(1e-4);
        let inv_r = 1.0 / r_rms;

        let resolved = comps.cloned().unwrap_or_else(|| CurveComponents::single(n));
        let (nxt, _, _, _) = build_loop_topology(n, &resolved);
        let curve_norm: Vec<Vec3<f64>> = pts.iter().map(|&p| (p - center) * inv_r).collect();

        let mut segs = Vec::with_capacity(n);
        let mut qm_pos = Vec::with_capacity(n * 3);
        let mut qm_t = Vec::with_capacity(n * 3);
        let mut qm_w = Vec::with_capacity(n * 3);
        for i in 0..n {
            let pa_u = curve_norm[i];
            let pb_u = curve_norm[nxt[i]];
            let ab = pb_u - pa_u;
            let len = ab.norm();
            if len < 1e-12 {
                continue;
            }
            let pa = lift_s3(pa_u);
            let pb = lift_s3(pb_u);
            let pab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2], pb[3] - pa[3]];
            let pab2 = pab[0] * pab[0] + pab[1] * pab[1] + pab[2] * pab[2] + pab[3] * pab[3];
            if pab2 < 1e-16 {
                continue;
            }
            let tang = ab * (1.0 / len);
            segs.push(S3Seg {
                pa,
                pab,
                pab2,
                mid: (pa_u + pb_u) * 0.5,
                tang,
            });
            for k in 0..3 {
                qm_pos.push(pa_u + ab * GL3_T[k]);
                qm_t.push(tang);
                qm_w.push(len * GL3_W[k]);
            }
        }

        let m = qm_pos.len();
        let adj: Vec<usize> = (0..m).collect();
        let bvh = BvhTree::<1>::from_mesh_with_hasher(&qm_pos, &adj, &arp::UnitCubeHasher);
        let leaves: Vec<FilamentQuadLeaf> = (0..m)
            .map(|i| FilamentQuadLeaf {
                pos: qm_pos[i],
                t: qm_t[i],
                w: qm_w[i],
            })
            .collect();
        let hier = SourceHierarchy::<BvhTree<1>, FilamentQuadOp>::from_orig(bvh, &leaves);

        Self {
            segs,
            curve_norm,
            beta_s3,
            core_a2,
            bh_eps: cfg.bh_eps,
            center,
            r_rms,
            inv_r,
            shell_fracs: cfg.shell_fracs.clone(),
            lobe_scale: cfg.lobe_scale.clamp(0.4, 1.45),
            color_gain: cfg.color_gain,
            hier,
        }
    }

    #[inline]
    pub fn to_norm(&self, x_world: Vec3<f64>) -> Vec3<f64> {
        (x_world - self.center) * self.inv_r
    }

    #[inline]
    pub fn to_world(&self, u_norm: Vec3<f64>) -> Vec3<f64> {
        self.center + u_norm * self.r_rms
    }

    fn eval_theta_grad_norm(&self, u: Vec3<f64>) -> Vec3<f64> {
        if self.hier.is_empty() {
            return Vec3::ZERO;
        }
        let kernel = ClebschThetaGradKernel {
            core_a2: self.core_a2,
        };
        let policy = BvhPolicy::from_diag_eps(self.bh_eps);
        self.hier.eval(&kernel, &policy, &u).0
    }

    /// Evaluate `(ρ_S3(u), |∇θ(u)|)` in normalized coordinates.
    pub fn eval_rho_and_bmag_norm(&self, u: Vec3<f64>) -> (f64, f64) {
        if self.segs.is_empty() {
            return (0.0, 0.0);
        }
        let pu = lift_s3(u);
        let mut dmin = f64::INFINITY;
        let mut ds = Vec::with_capacity(self.segs.len());
        for sg in &self.segs {
            let dot = (pu[0] - sg.pa[0]) * sg.pab[0]
                + (pu[1] - sg.pa[1]) * sg.pab[1]
                + (pu[2] - sg.pa[2]) * sg.pab[2]
                + (pu[3] - sg.pa[3]) * sg.pab[3];
            let t = (dot / sg.pab2).clamp(0.0, 1.0);
            let mut diff2 = 1e-12;
            for (k, &pk) in pu.iter().enumerate() {
                let df = pk - (sg.pa[k] + t * sg.pab[k]);
                diff2 += df * df;
            }
            let d = diff2.sqrt();
            if d < dmin {
                dmin = d;
            }
            ds.push(d);
        }
        let mut sum_e = 0.0;
        for d in ds {
            sum_e += (-self.beta_s3 * (d - dmin)).exp();
        }
        let rho = dmin - sum_e.max(1e-30).ln() / self.beta_s3;
        (rho, self.eval_theta_grad_norm(u).norm())
    }

    /// World-space convenience wrapper returning `(ρ_S3(x), |∇θ(x)|)`.
    pub fn eval_rho_and_bmag(&self, x_world: Vec3<f64>) -> (f64, f64) {
        self.eval_rho_and_bmag_norm(self.to_norm(x_world))
    }

    /// Exact analytic `(ρ_S3(x), ∇_x ρ_S3(x))` via `S³` stereographic pullback Jacobian.
    pub fn eval_rho_and_grad(&self, x_world: Vec3<f64>) -> (f64, Vec3<f64>) {
        if self.segs.is_empty() {
            return (0.0, Vec3::ZERO);
        }
        let u = self.to_norm(x_world);
        let (pu, ju) = lift_s3_jac(u);
        let ns = self.segs.len();
        let mut ds = Vec::with_capacity(ns);
        let mut gds = Vec::with_capacity(ns);
        let mut dmin = f64::INFINITY;
        for sg in &self.segs {
            let dot = (pu[0] - sg.pa[0]) * sg.pab[0]
                + (pu[1] - sg.pa[1]) * sg.pab[1]
                + (pu[2] - sg.pa[2]) * sg.pab[2]
                + (pu[3] - sg.pa[3]) * sg.pab[3];
            let t = (dot / sg.pab2).clamp(0.0, 1.0);
            let mut diff = [0.0; 4];
            let mut diff2 = 1e-12;
            for k in 0..4 {
                let df = pu[k] - (sg.pa[k] + t * sg.pab[k]);
                diff[k] = df;
                diff2 += df * df;
            }
            let d = diff2.sqrt();
            if d < dmin {
                dmin = d;
            }
            ds.push(d);
            gds.push([diff[0] / d, diff[1] / d, diff[2] / d, diff[3] / d]);
        }
        let mut sum_e = 0.0;
        let mut grad_p = [0.0; 4];
        for (d, gd) in ds.iter().zip(gds.iter()) {
            let e = (-self.beta_s3 * (d - dmin)).exp();
            sum_e += e;
            for k in 0..4 {
                grad_p[k] += e * gd[k];
            }
        }
        let inv_sum = 1.0 / sum_e.max(1e-30);
        let rho = dmin - sum_e.max(1e-30).ln() / self.beta_s3;
        for gp in &mut grad_p {
            *gp *= inv_sum;
        }
        let grad_world = Vec3::new(
            self.inv_r
                * (ju[0][0] * grad_p[0]
                    + ju[1][0] * grad_p[1]
                    + ju[2][0] * grad_p[2]
                    + ju[3][0] * grad_p[3]),
            self.inv_r
                * (ju[0][1] * grad_p[0]
                    + ju[1][1] * grad_p[1]
                    + ju[2][1] * grad_p[2]
                    + ju[3][1] * grad_p[3]),
            self.inv_r
                * (ju[0][2] * grad_p[0]
                    + ju[1][2] * grad_p[1]
                    + ju[2][2] * grad_p[2]
                    + ju[3][2] * grad_p[3]),
        );
        (rho, grad_world)
    }

    /// Resolve nested shell isovalues and world-space bounding box matching
    /// `knot_lightfield_mc.hpp:2074-2126`.
    pub fn resolve_shell_isos(&self) -> (Vec<f64>, [f64; 6]) {
        if self.curve_norm.is_empty() {
            return (Vec::new(), [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);
        }
        let stride = (self.curve_norm.len() / 24).max(1);
        let mut curve_rhos: Vec<f64> = self
            .curve_norm
            .iter()
            .step_by(stride)
            .map(|&u| self.eval_rho_and_bmag_norm(u).0)
            .collect();
        let mid = curve_rhos.len() / 2;
        curve_rhos.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let rho_curve = curve_rhos[mid];

        let mut rho_ref = rho_curve + 0.35;
        for pr in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.4),
            Vec3::new(0.0, 0.0, -1.4),
            Vec3::new(0.0, 1.4, 0.0),
            Vec3::new(0.0, -1.4, 0.0),
            Vec3::new(1.4, 0.0, 0.0),
            Vec3::new(-1.4, 0.0, 0.0),
        ] {
            rho_ref = rho_ref.max(self.eval_rho_and_bmag_norm(pr).0);
        }
        let rho_span = (rho_ref - rho_curve).max(0.25);

        let mut max_f = 0.35_f64;
        let isos: Vec<f64> = self
            .shell_fracs
            .iter()
            .map(|&frac| {
                let f = (frac * self.lobe_scale).clamp(0.04, 0.94);
                max_f = max_f.max(f);
                rho_curve + f * rho_span
            })
            .collect();

        let box_half = (1.45 + 2.5 * max_f).clamp(1.9, 3.8);
        let umin = Vec3::new(-box_half, -box_half, -0.85 * box_half);
        let umax = Vec3::new(box_half, box_half, 0.85 * box_half);
        let wmin = self.to_world(umin);
        let wmax = self.to_world(umax);
        (isos, [wmin[0], wmin[1], wmin[2], wmax[0], wmax[1], wmax[2]])
    }

    /// Generate world-space seed points on `{ρ_S3 = iso}` around the knot curve.
    pub fn seed_points_for_iso(&self, iso: f64) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.segs.len() / 16).max(1);
        for sg in self.segs.iter().step_by(stride) {
            let t = sg.tang;
            let up = if t[2].abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let n1_raw = up - t * up.dot(t);
            let n1 = n1_raw * (1.0 / n1_raw.norm().max(1e-12));
            let n2 = t.cross(n1);
            for dir in [n1, -n1, n2, -n2] {
                let mut prev_r = 0.0;
                let mut prev_v = self.eval_rho_and_bmag_norm(sg.mid).0;
                let mut found = None;
                for step in 1..24 {
                    let r = 0.12 * (step as f64);
                    let rv = self.eval_rho_and_bmag_norm(sg.mid + dir * r).0;
                    if prev_v < iso && rv >= iso {
                        found = Some((prev_r, r));
                        break;
                    }
                    prev_r = r;
                    prev_v = rv;
                }
                if let Some((mut lo, mut hi)) = found {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        if self.eval_rho_and_bmag_norm(sg.mid + dir * mid).0 < iso {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    seeds.push(self.to_world(sg.mid + dir * (0.5 * (lo + hi))));
                    break;
                }
            }
        }
        seeds
    }

    /// Purple/magenta Hopf-lobe palette colored by logarithmic `|∇θ|`.
    pub fn color_from_bmag(&self, bmag: f64, b_ref: f64, shell_idx: usize) -> [f64; 3] {
        let bn = (1.0 + self.color_gain * bmag / b_ref.max(1e-6)).ln() / 4.0_f64.ln();
        let u = bn.clamp(0.0, 1.0);
        let s = shell_idx as f64;
        [
            (0.36 + 0.44 * u + 0.12 * s).clamp(0.0, 1.0),
            (0.18 + 0.24 * u + 0.16 * s).clamp(0.0, 1.0),
            (0.62 + 0.28 * u - 0.06 * s).clamp(0.0, 1.0),
        ]
    }
}
