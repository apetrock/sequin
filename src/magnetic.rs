//! Magnetic envelope harmonic scalar field `Φ(x)` and Biot–Savart intensity `|B(x)|`
//! ported from `gaudi/albers/knot_lightfield_mc.hpp:magnetic_envelope` (surfaces only — no
//! streamlines).

use arp::{BvhTree, Vec3};
use calder::kernel::{BvhPolicy, SourceHierarchy};
use crate::curve::CurveComponents;

use crate::kernels::{MagneticBJacKernel, MagneticNegPhiGradKernel, MagneticPhiBKernel};
use crate::local_fit::build_loop_topology;
use crate::quadrature::{FilamentQuadLeaf, FilamentQuadOp, GL3_T, GL3_W};

/// Boundary-only antipodal half-solid-angle phase `θ(p) = ½ Ω(p) mod 2π`
/// (Martens–Trettner–Bessmeltsev 2026 Eq. 9), matching `knot_lightfield_mc.hpp:249-268`.
pub fn antipodal_half_omega(p: Vec3<f64>, segs: &[(Vec3<f64>, Vec3<f64>)]) -> f64 {
    let x1 = Vec3::new(
        -0.371_390_676_354_103_7,
        -0.557_086_014_531_155_6,
        -0.742_781_352_708_207_4,
    );
    let mut half_area = 0.0;
    for &(s0, s1) in segs {
        let da = s0 - p;
        let db = s1 - p;
        let la2 = da.norm_sq();
        let lb2 = db.norm_sq();
        if la2 < 1e-24 || lb2 < 1e-24 {
            continue;
        }
        let a = da * (1.0 / la2.sqrt());
        let b = db * (1.0 / lb2.sqrt());
        let num = a.dot(b.cross(x1));
        let den = 1.0 + a.dot(b) + a.dot(x1) + b.dot(x1);
        half_area += num.atan2(den);
    }
    half_area
}

/// Smooth periodic RGB phase colormap matching `knot_lightfield_mc.hpp:351-359`.
#[inline]
pub fn phase_color(phase_rad: f64) -> [f64; 3] {
    [
        (0.52 + 0.45 * phase_rad.cos()).clamp(0.0, 1.0),
        (0.52 + 0.45 * (phase_rad - 2.094_395_1).cos()).clamp(0.0, 1.0),
        (0.55 + 0.42 * (phase_rad - 4.188_790_2).cos()).clamp(0.0, 1.0),
    ]
}

/// Configuration for [`MagneticEnvelopeField`].
#[derive(Clone, Debug)]
pub struct MagneticEnvelopeConfig {
    /// Core regularization radius `a` in `s = |r|^2 + a^2`.
    pub core_a: f64,
    /// Barnes-Hut opening angle (`<= 0` uses exact dense evaluation).
    pub bh_eps: f64,
    /// Nested shell fractions in `(0, 1]` determining quantile isovalues.
    pub shell_fracs: Vec<f64>,
    /// Gain factor for logarithmic `|B(x)|` surface color mapping.
    pub color_gain: f64,
}

impl Default for MagneticEnvelopeConfig {
    fn default() -> Self {
        Self {
            core_a: 0.08,
            bh_eps: 0.25,
            shell_fracs: vec![0.22, 0.48],
            color_gain: 1.6,
        }
    }
}

/// Regularized harmonic envelope `Φ(x) = Σ w_j / sqrt(|x - m_j|^2 + a^2)` and Biot–Savart `B(x)`
/// accelerated with `calder::SourceHierarchy<BvhTree<1>, FilamentQuadOp>`.
#[derive(Clone, Debug)]
pub struct MagneticEnvelopeField {
    pub segs: Vec<(Vec3<f64>, Vec3<f64>)>,
    pub em: Vec<Vec3<f64>>,
    pub et: Vec<Vec3<f64>>,
    pub ew: Vec<f64>,
    pub core_a: f64,
    pub core_a2: f64,
    pub bh_eps: f64,
    pub shell_fracs: Vec<f64>,
    pub color_gain: f64,
    hier: SourceHierarchy<BvhTree<1>, FilamentQuadOp>,
}

impl MagneticEnvelopeField {
    pub fn build(
        pts: &[Vec3<f64>],
        comps: Option<&CurveComponents>,
        cfg: &MagneticEnvelopeConfig,
    ) -> Self {
        let n = pts.len();
        let resolved_comps = comps.cloned().unwrap_or_else(|| CurveComponents::single(n));
        let (nxt, _, _, _) = build_loop_topology(n, &resolved_comps);

        let mut segs = Vec::with_capacity(n);
        let mut em = Vec::with_capacity(n * 3);
        let mut et = Vec::with_capacity(n * 3);
        let mut ew = Vec::with_capacity(n * 3);
        let mut len_sum = 0.0;
        let mut edge_cnt = 0usize;
        for i in 0..n {
            let p0 = pts[i];
            let p1 = pts[nxt[i]];
            let e = p1 - p0;
            let len = e.norm();
            if len > 1e-12 {
                len_sum += len;
                edge_cnt += 1;
                let tang = e * (1.0 / len);
                segs.push((p0, p1));
                for k in 0..3 {
                    em.push(p0 + e * GL3_T[k]);
                    et.push(tang);
                    ew.push(len * GL3_W[k]);
                }
            }
        }
        let mean_edge_len = if edge_cnt > 0 {
            len_sum / (edge_cnt as f64)
        } else {
            0.0
        };
        let core_a_eff = cfg.core_a.max(0.65 * mean_edge_len);

        let m = em.len();
        let adj: Vec<usize> = (0..m).collect();
        let bvh = BvhTree::<1>::from_mesh_with_hasher(&em, &adj, &arp::UnitCubeHasher);
        let leaves: Vec<FilamentQuadLeaf> = (0..m)
            .map(|i| FilamentQuadLeaf {
                pos: em[i],
                t: et[i],
                w: ew[i],
            })
            .collect();
        let hier = SourceHierarchy::<BvhTree<1>, FilamentQuadOp>::from_orig(bvh, &leaves);

        Self {
            segs,
            em,
            et,
            ew,
            core_a: core_a_eff,
            core_a2: core_a_eff * core_a_eff,
            bh_eps: cfg.bh_eps,
            shell_fracs: cfg.shell_fracs.clone(),
            color_gain: cfg.color_gain,
            hier,
        }
    }

    #[inline]
    fn policy(&self) -> BvhPolicy<f64> {
        BvhPolicy::from_diag_eps(self.bh_eps)
    }

    /// Evaluate `(Φ(x), B(x))` using Barnes-Hut when `bh_eps > 0`, or exact summation otherwise.
    pub fn eval_phi_and_b(&self, q: Vec3<f64>) -> (f64, Vec3<f64>) {
        if self.em.is_empty() {
            return (0.0, Vec3::ZERO);
        }
        let kernel = MagneticPhiBKernel {
            core_a2: self.core_a2,
        };
        self.hier.eval(&kernel, &self.policy(), &q).0
    }

    /// Sign-matched scalar field `-Φ(x)` (`< -iso` inside, `> -iso` outside).
    pub fn eval_neg_phi(&self, q: Vec3<f64>) -> f64 {
        -self.eval_phi_and_b(q).0
    }

    /// Exact analytic outward gradient `∇(-Φ)(x) = +Σ w_j (x - m_j) / (|x - m_j|^2 + a^2)^{3/2}`,
    /// accelerated with Barnes–Hut when `bh_eps > 0`.
    pub fn eval_neg_phi_grad(&self, q: Vec3<f64>) -> Vec3<f64> {
        if self.em.is_empty() {
            return Vec3::ZERO;
        }
        let kernel = MagneticNegPhiGradKernel {
            core_a2: self.core_a2,
        };
        self.hier.eval(&kernel, &self.policy(), &q).0
    }

    /// Quantile-based isovalues for nested envelope shells, matching `knot_lightfield_mc.hpp`.
    pub fn resolve_shell_isos(&self, extents: &[f64; 6], grid_n: usize) -> (Vec<f64>, f64) {
        let n = grid_n.clamp(8, 64);
        let step = [
            (extents[3] - extents[0]) / ((n - 1) as f64),
            (extents[4] - extents[1]) / ((n - 1) as f64),
            (extents[5] - extents[2]) / ((n - 1) as f64),
        ];
        let mut vals = Vec::with_capacity(n * n * n);
        let mut b_max = 0.0_f64;
        for iz in 0..n {
            let z = extents[2] + (iz as f64) * step[2];
            for iy in 0..n {
                let y = extents[1] + (iy as f64) * step[1];
                for ix in 0..n {
                    let x = extents[0] + (ix as f64) * step[0];
                    let (ph, bv) = self.eval_phi_and_b(Vec3::new(x, y, z));
                    vals.push(ph);
                    b_max = b_max.max(bv.norm());
                }
            }
        }
        let mut isos = Vec::with_capacity(self.shell_fracs.len());
        for &frac in &self.shell_fracs {
            let q_frac = (1.0 - 0.24 * frac).clamp(0.55, 0.99);
            let qidx = ((q_frac * ((vals.len() - 1) as f64)) as usize).min(vals.len() - 1);
            vals.select_nth_unstable_by(qidx, |a, b| a.total_cmp(b));
            isos.push(vals[qidx]);
        }
        (isos, (0.35 * b_max).max(1e-6))
    }

    /// Generate seed points near `{Φ = iso}` along normal offsets around the curve.
    pub fn seed_points_for_iso(&self, iso: f64) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.em.len() / 16).max(1);
        for i in (0..self.em.len()).step_by(stride) {
            let p = self.em[i];
            let t = self.et[i];
            let up = if t[2].abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let n1_raw = up - t * up.dot(t);
            let n1 = n1_raw * (1.0 / n1_raw.norm().max(1e-12));
            // Bracket along +n1 from near the curve outward until Φ drops below iso.
            let mut prev_r = 0.02;
            let mut lo = 0.02;
            let mut hi = 0.02;
            let mut found = false;
            for step in 1..20 {
                let r = 0.02 + 0.09 * (step as f64);
                let ph = self.eval_phi_and_b(p + n1 * r).0;
                if ph <= iso {
                    lo = prev_r;
                    hi = r;
                    found = true;
                    break;
                }
                prev_r = r;
            }
            if found {
                for _ in 0..8 {
                    let mid = 0.5 * (lo + hi);
                    if self.eval_phi_and_b(p + n1 * mid).0 > iso {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                seeds.push(p + n1 * (0.5 * (lo + hi)));
            }
        }
        seeds
    }

    /// Knotted-torus palette colored by logarithmic Biot–Savart intensity `|B(x)|`.
    pub fn color_from_bmag(&self, bmag: f64, b_ref: f64, shell_idx: usize) -> [f64; 3] {
        let bn = (1.0 + self.color_gain * bmag / b_ref.max(1e-6)).ln() / 4.0_f64.ln();
        let u = bn.clamp(0.0, 1.0);
        let shift = (shell_idx as f64) * 0.14;
        [
            (0.28 + 0.52 * u + shift * 0.4).clamp(0.0, 1.0),
            (0.18 + 0.24 * u + shift * 0.5).clamp(0.0, 1.0),
            (0.58 + 0.30 * u - shift * 0.2).clamp(0.0, 1.0),
        ]
    }

    /// Boundary-only antipodal Seifert half-phase `θ(q) = ½ Ω(q) mod 2π`.
    pub fn eval_antipodal_phase(&self, q: Vec3<f64>) -> f64 {
        antipodal_half_omega(q, &self.segs)
    }

    /// Sign-matched scalar field `-|B(q)|` (`< -iso` inside, `> -iso` outside).
    pub fn eval_neg_bmag(&self, q: Vec3<f64>) -> f64 {
        -self.eval_phi_and_b(q).1.norm()
    }

    /// Exact analytic outward gradient `∇(-|B|)(q) = -J_B(q)ᵀ B(q) / |B(q)|`,
    /// accelerated with Barnes–Hut when `bh_eps > 0`.
    pub fn eval_neg_bmag_grad(&self, q: Vec3<f64>) -> Vec3<f64> {
        let kernel = MagneticBJacKernel {
            core_a: self.core_a,
        };
        let (b_tot, j_tot) = self.hier.eval(&kernel, &self.policy(), &q).0;
        let bmag = b_tot.norm();
        if bmag <= 1e-18 {
            return Vec3::ZERO;
        }
        let inv_b = -1.0 / bmag;
        Vec3::new(
            inv_b * (j_tot[0][0] * b_tot[0] + j_tot[1][0] * b_tot[1] + j_tot[2][0] * b_tot[2]),
            inv_b * (j_tot[0][1] * b_tot[0] + j_tot[1][1] * b_tot[1] + j_tot[2][1] * b_tot[2]),
            inv_b * (j_tot[0][2] * b_tot[0] + j_tot[1][2] * b_tot[1] + j_tot[2][2] * b_tot[2]),
        )
    }

    /// Single quantile isovalue for `biot_savart_intensity` (`|B(x)| = iso`, default `q = 0.92`).
    pub fn resolve_bmag_iso(&self, extents: &[f64; 6], grid_n: usize, quantile: f64) -> f64 {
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
                    vals.push(self.eval_phi_and_b(Vec3::new(x, y, z)).1.norm());
                }
            }
        }
        let q = quantile.clamp(0.5, 0.995);
        let qidx = ((q * ((vals.len() - 1) as f64)) as usize).min(vals.len() - 1);
        vals.select_nth_unstable_by(qidx, |a, b| a.total_cmp(b));
        vals[qidx]
    }

    /// Single quantile isovalue for `harmonic_channel` (`Φ(x) = iso`, default `q = 0.92`).
    pub fn resolve_phi_iso(&self, extents: &[f64; 6], grid_n: usize, quantile: f64) -> f64 {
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
                    vals.push(self.eval_phi_and_b(Vec3::new(x, y, z)).0);
                }
            }
        }
        let q = quantile.clamp(0.5, 0.995);
        let qidx = ((q * ((vals.len() - 1) as f64)) as usize).min(vals.len() - 1);
        vals.select_nth_unstable_by(qidx, |a, b| a.total_cmp(b));
        vals[qidx]
    }

    /// Generate seed points near `{|B(x)| = iso}`, starting from the peak radius `r ~ 0.75 * core_a`.
    pub fn seed_points_for_bmag(&self, iso: f64) -> Vec<Vec3<f64>> {
        let mut seeds = Vec::new();
        let stride = (self.em.len() / 16).max(1);
        let r_peak = (0.75 * self.core_a).max(0.03);
        for i in (0..self.em.len()).step_by(stride) {
            let p = self.em[i];
            let t = self.et[i];
            let up = if t[2].abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let n1_raw = up - t * up.dot(t);
            let n1 = n1_raw * (1.0 / n1_raw.norm().max(1e-12));
            let n2 = t.cross(n1);
            for dir in [n1, -n1, n2, -n2] {
                let mut prev_r = r_peak;
                let mut prev_b = self.eval_phi_and_b(p + dir * prev_r).1.norm();
                let mut found = None;
                for step in 1..20 {
                    let r = r_peak + 0.08 * (step as f64);
                    let bv = self.eval_phi_and_b(p + dir * r).1.norm();
                    if (prev_b >= iso && bv <= iso) || (prev_b <= iso && bv >= iso) {
                        found = Some((prev_r, r, prev_b >= iso));
                        break;
                    }
                    prev_r = r;
                    prev_b = bv;
                }
                if let Some((mut lo, mut hi, dec)) = found {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        let bv = self.eval_phi_and_b(p + dir * mid).1.norm();
                        if (dec && bv > iso) || (!dec && bv < iso) {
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
}
