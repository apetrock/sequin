#![allow(clippy::needless_range_loop)]

//! Screened biharmonic Dupin coverage (`Δ²f - τ²Δf = 0`) and Shepard Lie-sphere foot-quadric
//! blend (`Pᵀ H(x) P = 0`), faithfully ported from `gaudi/albers/dupin_field.hpp`.

use albers::lie_sphere::{lie_point, Mat6, Vec6};
use arp::{BvhTree, Vec3};
use calder::hss::HssConfig;
use calder::kernel::{BvhPolicy, SourceHierarchy};
use crate::biharmonic_solver::{
    eval_bih_val_batch, solve_biharmonic_saddle, BihMatvecCache, BiharmonicSolveStats,
    BiharmonicSolverMode,
};
use crate::curve::CurveComponents;

use crate::kernels::{BiharmonicQuadrupoleKernel, ShepardQuadricKernel};
use crate::local_fit::{build_local_fit, LocalFitConfig, LocalFitResult, Mat2, Mat3};
use crate::probes::{build_rolling_probes, collect_farfield_sites, FarfieldGeom, ProbeConfig};
use crate::quadrature::{
    pack_sym6, unpack_sym6, BihLeaf, BihMomentOp, QuadricLeaf, QuadricMomentOp,
};

/// Mode of the implicit Dupin / Darboux spatial field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DupinFieldMode {
    /// Direct normalized `1 / r^p` Shepard blend of Lie-sphere foot quadrics `H_i`.
    DarbouxSheet,
    /// 3D screened biharmonic RBF `Δ²f - τ²Δf = 0` seeded from foot quadrics `H_i`.
    DarbouxBiharmonic,
}

/// Variational Willmore compliance / decoupled-slope configuration.
#[derive(Clone, Copy, Debug)]
pub struct WillmoreConfig {
    pub decoupled_slope: bool,
    pub curve_compliance: f64,
    pub slope_compliance: f64,
    pub off_curve_scale: f64,
    pub hull_compliance: f64,
}

impl Default for WillmoreConfig {
    fn default() -> Self {
        Self {
            decoupled_slope: false,
            curve_compliance: 0.0,
            slope_compliance: 0.02,
            off_curve_scale: 0.35,
            hull_compliance: 0.0,
        }
    }
}

/// Full configuration for [`DupinField`].
#[derive(Clone, Copy, Debug)]
pub struct DupinFieldConfig {
    pub mode: DupinFieldMode,
    pub tension: f64,
    pub core_eps: f64,
    pub shepard_p: f64,
    pub bh_eps: f64,
    pub max_bih_sites: usize,
    pub solver_mode: BiharmonicSolverMode,
    pub local_fit: LocalFitConfig,
    pub probes: ProbeConfig,
    pub willmore: WillmoreConfig,
}

impl Default for DupinFieldConfig {
    fn default() -> Self {
        Self {
            mode: DupinFieldMode::DarbouxBiharmonic,
            tension: 0.0,
            core_eps: 0.055,
            shepard_p: 3.0,
            bh_eps: 0.25,
            max_bih_sites: 0,
            solver_mode: BiharmonicSolverMode::SampleBased,
            local_fit: LocalFitConfig::default(),
            probes: ProbeConfig::default(),
            willmore: WillmoreConfig::default(),
        }
    }
}

impl DupinFieldConfig {
    /// Exact lightfield preset matching `braid_planar_demo.hpp:574-623`
    /// (`biharmonic` + `lie_dipole` + `rolling` far-field closure + light compliance).
    pub fn braid_planar_lightfield() -> Self {
        Self {
            mode: DupinFieldMode::DarbouxBiharmonic,
            tension: 0.0,
            core_eps: 0.055,
            shepard_p: 3.0,
            bh_eps: 0.40,
            max_bih_sites: 0,
            solver_mode: BiharmonicSolverMode::SampleBased,
            local_fit: LocalFitConfig {
                shape: crate::local_fit::LocalFitShape::LieDipole,
                grad_smooth_w: 0.80,
                shape_smooth_w: 0.80,
                ..LocalFitConfig::default()
            },
            probes: ProbeConfig {
                farfield_shape: crate::probes::FarfieldShape::Rolling,
                farfield_v: 0.1,
                farfield_r_scale: 1.5,
                farfield_slope: 0.35,
                farfield_sites: 48,
                groove_max_sites: 64,
                groove_clear_frac: 0.46,
                groove_curv_scale: 0.85,
                groove_min_rms_frac: 0.015,
                groove_min_seg_scale: 0.6,
            },
            willmore: WillmoreConfig {
                decoupled_slope: false,
                curve_compliance: 0.05,
                slope_compliance: 0.02,
                off_curve_scale: 0.35,
                hull_compliance: 0.0,
            },
        }
    }
}

/// Complete differential-geometric sample of a [`DupinField`] at a 3D query point.
#[derive(Clone, Copy, Debug)]
pub struct DupinSample {
    pub f: f64,
    pub grad_f: Vec3<f64>,
    pub hess_f: Mat3,
    pub normal: Vec3<f64>,
    pub tangent: Vec3<f64>,
    pub bitangent: Vec3<f64>,
    pub shape_op: Mat2,
}

/// Screened biharmonic radial kernel `g(ρ) = φ_τ(ρ)` solving `Δ²f - τ²Δf = 0`, returning
/// `(g0, g1, g2) = (g, g', g'')`. Approaches `-ρ` as `τ → 0`.
#[inline]
pub fn eval_screened_bih_kernel(rho: f64, tau: f64) -> (f64, f64, f64) {
    if tau <= 1e-5 {
        return (-rho, -1.0, 0.0);
    }
    let u = tau * rho;
    let t2 = tau * tau;
    if u < 1e-2 {
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u2 * u2;
        let g0 = -rho * (1.0 - u / 3.0 + u2 / 12.0 - u3 / 60.0 + u4 / 360.0);
        let g1 = -1.0 + (2.0 / 3.0) * u - 0.25 * u2 + u3 / 15.0 - u4 / 72.0;
        let g2 = tau * (2.0 / 3.0 - 0.5 * u + u2 / 5.0 - u3 / 18.0);
        return (g0, g1, g2);
    }
    let e = (-u).exp();
    let inv_r = 1.0 / rho;
    let inv_r2 = inv_r * inv_r;
    let inv_r3 = inv_r2 * inv_r;
    let g0 = 2.0 * (1.0 - e) * inv_r / t2 - 2.0 / tau;
    let g1 = 2.0 * ((1.0 + u) * e - 1.0) * inv_r2 / t2;
    let g2 = -2.0 * ((2.0 + 2.0 * u + u * u) * e - 2.0) * inv_r3 / t2;
    (g0, g1, g2)
}

#[inline]
fn dp_da(x: Vec3<f64>, a: usize) -> Vec6 {
    let mut v = [0.0; 6];
    v[0] = x[a];
    v[1] = -x[a];
    v[2 + a] = 1.0;
    v
}

#[inline]
fn quad6(a: Vec6, m: &Mat6, b: Vec6) -> f64 {
    let mut s = 0.0;
    for r in 0..6 {
        let row = &m[r];
        let mv = row[0] * b[0]
            + row[1] * b[1]
            + row[2] * b[2]
            + row[3] * b[3]
            + row[4] * b[4]
            + row[5] * b[5];
        s += a[r] * mv;
    }
    s
}

/// Implicit Dupin / Darboux spatial field (`f < 0` inside along `+n_in`, `f >= 0` outside).
#[derive(Clone, Debug)]
pub struct DupinField {
    pub mode: DupinFieldMode,
    pub pts: Vec<Vec3<f64>>,
    pub n_in: Vec<Vec3<f64>>,
    pub tangents: Vec<Vec3<f64>>,
    pub bitangents: Vec<Vec3<f64>>,
    pub w_seg: Vec<f64>,
    pub shep_eps2: Vec<f64>,
    pub h_sigma: Vec<Mat6>,
    pub d_nonlocal: Vec<f64>,
    pub shepard_p: f64,
    pub bh_eps: f64,
    pub tension: f64,
    pub knot_mean: Vec3<f64>,
    pub knot_r_rms: f64,
    pub knot_r_max: f64,
    pub bih_pts: Vec<Vec3<f64>>,
    pub bih_coeffs: Vec<f64>,
    pub bih_eps2: f64,
    pub tau_eff: f64,
    pub solve_stats: BiharmonicSolveStats,
    shep_hier: SourceHierarchy<BvhTree<1>, QuadricMomentOp>,
    bih_hier: Option<SourceHierarchy<BvhTree<1>, BihMomentOp>>,
}

impl DupinField {
    /// Construct a [`DupinField`] from one or more closed knot/link loops.
    pub fn build(
        pts: &[Vec3<f64>],
        comps: Option<&CurveComponents>,
        cfg: &DupinFieldConfig,
    ) -> Self {
        let resolved_comps = comps.cloned().unwrap_or_else(|| CurveComponents::single(pts.len()));
        let lf = build_local_fit(pts, &resolved_comps, &cfg.local_fit, cfg.core_eps);
        let fg = FarfieldGeom::fit(pts, &lf, &cfg.probes);
        let shep_adj: Vec<usize> = (0..pts.len()).collect();
        let shep_bvh = BvhTree::<1>::from_mesh_with_hasher(pts, &shep_adj, &arp::UnitCubeHasher);
        let shep_leaves: Vec<QuadricLeaf> = (0..pts.len())
            .map(|i| QuadricLeaf {
                pos: pts[i],
                w_seg: lf.w_seg[i],
                eps2: lf.shep_eps2[i],
                h21: pack_sym6(&lf.h_sigma[i]),
            })
            .collect();
        let shep_hier =
            SourceHierarchy::<BvhTree<1>, QuadricMomentOp>::from_orig(shep_bvh, &shep_leaves);

        let mut field = Self {
            mode: cfg.mode,
            pts: pts.to_vec(),
            n_in: lf.n_in.clone(),
            tangents: lf.tangents.clone(),
            bitangents: lf.bitangents.clone(),
            w_seg: lf.w_seg.clone(),
            shep_eps2: lf.shep_eps2.clone(),
            h_sigma: lf.h_sigma.clone(),
            d_nonlocal: lf.d_nonlocal.clone(),
            shepard_p: cfg.shepard_p,
            bh_eps: cfg.bh_eps,
            tension: cfg.tension,
            knot_mean: lf.knot_mean,
            knot_r_rms: lf.knot_r_rms,
            knot_r_max: lf.knot_r_max,
            bih_pts: Vec::new(),
            bih_coeffs: Vec::new(),
            bih_eps2: 1e-6,
            tau_eff: 0.0,
            solve_stats: BiharmonicSolveStats::default(),
            shep_hier,
            bih_hier: None,
        };

        if cfg.mode == DupinFieldMode::DarbouxBiharmonic && pts.len() >= 4 {
            let rolling = if fg.resolved_shape == crate::probes::FarfieldShape::Rolling
                && cfg.probes.farfield_v > 0.0
            {
                build_rolling_probes(pts, &lf, &fg, &cfg.probes, |x| field.eval_base_shepard_f(x))
            } else {
                Vec::new()
            };
            let bvh_opt = field.build_biharmonic(&lf, &fg, &rolling, cfg);
            if !field.bih_pts.is_empty() {
                let m = field.bih_pts.len();
                let bvh = bvh_opt.unwrap_or_else(|| {
                    let adj: Vec<usize> = (0..m).collect();
                    BvhTree::<1>::from_mesh_with_hasher(
                        &field.bih_pts,
                        &adj,
                        &arp::UnitCubeHasher,
                    )
                });
                let leaves: Vec<BihLeaf> = field
                    .bih_pts
                    .iter()
                    .zip(field.bih_coeffs[..m].iter())
                    .map(|(&pos, &c)| BihLeaf { pos, c })
                    .collect();
                field.bih_hier = Some(SourceHierarchy::<BvhTree<1>, BihMomentOp>::from_orig(
                    bvh, &leaves,
                ));
            }
        }

        field
    }

    fn build_biharmonic(
        &mut self,
        lf: &LocalFitResult,
        fg: &FarfieldGeom,
        rolling: &[crate::probes::FarProbe],
        cfg: &DupinFieldConfig,
    ) -> Option<BvhTree<1>> {
        let n = self.pts.len();
        let idx: Vec<usize> = if cfg.max_bih_sites > 0 && n > cfg.max_bih_sites {
            let step = n.div_ceil(cfg.max_bih_sites);
            (0..n).step_by(step).collect()
        } else {
            (0..n).collect()
        };
        let n_c = idx.len();
        let r_rms = lf.knot_r_rms;
        let l_ref = lf.l_ref;
        let reg_base = (1e-9 * r_rms).max(1e-11);
        let comp_curve = cfg.willmore.curve_compliance.max(0.0) * r_rms;
        let comp_off = cfg.willmore.off_curve_scale.max(0.0) * comp_curve;
        let comp_hull = cfg.willmore.hull_compliance.max(0.0) * r_rms;

        let (hull_pts, hull_vals, hull_reg) =
            collect_farfield_sites(lf, fg, rolling, &cfg.probes, reg_base + comp_hull);

        let bih_eps = (0.25 * l_ref).clamp(1e-4 * r_rms, (cfg.core_eps * r_rms).max(1e-4));
        self.bih_eps2 = (bih_eps * bih_eps).max(1e-8);
        self.tau_eff = cfg.tension.max(0.0) / r_rms.max(1e-4);
        let eps2 = self.bih_eps2;
        let tau = self.tau_eff;

        let eval_k = |a: Vec3<f64>, b: Vec3<f64>| -> f64 {
            let rho = ((a - b).norm_sq() + eps2).sqrt();
            eval_screened_bih_kernel(rho, tau).0
        };

        let solver_bh_eps = if self.bh_eps > 0.0 {
            self.bh_eps.clamp(0.07, 0.09)
        } else {
            0.0
        };
        let hss_cfg = HssConfig::default();

        if cfg.willmore.decoupled_slope {
            let n_h = hull_pts.len();
            let m_pts = 3 * n_c + n_h;
            self.bih_pts = vec![Vec3::ZERO; m_pts];
            let mut eta = vec![0.0; n_c];
            let mut n_site = vec![Vec3::ZERO; n_c];
            for (s, &i) in idx.iter().enumerate() {
                let d = (0.25 * lf.d_nonlocal[i])
                    .max(0.25 * l_ref)
                    .min((0.04 * r_rms).max(1e-3));
                eta[s] = 0.5 / d;
                n_site[s] = lf.n_in[i];
                self.bih_pts[s] = self.pts[i];
                self.bih_pts[n_c + s] = self.pts[i] + lf.n_in[i] * d;
                self.bih_pts[2 * n_c + s] = self.pts[i] - lf.n_in[i] * d;
            }
            for (r, &hp) in hull_pts.iter().enumerate() {
                self.bih_pts[3 * n_c + r] = hp;
            }

            let adj_full: Vec<usize> = (0..m_pts).collect();
            let bvh_full = BvhTree::<1>::from_mesh_with_hasher(
                &self.bih_pts,
                &adj_full,
                &arp::UnitCubeHasher,
            );

            let m_red = 2 * n_c + n_h;
            let inv_r = 1.0 / r_rms.max(1e-4);
            let reg_slope_base = (1e-9 * inv_r).max(1e-11);
            let comp_slope = cfg.willmore.slope_compliance.max(0.0) * inv_r;
            let eps_off = 1e-6 * r_rms.max(1e-4);

            let mut dof_pos = vec![Vec3::ZERO; m_red];
            let mut p_mat = vec![[0.0; 4]; m_red];
            let mut rhs = vec![0.0; m_red];
            let mut reg_red = vec![0.0; m_red];
            for s in 0..n_c {
                let p0 = self.bih_pts[s];
                dof_pos[s] = p0;
                p_mat[s] = [1.0, p0[0], p0[1], p0[2]];
                rhs[s] = 0.0;
                reg_red[s] = reg_base + comp_curve;

                dof_pos[n_c + s] = p0 + n_site[s] * eps_off;
                p_mat[n_c + s] = [0.0, n_site[s][0], n_site[s][1], n_site[s][2]];
                rhs[n_c + s] = -1.0;
                reg_red[n_c + s] = reg_slope_base + comp_slope;
            }
            for r in 0..n_h {
                let hr = hull_pts[r];
                let hc = 2 * n_c + r;
                dof_pos[hc] = hr;
                p_mat[hc] = [1.0, hr[0], hr[1], hr[2]];
                rhs[hc] = hull_vals[r];
                reg_red[hc] = hull_reg[r];
            }

            let bih_pts_ref = &self.bih_pts;
            let kernel = |i: usize, j: usize| -> f64 {
                let base = if i < n_c {
                    let p0i = bih_pts_ref[i];
                    if j < n_c {
                        eval_k(p0i, bih_pts_ref[j])
                    } else if j < 2 * n_c {
                        let sj = j - n_c;
                        eta[sj]
                            * (eval_k(p0i, bih_pts_ref[n_c + sj])
                                - eval_k(p0i, bih_pts_ref[2 * n_c + sj]))
                    } else {
                        eval_k(p0i, bih_pts_ref[3 * n_c + (j - 2 * n_c)])
                    }
                } else if i < 2 * n_c {
                    let si = i - n_c;
                    let ppi = bih_pts_ref[n_c + si];
                    let pmi = bih_pts_ref[2 * n_c + si];
                    if j < n_c {
                        eta[si] * (eval_k(ppi, bih_pts_ref[j]) - eval_k(pmi, bih_pts_ref[j]))
                    } else if j < 2 * n_c {
                        let sj = j - n_c;
                        let ppj = bih_pts_ref[n_c + sj];
                        let pmj = bih_pts_ref[2 * n_c + sj];
                        eta[si]
                            * eta[sj]
                            * (eval_k(ppi, ppj) - eval_k(ppi, pmj) - eval_k(pmi, ppj)
                                + eval_k(pmi, pmj))
                    } else {
                        let hr = bih_pts_ref[3 * n_c + (j - 2 * n_c)];
                        eta[si] * (eval_k(ppi, hr) - eval_k(pmi, hr))
                    }
                } else {
                    let hr = bih_pts_ref[3 * n_c + (i - 2 * n_c)];
                    if j < n_c {
                        eval_k(hr, bih_pts_ref[j])
                    } else if j < 2 * n_c {
                        let sj = j - n_c;
                        eta[sj]
                            * (eval_k(hr, bih_pts_ref[n_c + sj])
                                - eval_k(hr, bih_pts_ref[2 * n_c + sj]))
                    } else {
                        eval_k(hr, bih_pts_ref[3 * n_c + (j - 2 * n_c)])
                    }
                };
                if i == j {
                    base + reg_red[i]
                } else {
                    base
                }
            };

            let mv_cache = (cfg.solver_mode != BiharmonicSolverMode::SampleBased).then(|| {
                BihMatvecCache::build(
                    &bvh_full,
                    bih_pts_ref,
                    eps2,
                    tau,
                    solver_bh_eps,
                    Some(n_c),
                )
            });
            let matvec = |u: &[f64]| -> Vec<f64> {
                let mut w = vec![0.0; m_pts];
                for s in 0..n_c {
                    w[s] = u[s];
                    let bs = eta[s] * u[n_c + s];
                    w[n_c + s] = bs;
                    w[2 * n_c + s] = -bs;
                }
                w[(3 * n_c)..(3 * n_c + n_h)].copy_from_slice(&u[(2 * n_c)..(2 * n_c + n_h)]);
                let y_full = if let Some(ref cache) = mv_cache {
                    cache.matvec(&w)
                } else {
                    eval_bih_val_batch(
                        &bvh_full,
                        bih_pts_ref,
                        &w,
                        bih_pts_ref,
                        eps2,
                        tau,
                        solver_bh_eps,
                    )
                };
                let mut y = vec![0.0; m_red];
                for s in 0..n_c {
                    y[s] = y_full[s] + reg_red[s] * u[s];
                    y[n_c + s] =
                        eta[s] * (y_full[n_c + s] - y_full[2 * n_c + s]) + reg_red[n_c + s] * u[n_c + s];
                }
                for r in 0..n_h {
                    let hc = 2 * n_c + r;
                    y[hc] = y_full[3 * n_c + r] + reg_red[hc] * u[hc];
                }
                y
            };

            let (u_sol, stats) = solve_biharmonic_saddle(
                cfg.solver_mode,
                &dof_pos,
                &p_mat,
                &rhs,
                n_c,
                kernel,
                matvec,
                hss_cfg,
            );
            self.solve_stats = stats;
            self.bih_coeffs = vec![0.0; m_pts + 4];
            for s in 0..n_c {
                self.bih_coeffs[s] = u_sol[s];
                let bs = eta[s] * u_sol[n_c + s];
                self.bih_coeffs[n_c + s] = bs;
                self.bih_coeffs[2 * n_c + s] = -bs;
            }
            for r in 0..n_h {
                self.bih_coeffs[3 * n_c + r] = u_sol[2 * n_c + r];
            }
            self.bih_coeffs[m_pts..(m_pts + 4)].copy_from_slice(&u_sol[m_red..(m_red + 4)]);
            return Some(bvh_full);
        }

        // Standard foot-quadric offset pins:
        //   x_i, x_i ± δ n_in, x_i ± u b + 0.5 k_perp u^2 n_in
        let max_curv_sites = if cfg.max_bih_sites > 0 {
            n_c.min((720isize - 3 * (n_c as isize)).div_euclid(2).max(16) as usize)
        } else if cfg.solver_mode != BiharmonicSolverMode::SampleBased {
            n_c
        } else {
            n_c.min(480)
        };
        let curv_step = if n_c > max_curv_sites {
            n_c.div_ceil(max_curv_sites)
        } else {
            1
        };

        let mut vals = Vec::with_capacity(n_c * 3 + 2 * max_curv_sites + hull_pts.len());
        let mut regs = Vec::with_capacity(n_c * 3 + 2 * max_curv_sites + hull_pts.len());
        self.bih_pts.clear();

        let mut push_pt = |q: Vec3<f64>, hi: &Mat6, reg_s: f64| {
            let p = lie_point(q);
            self.bih_pts.push(q);
            vals.push(quad6(p, hi, p));
            regs.push(reg_s);
        };

        for (s, &i) in idx.iter().enumerate() {
            let hi = &lf.h_sigma[i];
            let delta = (0.25 * lf.d_nonlocal[i])
                .max(0.25 * l_ref)
                .min((0.04 * r_rms).max(1e-3));
            let u = (0.35 * lf.d_nonlocal[i])
                .max(0.35 * l_ref)
                .min((0.06 * r_rms).max(1.5e-3));
            let k_perp = lf.kappa_perp[i];
            let sag = lf.n_in[i] * (0.5 * k_perp * u * u);

            push_pt(self.pts[i], hi, reg_base + comp_curve);
            push_pt(self.pts[i] + lf.n_in[i] * delta, hi, reg_base + comp_off);
            push_pt(self.pts[i] - lf.n_in[i] * delta, hi, reg_base + comp_off);
            if s.is_multiple_of(curv_step) {
                push_pt(self.pts[i] + lf.bitangents[i] * u + sag, hi, reg_base + comp_off);
                push_pt(self.pts[i] - lf.bitangents[i] * u + sag, hi, reg_base + comp_off);
            }
        }
        self.bih_pts.extend_from_slice(&hull_pts);
        vals.extend_from_slice(&hull_vals);
        regs.extend_from_slice(&hull_reg);

        let m = self.bih_pts.len();
        let adj_full: Vec<usize> = (0..m).collect();
        let bvh_full = BvhTree::<1>::from_mesh_with_hasher(
            &self.bih_pts,
            &adj_full,
            &arp::UnitCubeHasher,
        );
        let p_mat: Vec<[f64; 4]> = self
            .bih_pts
            .iter()
            .map(|p| [1.0, p[0], p[1], p[2]])
            .collect();

        let bih_pts_ref = &self.bih_pts;
        let kernel = |i: usize, j: usize| -> f64 {
            let base = eval_k(bih_pts_ref[i], bih_pts_ref[j]);
            if i == j {
                base + regs[i]
            } else {
                base
            }
        };
        let mv_cache = (cfg.solver_mode != BiharmonicSolverMode::SampleBased).then(|| {
            BihMatvecCache::build(&bvh_full, bih_pts_ref, eps2, tau, solver_bh_eps, None)
        });
        let matvec = |u: &[f64]| -> Vec<f64> {
            let mut y = if let Some(ref cache) = mv_cache {
                cache.matvec(u)
            } else {
                eval_bih_val_batch(
                    &bvh_full,
                    bih_pts_ref,
                    u,
                    bih_pts_ref,
                    eps2,
                    tau,
                    solver_bh_eps,
                )
            };
            for (yi, (&ri, &ui)) in y.iter_mut().zip(regs.iter().zip(u.iter())) {
                *yi += ri * ui;
            }
            y
        };

        let (sol, stats) = solve_biharmonic_saddle(
            cfg.solver_mode,
            bih_pts_ref,
            &p_mat,
            &vals,
            n_c,
            kernel,
            matvec,
            hss_cfg,
        );
        self.solve_stats = stats;
        self.bih_coeffs = sol;
        Some(bvh_full)
    }

    #[inline]
    fn bih_policy(&self) -> BvhPolicy<f64> {
        if self.bh_eps > 0.0 {
            BvhPolicy::DiagBh {
                eps: self.bh_eps.clamp(0.10, 0.20),
            }
        } else {
            BvhPolicy::Exact
        }
    }

    /// Direct normalized Shepard blend of Lie-sphere foot quadrics `H_sigma`,
    /// evaluated via `calder::SourceHierarchy` + [`ShepardQuadricKernel`].
    pub fn eval_base_shepard_f(&self, x: Vec3<f64>) -> f64 {
        if self.pts.is_empty() {
            return 0.0;
        }
        let kernel = ShepardQuadricKernel {
            shepard_p: self.shepard_p,
        };
        let policy = BvhPolicy::from_diag_eps(self.bh_eps);
        let acc = self.shep_hier.eval(&kernel, &policy, &x).0;
        let inv_w = 1.0 / acc.w0.max(1e-30);
        let mut h0_21 = [0.0; 21];
        for k in 0..21 {
            h0_21[k] = acc.a0[k] * inv_w;
        }
        let h0 = unpack_sym6(&h0_21);
        let pq = lie_point(x);
        quad6(pq, &h0, pq)
    }

    /// Fast scalar field evaluation `f(x)` (`< 0` inside, `>= 0` outside).
    pub fn eval_f(&self, x: Vec3<f64>) -> f64 {
        if self.pts.is_empty() {
            return 0.0;
        }
        if self.mode == DupinFieldMode::DarbouxBiharmonic && !self.bih_pts.is_empty() {
            let m = self.bih_pts.len();
            let aff = self.bih_coeffs[m]
                + self.bih_coeffs[m + 1] * x[0]
                + self.bih_coeffs[m + 2] * x[1]
                + self.bih_coeffs[m + 3] * x[2];
            if let Some(ref hier) = self.bih_hier {
                let kernel = BiharmonicQuadrupoleKernel {
                    eps2: self.bih_eps2,
                    tau_eff: self.tau_eff,
                };
                return aff + hier.eval(&kernel, &self.bih_policy(), &x).0 .0;
            }
            let mut val = aff;
            for j in 0..m {
                let d = x - self.bih_pts[j];
                let rho = (d.norm_sq() + self.bih_eps2).sqrt();
                val += self.bih_coeffs[j] * eval_screened_bih_kernel(rho, self.tau_eff).0;
            }
            return val;
        }
        self.eval_base_shepard_f(x)
    }

    /// Analytic gradient `∇f(x)` pointing outward.
    pub fn eval_grad_f(&self, x: Vec3<f64>) -> Vec3<f64> {
        if self.pts.is_empty() {
            return Vec3::ZERO;
        }
        if self.mode == DupinFieldMode::DarbouxBiharmonic && !self.bih_pts.is_empty() {
            let m = self.bih_pts.len();
            let g_aff = Vec3::new(
                self.bih_coeffs[m + 1],
                self.bih_coeffs[m + 2],
                self.bih_coeffs[m + 3],
            );
            if let Some(ref hier) = self.bih_hier {
                let kernel = BiharmonicQuadrupoleKernel {
                    eps2: self.bih_eps2,
                    tau_eff: self.tau_eff,
                };
                return g_aff + hier.eval(&kernel, &self.bih_policy(), &x).0 .1;
            }
            let mut gval = g_aff;
            for j in 0..m {
                let cj = self.bih_coeffs[j];
                let d = x - self.bih_pts[j];
                let rho = (d.norm_sq() + self.bih_eps2).sqrt();
                let g1 = eval_screened_bih_kernel(rho, self.tau_eff).1;
                gval += d * (cj * g1 / rho);
            }
            return gval;
        }

        let kernel = ShepardQuadricKernel {
            shepard_p: self.shepard_p,
        };
        let policy = BvhPolicy::from_diag_eps(self.bh_eps);
        let acc = self.shep_hier.eval(&kernel, &policy, &x).0;
        let inv_w = 1.0 / acc.w0.max(1e-30);
        let mut h0_21 = [0.0; 21];
        for k in 0..21 {
            h0_21[k] = acc.a0[k] * inv_w;
        }
        let h0 = unpack_sym6(&h0_21);
        let a1 = [
            unpack_sym6(&acc.a1[0]),
            unpack_sym6(&acc.a1[1]),
            unpack_sym6(&acc.a1[2]),
        ];
        let pq = lie_point(x);
        let mut gval = Vec3::ZERO;
        for a in 0..3 {
            let mut h1 = [[0.0; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    h1[r][c] = (a1[a][r][c] - h0[r][c] * acc.w1[a]) * inv_w;
                }
            }
            gval[a] = 2.0 * quad6(dp_da(x, a), &h0, pq) + quad6(pq, &h1, pq);
        }
        gval
    }

    /// Combined `(f(x), ∇f(x))` evaluation sharing kernel distances in a single pass.
    pub fn eval_val_grad(&self, x: Vec3<f64>) -> (f64, Vec3<f64>) {
        if self.mode == DupinFieldMode::DarbouxBiharmonic && !self.bih_pts.is_empty() {
            let m = self.bih_pts.len();
            let g_aff = Vec3::new(
                self.bih_coeffs[m + 1],
                self.bih_coeffs[m + 2],
                self.bih_coeffs[m + 3],
            );
            let f_aff = self.bih_coeffs[m] + g_aff.dot(x);
            if let Some(ref hier) = self.bih_hier {
                let kernel = BiharmonicQuadrupoleKernel {
                    eps2: self.bih_eps2,
                    tau_eff: self.tau_eff,
                };
                let (v, g) = hier.eval(&kernel, &self.bih_policy(), &x).0;
                return (f_aff + v, g_aff + g);
            }
        }
        (self.eval_f(x), self.eval_grad_f(x))
    }

    /// Full evaluation returning value, gradient, Hessian, inward normal, tangent basis, and
    /// Weingarten shape operator `S`.
    pub fn eval(&self, x: Vec3<f64>, t_hint: Option<Vec3<f64>>) -> DupinSample {
        let f: f64;
        let gval: Vec3<f64>;
        let mut hval = [[0.0; 3]; 3];

        if self.mode == DupinFieldMode::DarbouxBiharmonic && !self.bih_pts.is_empty() {
            let m = self.bih_pts.len();
            let mut g_acc = Vec3::new(
                self.bih_coeffs[m + 1],
                self.bih_coeffs[m + 2],
                self.bih_coeffs[m + 3],
            );
            let mut f_acc = self.bih_coeffs[m] + g_acc.dot(x);
            for j in 0..m {
                let cj = self.bih_coeffs[j];
                let d = x - self.bih_pts[j];
                let rho = (d.norm_sq() + self.bih_eps2).sqrt();
                let (g0, g1, g2) = eval_screened_bih_kernel(rho, self.tau_eff);
                let inv_r = 1.0 / rho;
                let a1 = g1 * inv_r;
                let a2 = (g2 - a1) * inv_r * inv_r;
                f_acc += cj * g0;
                g_acc += d * (cj * a1);
                for a in 0..3 {
                    for b in a..3 {
                        let d2 = cj * ((if a == b { a1 } else { 0.0 }) + a2 * d[a] * d[b]);
                        hval[a][b] += d2;
                        if b != a {
                            hval[b][a] += d2;
                        }
                    }
                }
            }
            f = f_acc;
            gval = g_acc;
        } else {
            f = self.eval_base_shepard_f(x);
            gval = self.eval_grad_f(x);
            let h = 1e-4 * self.knot_r_rms.max(1.0);
            for a in 0..3 {
                let mut ep = x;
                let mut em = x;
                ep[a] += h;
                em[a] -= h;
                let dg = (self.eval_grad_f(ep) - self.eval_grad_f(em)) * (0.5 / h);
                for r in 0..3 {
                    hval[r][a] = dg[r];
                }
            }
            for r in 0..3 {
                for c in (r + 1)..3 {
                    let s = 0.5 * (hval[r][c] + hval[c][r]);
                    hval[r][c] = s;
                    hval[c][r] = s;
                }
            }
        }

        let gn = gval.norm();
        let normal = if gn > 1e-12 {
            gval * (-1.0 / gn)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let th = t_hint.unwrap_or_else(|| {
            if normal[2].abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            }
        });
        let t_raw = th - normal * th.dot(normal);
        let tangent = if t_raw.norm() > 1e-12 {
            t_raw * (1.0 / t_raw.norm())
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let bitangent = tangent.cross(normal);

        let inv_gn = if gn > 1e-12 { 1.0 / gn } else { 0.0 };
        let basis = [tangent, bitangent];
        let mut shape_op = [[0.0; 2]; 2];
        for r in 0..2 {
            for c in 0..2 {
                let u = basis[r];
                let v = basis[c];
                let mut q = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        q += u[a] * hval[a][b] * v[b];
                    }
                }
                shape_op[r][c] = q * inv_gn;
            }
        }

        DupinSample {
            f,
            grad_f: gval,
            hess_f: hval,
            normal,
            tangent,
            bitangent,
            shape_op,
        }
    }

    pub fn eval_f_batch(&self, pts: &[Vec3<f64>]) -> Vec<f64> {
        pts.iter().map(|&p| self.eval_f(p)).collect()
    }

    pub fn eval_val_grad_batch(&self, pts: &[Vec3<f64>]) -> (Vec<f64>, Vec<Vec3<f64>>) {
        let mut vals = Vec::with_capacity(pts.len());
        let mut grads = Vec::with_capacity(pts.len());
        for &p in pts {
            let (v, g) = self.eval_val_grad(p);
            vals.push(v);
            grads.push(g);
        }
        (vals, grads)
    }

    /// Bounding box covering the curve and any biharmonic hull sites, padded by `pad_frac`.
    pub fn suggested_extents(&self, pad_frac: f64) -> [f64; 6] {
        let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &p in &self.pts {
            for d in 0..3 {
                bmin[d] = bmin[d].min(p[d]);
                bmax[d] = bmax[d].max(p[d]);
            }
        }
        for &p in &self.bih_pts {
            for d in 0..3 {
                bmin[d] = bmin[d].min(p[d] - 0.1 * self.knot_r_rms);
                bmax[d] = bmax[d].max(p[d] + 0.1 * self.knot_r_rms);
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
}
