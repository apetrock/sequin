//! Dual-bundle screened biharmonic field `ψ = f_n + i f_b` spanning `T_i^⊥ = span(n_i, b_i)`
//! and Poincaré–Steklov monopole/dipole multiplier readout (`docs/TODO.md` §33).

use arp::{BvhTree, Vec3};
use calder::hss::dense::LuFactor;
use calder::hss::DenseMat;
use calder::kernel::{BvhPolicy, SourceHierarchy};
use crate::curve::CurveComponents;

use crate::dupin::{eval_screened_bih_kernel, DupinField, DupinFieldConfig};
use crate::kernels::BiharmonicQuadrupoleKernel;
use crate::local_fit::build_local_fit;
use crate::probes::{build_rolling_probes, collect_farfield_sites, FarfieldGeom, FarfieldShape};
use crate::quadrature::{BihLeaf, BihMomentOp};

/// Outer boundary closure mode for the complementary bitangent / rectifying sheet `{f_b = 0}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RectifyingClosure {
    /// Pure decoupled-slope biharmonic trace `Δ²f_b - τ²Δf_b = 0` with zero artificial far-field pins.
    OpenTrace,
    /// Add outer rolling-sphere far-field closure probes (no interior groove pins) for a closed dual envelope.
    ClosedRolling,
    /// Add outer Möbius-inverted far-field closure probes (no interior groove pins) for a closed dual envelope.
    ClosedMobius,
}

/// Configuration for [`DualBundleField`].
#[derive(Clone, Copy, Debug)]
pub struct DualBundleConfig {
    pub dupin: DupinFieldConfig,
    pub rectifying_closure: RectifyingClosure,
    pub curve_compliance: f64,
    pub slope_compliance: f64,
    pub tension: f64,
    pub core_eps: f64,
    pub bh_eps: f64,
    pub max_sites: usize,
    pub flip_b: bool,
}

impl Default for DualBundleConfig {
    fn default() -> Self {
        Self {
            dupin: DupinFieldConfig::braid_planar_lightfield(),
            rectifying_closure: RectifyingClosure::OpenTrace,
            curve_compliance: 0.05,
            slope_compliance: 0.02,
            tension: 0.0,
            core_eps: 0.055,
            bh_eps: 0.25,
            max_sites: 0,
            flip_b: false,
        }
    }
}

/// Decoupled-slope screened biharmonic scalar field retaining its raw Poincaré–Steklov
/// monopole (`alpha`) and dipole (`beta`) Lagrange multipliers, evaluated via
/// `calder::SourceHierarchy` + [`BiharmonicQuadrupoleKernel`].
#[derive(Clone, Debug)]
pub struct BiharmonicScalarField {
    pub pts: Vec<Vec3<f64>>,
    pub coeffs: Vec<f64>,
    pub eps2: f64,
    pub tau_eff: f64,
    pub bh_eps: f64,
    /// Per-site monopole reaction multiplier `α_s` from `f(x_i) = 0`.
    pub alpha: Vec<f64>,
    /// Per-site dipole torque multiplier `β_s` from `∂_n f(x_i) = -1`.
    pub beta: Vec<f64>,
    bih_hier: Option<SourceHierarchy<BvhTree<1>, BihMomentOp>>,
}

impl BiharmonicScalarField {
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

    /// Evaluate `f(x)`.
    pub fn eval_f(&self, x: Vec3<f64>) -> f64 {
        if self.pts.is_empty() {
            return 0.0;
        }
        let m = self.pts.len();
        let aff = self.coeffs[m]
            + self.coeffs[m + 1] * x[0]
            + self.coeffs[m + 2] * x[1]
            + self.coeffs[m + 3] * x[2];
        if let Some(ref hier) = self.bih_hier {
            let kernel = BiharmonicQuadrupoleKernel {
                eps2: self.eps2,
                tau_eff: self.tau_eff,
            };
            return aff + hier.eval(&kernel, &self.bih_policy(), &x).0 .0;
        }
        let mut val = aff;
        for j in 0..m {
            let d = x - self.pts[j];
            let rho = (d.norm_sq() + self.eps2).sqrt();
            val += self.coeffs[j] * eval_screened_bih_kernel(rho, self.tau_eff).0;
        }
        val
    }

    /// Evaluate analytic gradient `∇f(x)`.
    pub fn eval_grad_f(&self, x: Vec3<f64>) -> Vec3<f64> {
        if self.pts.is_empty() {
            return Vec3::ZERO;
        }
        let m = self.pts.len();
        let g_aff = Vec3::new(self.coeffs[m + 1], self.coeffs[m + 2], self.coeffs[m + 3]);
        if let Some(ref hier) = self.bih_hier {
            let kernel = BiharmonicQuadrupoleKernel {
                eps2: self.eps2,
                tau_eff: self.tau_eff,
            };
            return g_aff + hier.eval(&kernel, &self.bih_policy(), &x).0 .1;
        }
        let mut g = g_aff;
        for j in 0..m {
            let cj = self.coeffs[j];
            let d = x - self.pts[j];
            let rho = (d.norm_sq() + self.eps2).sqrt();
            let g1 = eval_screened_bih_kernel(rho, self.tau_eff).1;
            g += d * (cj * g1 / rho);
        }
        g
    }

    /// Combined `(f(x), ∇f(x))` evaluation sharing radial distances.
    pub fn eval_val_grad(&self, x: Vec3<f64>) -> (f64, Vec3<f64>) {
        if self.pts.is_empty() {
            return (0.0, Vec3::ZERO);
        }
        let m = self.pts.len();
        let g_aff = Vec3::new(self.coeffs[m + 1], self.coeffs[m + 2], self.coeffs[m + 3]);
        let f_aff = self.coeffs[m] + g_aff.dot(x);
        if let Some(ref hier) = self.bih_hier {
            let kernel = BiharmonicQuadrupoleKernel {
                eps2: self.eps2,
                tau_eff: self.tau_eff,
            };
            let (v, g) = hier.eval(&kernel, &self.bih_policy(), &x).0;
            return (f_aff + v, g_aff + g);
        }
        (self.eval_f(x), self.eval_grad_f(x))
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
}

/// Complex dual-bundle evaluation `ψ(x) = f_n(x) + i f_b(x)` and transverse-intersection cosine.
#[derive(Clone, Copy, Debug)]
pub struct DualBundleSample {
    pub f_n: f64,
    pub f_b: f64,
    pub grad_n: Vec3<f64>,
    pub grad_b: Vec3<f64>,
    /// `∇f_n / |∇f_n| · ∇f_b / |∇f_b|` — near `0` along the knot where `{f_n=0} ⟂ {f_b=0}`.
    pub cos_angle: f64,
}

/// Paired normal Dupin coverage (`{f_n = 0}`) and complementary writhe / Seifert-rectifying
/// bitangent sheet (`{f_b = 0}`) with fractional-Sobolev trace multipliers `(α, β)`.
#[derive(Clone, Debug)]
pub struct DualBundleField {
    pub pts: Vec<Vec3<f64>>,
    pub tangents: Vec<Vec3<f64>>,
    pub n_in: Vec<Vec3<f64>>,
    pub bitangents: Vec<Vec3<f64>>,
    pub knot_r_rms: f64,
    pub normal_field: DupinField,
    pub normal_trace: BiharmonicScalarField,
    pub rectifying_field: BiharmonicScalarField,
    pub site_indices: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn solve_decoupled_biharmonic(
    curve_pts: &[Vec3<f64>],
    bundle_n: &[Vec3<f64>],
    d_nonlocal: &[f64],
    site_indices: &[usize],
    hull_pts: &[Vec3<f64>],
    hull_vals: &[f64],
    hull_reg: &[f64],
    r_rms: f64,
    l_ref: f64,
    core_eps: f64,
    bh_eps: f64,
    tension: f64,
    curve_compliance: f64,
    slope_compliance: f64,
) -> BiharmonicScalarField {
    let n_c = site_indices.len();
    let n_h = hull_pts.len();
    let m_pts = 3 * n_c + n_h;
    if n_c == 0 {
        return BiharmonicScalarField {
            pts: Vec::new(),
            coeffs: Vec::new(),
            eps2: 1e-6,
            tau_eff: 0.0,
            bh_eps,
            alpha: Vec::new(),
            beta: Vec::new(),
            bih_hier: None,
        };
    }

    let bih_eps = (0.25 * l_ref).clamp(1e-4 * r_rms, (core_eps * r_rms).max(1e-4));
    let eps2 = (bih_eps * bih_eps).max(1e-8);
    let tau_eff = tension.max(0.0) / r_rms.max(1e-4);
    let eval_k = |a: Vec3<f64>, b: Vec3<f64>| -> f64 {
        let rho = ((a - b).norm_sq() + eps2).sqrt();
        eval_screened_bih_kernel(rho, tau_eff).0
    };

    let mut pts = vec![Vec3::ZERO; m_pts];
    let mut eta = vec![0.0; n_c];
    let mut n_site = vec![Vec3::ZERO; n_c];
    for (s, &i) in site_indices.iter().enumerate() {
        let d = (0.25 * d_nonlocal[i])
            .max(0.25 * l_ref)
            .min((0.04 * r_rms).max(1e-3));
        eta[s] = 0.5 / d;
        n_site[s] = bundle_n[i];
        pts[s] = curve_pts[i];
        pts[n_c + s] = curve_pts[i] + bundle_n[i] * d;
        pts[2 * n_c + s] = curve_pts[i] - bundle_n[i] * d;
    }
    pts[3 * n_c..3 * n_c + n_h].copy_from_slice(hull_pts);

    let m_red = 2 * n_c + n_h;
    let n_sys = m_red + 4;
    let reg_base = (1e-9 * r_rms).max(1e-11);
    let comp_curve = curve_compliance.max(0.0) * r_rms;
    let inv_r = 1.0 / r_rms.max(1e-4);
    let reg_slope_base = (1e-9 * inv_r).max(1e-11);
    let comp_slope = slope_compliance.max(0.0) * inv_r;

    let mut a = DenseMat::zeros(n_sys, n_sys);
    let mut rhs = vec![0.0; n_sys];
    for i in 0..n_c {
        let p0i = pts[i];
        let ppi = pts[n_c + i];
        let pmi = pts[2 * n_c + i];
        for j in i..n_c {
            let p0j = pts[j];
            let ppj = pts[n_c + j];
            let pmj = pts[2 * n_c + j];

            let k00 = eval_k(p0i, p0j);
            a.set(i, j, k00);
            a.set(j, i, k00);

            let k0d = eta[j] * (eval_k(p0i, ppj) - eval_k(p0i, pmj));
            a.set(i, n_c + j, k0d);
            a.set(n_c + j, i, k0d);
            if i != j {
                let kd0 = eta[i] * (eval_k(ppi, p0j) - eval_k(pmi, p0j));
                a.set(n_c + i, j, kd0);
                a.set(j, n_c + i, kd0);
            }

            let kdd = eta[i]
                * eta[j]
                * (eval_k(ppi, ppj) - eval_k(ppi, pmj) - eval_k(pmi, ppj) + eval_k(pmi, pmj));
            a.set(n_c + i, n_c + j, kdd);
            a.set(n_c + j, n_c + i, kdd);
        }
        for (r, &hr) in hull_pts.iter().enumerate() {
            let hc = 2 * n_c + r;
            let k0h = eval_k(p0i, hr);
            a.set(i, hc, k0h);
            a.set(hc, i, k0h);
            let kdh = eta[i] * (eval_k(ppi, hr) - eval_k(pmi, hr));
            a.set(n_c + i, hc, kdh);
            a.set(hc, n_c + i, kdh);
        }
        a.set(i, m_red, 1.0);
        a.set(m_red, i, 1.0);
        for d in 0..3 {
            a.set(i, m_red + 1 + d, p0i[d]);
            a.set(m_red + 1 + d, i, p0i[d]);
            a.set(n_c + i, m_red + 1 + d, n_site[i][d]);
            a.set(m_red + 1 + d, n_c + i, n_site[i][d]);
        }
        a.add_at(i, i, reg_base + comp_curve);
        a.add_at(n_c + i, n_c + i, reg_slope_base + comp_slope);
        rhs[i] = 0.0;
        rhs[n_c + i] = -1.0;
    }
    for r in 0..n_h {
        let hr = hull_pts[r];
        let hc = 2 * n_c + r;
        for (q, &hq) in hull_pts.iter().enumerate().take(n_h).skip(r) {
            let khh = eval_k(hr, hq);
            a.set(hc, 2 * n_c + q, khh);
            a.set(2 * n_c + q, hc, khh);
        }
        a.set(hc, m_red, 1.0);
        a.set(m_red, hc, 1.0);
        for d in 0..3 {
            a.set(hc, m_red + 1 + d, hr[d]);
            a.set(m_red + 1 + d, hc, hr[d]);
        }
        a.add_at(hc, hc, hull_reg[r]);
        rhs[hc] = hull_vals[r];
    }

    let u_sol = LuFactor::factor(&a).solve(&rhs);
    let alpha = u_sol[..n_c].to_vec();
    let beta = u_sol[n_c..(2 * n_c)].to_vec();
    let mut coeffs = vec![0.0; m_pts + 4];
    for s in 0..n_c {
        coeffs[s] = alpha[s];
        let bs = eta[s] * beta[s];
        coeffs[n_c + s] = bs;
        coeffs[2 * n_c + s] = -bs;
    }
    coeffs[(3 * n_c)..(3 * n_c + n_h)].copy_from_slice(&u_sol[(2 * n_c)..(2 * n_c + n_h)]);
    coeffs[m_pts..(m_pts + 4)].copy_from_slice(&u_sol[m_red..(m_red + 4)]);

    let adj: Vec<usize> = (0..m_pts).collect();
    let bvh = BvhTree::<1>::from_mesh_with_hasher(&pts, &adj, &arp::UnitCubeHasher);
    let leaves: Vec<BihLeaf> = pts
        .iter()
        .zip(coeffs[..m_pts].iter())
        .map(|(&pos, &c)| BihLeaf { pos, c })
        .collect();
    let bih_hier = Some(SourceHierarchy::<BvhTree<1>, BihMomentOp>::from_orig(
        bvh, &leaves,
    ));
    BiharmonicScalarField {
        pts,
        coeffs,
        eps2,
        tau_eff,
        bh_eps,
        alpha,
        beta,
        bih_hier,
    }
}

impl DualBundleField {
    /// Build paired normal Dupin and complementary bitangent / rectifying biharmonic fields.
    pub fn build(
        pts: &[Vec3<f64>],
        comps: Option<&CurveComponents>,
        cfg: &DualBundleConfig,
    ) -> Self {
        let resolved_comps = comps
            .cloned()
            .unwrap_or_else(|| CurveComponents::single(pts.len()));
        let normal_field = DupinField::build(pts, Some(&resolved_comps), &cfg.dupin);
        let lf = build_local_fit(pts, &resolved_comps, &cfg.dupin.local_fit, cfg.core_eps);

        let n = pts.len();
        let site_indices: Vec<usize> = if cfg.max_sites > 0 && n > cfg.max_sites {
            let step = n.div_ceil(cfg.max_sites);
            (0..n).step_by(step).collect()
        } else {
            (0..n).collect()
        };

        let reg_base = (1e-9 * lf.knot_r_rms).max(1e-11);
        let (hull_pts, hull_vals, hull_reg) = match cfg.rectifying_closure {
            RectifyingClosure::OpenTrace => (Vec::new(), Vec::new(), Vec::new()),
            RectifyingClosure::ClosedRolling => {
                let mut pcfg = cfg.dupin.probes;
                pcfg.farfield_shape = FarfieldShape::Rolling;
                pcfg.groove_max_sites = 0;
                let fg = FarfieldGeom::fit(pts, &lf, &pcfg);
                let rolling = build_rolling_probes(pts, &lf, &fg, &pcfg, |x| {
                    normal_field.eval_base_shepard_f(x)
                });
                collect_farfield_sites(&lf, &fg, &rolling, &pcfg, reg_base)
            }
            RectifyingClosure::ClosedMobius => {
                let mut pcfg = cfg.dupin.probes;
                pcfg.farfield_shape = FarfieldShape::MobiusInversion;
                pcfg.groove_max_sites = 0;
                let fg = FarfieldGeom::fit(pts, &lf, &pcfg);
                collect_farfield_sites(&lf, &fg, &[], &pcfg, reg_base)
            }
        };

        let normal_trace = solve_decoupled_biharmonic(
            pts,
            &normal_field.n_in,
            &normal_field.d_nonlocal,
            &site_indices,
            &hull_pts,
            &hull_vals,
            &hull_reg,
            lf.knot_r_rms,
            lf.l_ref,
            cfg.core_eps,
            cfg.bh_eps,
            cfg.tension,
            cfg.curve_compliance,
            cfg.slope_compliance,
        );
        let flipped_b: Vec<Vec3<f64>>;
        let rect_normals: &[Vec3<f64>] = if cfg.flip_b {
            flipped_b = normal_field.bitangents.iter().map(|&v| -v).collect();
            &flipped_b
        } else {
            &normal_field.bitangents
        };
        let rectifying_field = solve_decoupled_biharmonic(
            pts,
            rect_normals,
            &normal_field.d_nonlocal,
            &site_indices,
            &hull_pts,
            &hull_vals,
            &hull_reg,
            lf.knot_r_rms,
            lf.l_ref,
            cfg.core_eps,
            cfg.bh_eps,
            cfg.tension,
            cfg.curve_compliance,
            cfg.slope_compliance,
        );

        Self {
            pts: pts.to_vec(),
            tangents: normal_field.tangents.clone(),
            n_in: normal_field.n_in.clone(),
            bitangents: normal_field.bitangents.clone(),
            knot_r_rms: lf.knot_r_rms,
            normal_field,
            normal_trace,
            rectifying_field,
            site_indices,
        }
    }

    /// Evaluate the complex dual-bundle field `ψ(x) = f_n(x) + i f_b(x)`.
    pub fn eval_complex(&self, x: Vec3<f64>) -> DualBundleSample {
        let (f_n, grad_n) = self.normal_trace.eval_val_grad(x);
        let (f_b, grad_b) = self.rectifying_field.eval_val_grad(x);
        let nn = grad_n.norm();
        let nb = grad_b.norm();
        let cos_angle = if nn > 1e-12 && nb > 1e-12 {
            grad_n.dot(grad_b) / (nn * nb)
        } else {
            0.0
        };
        DualBundleSample {
            f_n,
            f_b,
            grad_n,
            grad_b,
            cos_angle,
        }
    }

    /// Per-site Poincaré–Steklov monopole reaction force `-(α_n n_i + α_b b_i)` spanning `T_i^⊥`.
    pub fn trace_forces(&self) -> Vec<Vec3<f64>> {
        self.site_indices
            .iter()
            .enumerate()
            .map(|(s, &i)| {
                -(self.n_in[i] * self.normal_trace.alpha[s]
                    + self.bitangents[i] * self.rectifying_field.alpha[s])
            })
            .collect()
    }

    /// Per-site dipole torques `(β_n, β_b)`.
    pub fn dipole_torques(&self) -> Vec<(f64, f64)> {
        self.normal_trace
            .beta
            .iter()
            .copied()
            .zip(self.rectifying_field.beta.iter().copied())
            .collect()
    }

    /// Suggested bounding box covering the curve and primary Dupin hull with `pad_frac` margin.
    pub fn suggested_extents(&self, pad_frac: f64) -> [f64; 6] {
        self.normal_field.suggested_extents(pad_frac)
    }
}
