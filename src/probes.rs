#![allow(clippy::needless_range_loop)]

//! Far-field closure manifolds, Möbius inversion boost, and rolling-sphere / groove probes
//! ported from `gaudi/albers/dupin_field.hpp`.

use std::f64::consts::PI;

use albers::linalg::sym_eigen;
use arp::{SpatialTree, Vec3};

use crate::local_fit::{mat3_id, mat3_outer, mat3_scale, mat3_sub, LocalFitResult, Mat3};

/// Outer closure manifold shape for pure-Willmore biharmonic Dupin coverage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarfieldShape {
    AutoFit,
    Sphere,
    Torus,
    Ellipsoid,
    MobiusInversion,
    Rolling,
    None,
}

/// Configuration for outer closure manifolds and interior groove spheres.
#[derive(Clone, Copy, Debug)]
pub struct ProbeConfig {
    pub farfield_shape: FarfieldShape,
    pub farfield_v: f64,
    pub farfield_r_scale: f64,
    pub farfield_slope: f64,
    pub farfield_sites: usize,
    pub groove_max_sites: usize,
    pub groove_clear_frac: f64,
    pub groove_curv_scale: f64,
    pub groove_min_rms_frac: f64,
    pub groove_min_seg_scale: f64,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            farfield_shape: FarfieldShape::Rolling,
            farfield_v: 0.1,
            farfield_r_scale: 1.5,
            farfield_slope: 0.35,
            farfield_sites: 48,
            groove_max_sites: 64,
            groove_clear_frac: 0.46,
            groove_curv_scale: 0.85,
            groove_min_rms_frac: 0.015,
            groove_min_seg_scale: 0.6,
        }
    }
}

/// One exterior rolling-sphere or interior groove probe site.
#[derive(Clone, Copy, Debug)]
pub struct FarProbe {
    pub pos: Vec3<f64>,
    pub n_out: Vec3<f64>,
    pub radius: f64,
    pub is_groove: bool,
}

/// Fitted PCA/area-vector basis and Möbius-inversion geometry for outer closure.
#[derive(Clone, Copy, Debug)]
pub struct FarfieldGeom {
    pub e1: Vec3<f64>,
    pub e2: Vec3<f64>,
    pub e3: Vec3<f64>,
    pub r_maj: f64,
    pub r_tube: f64,
    pub r_ell: Vec3<f64>,
    pub resolved_shape: FarfieldShape,
    pub mob_beta: Vec3<f64>,
    pub mob_scale: f64,
    pub mob_r_maj: f64,
    pub mob_r_tube: f64,
    pub mob_r_ell: Vec3<f64>,
    pub mob_use_torus: bool,
    pub r_roll: f64,
}

/// Special conformal Möbius boost `M_b(d) = (d + |d|^2 b) / (1 + 2 b·d + |b|^2 |d|^2)` and its
/// exact `3x3` Jacobian `dM_b / dd`.
pub fn mobius_boost(d: Vec3<f64>, b: Vec3<f64>) -> (Vec3<f64>, Mat3) {
    let d2 = d.norm_sq();
    let b2 = b.norm_sq();
    let bd = b.dot(d);
    let den = (1.0 + 2.0 * bd + b2 * d2).max(1e-6);
    let out = (d + b * d2) * (1.0 / den);
    let dnum = [
        [1.0 + 2.0 * b[0] * d[0], 2.0 * b[0] * d[1], 2.0 * b[0] * d[2]],
        [2.0 * b[1] * d[0], 1.0 + 2.0 * b[1] * d[1], 2.0 * b[1] * d[2]],
        [2.0 * b[2] * d[0], 2.0 * b[2] * d[1], 1.0 + 2.0 * b[2] * d[2]],
    ];
    let dden = b * 2.0 + d * (2.0 * b2);
    let jac = mat3_scale(&mat3_sub(&dnum, &mat3_outer(out, dden)), 1.0 / den);
    (out, jac)
}

impl FarfieldGeom {
    /// Fit PCA/area-vector far-field frame and Möbius boost parameters from the curve.
    pub fn fit(pts: &[Vec3<f64>], lf: &LocalFitResult, cfg: &ProbeConfig) -> Self {
        let n = pts.len();
        let mean = lf.knot_mean;
        let r_rms = lf.knot_r_rms;
        let r_max = lf.knot_r_max;

        let mut area_vec = Vec3::ZERO;
        let mut cov = [[0.0_f64; 3]; 3];
        for i in 0..n {
            let p0 = pts[i] - mean;
            let p1 = pts[lf.nxt[i]] - mean;
            area_vec += p0.cross(p1) * 0.5;
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += p0[r] * p0[c];
                }
            }
        }
        let inv_n = 1.0 / (n.max(1) as f64);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] *= inv_n;
            }
        }
        let (_, evecs) = sym_eigen::<3>(cov);
        let e3 = if area_vec.norm() > 1e-4 * r_rms * r_rms {
            area_vec * (1.0 / area_vec.norm())
        } else {
            let v = Vec3::new(evecs[0][0], evecs[1][0], evecs[2][0]);
            let vl = v.norm();
            if vl > 1e-12 {
                v * (1.0 / vl)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            }
        };

        let u_ref = if e3[2].abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let t1_raw = u_ref - e3 * u_ref.dot(e3);
        let t1 = t1_raw * (1.0 / t1_raw.norm().max(1e-12_f64));
        let t2 = e3.cross(t1);

        let mut cov2 = [[0.0_f64; 2]; 2];
        for &p in pts {
            let d = p - mean;
            let u1 = d.dot(t1);
            let u2 = d.dot(t2);
            cov2[0][0] += u1 * u1;
            cov2[0][1] += u1 * u2;
            cov2[1][0] += u1 * u2;
            cov2[1][1] += u2 * u2;
        }
        let (_, evecs2) = sym_eigen::<2>(cov2);
        let e1_raw = t1 * evecs2[0][1] + t2 * evecs2[1][1];
        let e1 = if e1_raw.norm() > 1e-12 {
            e1_raw * (1.0 / e1_raw.norm())
        } else {
            t1
        };
        let e2 = e3.cross(e1);

        let mut rho_sum = 0.0;
        for &p in pts {
            let d = p - mean;
            let c1 = d.dot(e1);
            let c2 = d.dot(e2);
            rho_sum += (c1 * c1 + c2 * c2).sqrt();
        }
        let r_maj = rho_sum * inv_n;

        let mut tube_max = 0.0_f64;
        let mut ell_max = Vec3::<f64>::ZERO;
        for &p in pts {
            let d = p - mean;
            let c1 = d.dot(e1);
            let c2 = d.dot(e2);
            let c3 = d.dot(e3);
            let rho = (c1 * c1 + c2 * c2).sqrt();
            tube_max = tube_max.max(((rho - r_maj) * (rho - r_maj) + c3 * c3).sqrt());
            ell_max[0] = ell_max[0].max(c1.abs());
            ell_max[1] = ell_max[1].max(c2.abs());
            ell_max[2] = ell_max[2].max(c3.abs());
        }
        let r_tube = tube_max.max(0.15 * r_rms);
        let r_ell = Vec3::new(
            ell_max[0].max(0.15 * r_rms),
            ell_max[1].max(0.15 * r_rms),
            ell_max[2].max(0.15 * r_rms),
        );

        let ff_r_scale = cfg.farfield_r_scale.max(1.0);
        let resolved_shape = match cfg.farfield_shape {
            FarfieldShape::AutoFit => {
                if r_maj > 1.12 * ff_r_scale * r_tube {
                    FarfieldShape::Torus
                } else {
                    FarfieldShape::Ellipsoid
                }
            }
            other => other,
        };

        let mut mob_beta = Vec3::ZERO;
        let mob_scale = r_max;
        let mut mob_r_maj = r_maj;
        let mut mob_r_tube = r_tube;
        let mut mob_r_ell = r_ell;
        let mut mob_use_torus = r_maj > 1.12 * ff_r_scale * r_tube;

        if resolved_shape == FarfieldShape::MobiusInversion {
            let inv_l = 1.0 / mob_scale.max(1e-4);
            let mut dn = Vec::with_capacity(n);
            let mut d_bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut d_bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut r2_bar = 0.0;
            let mut w_tot = 0.0;
            for i in 0..n {
                let v = (pts[i] - mean) * inv_l;
                dn.push(v);
                for d in 0..3 {
                    d_bmin[d] = d_bmin[d].min(v[d]);
                    d_bmax[d] = d_bmax[d].max(v[d]);
                }
                r2_bar += lf.w_seg[i] * v.norm_sq();
                w_tot += lf.w_seg[i];
            }
            let inv_w = 1.0 / w_tot.max(1e-12);
            r2_bar *= inv_w;
            let mut asym = Vec3::ZERO;
            for i in 0..n {
                asym += dn[i] * (lf.w_seg[i] * (dn[i].norm_sq() - r2_bar));
            }
            asym *= inv_w;
            let box_mid = (d_bmin + d_bmax) * 0.5;
            let mut beta_raw = asym * (-1.25) - box_mid * 0.45;
            let beta_cap = 0.32 / ff_r_scale;
            let bn = beta_raw.norm();
            if bn > beta_cap {
                beta_raw *= beta_cap / bn;
            }
            mob_beta = beta_raw;

            let mut m_rho = 0.0;
            let mut u_pts = Vec::with_capacity(n);
            for &v in &dn {
                let (u, _) = mobius_boost(v, -mob_beta);
                let up = u * mob_scale;
                let c1 = up.dot(e1);
                let c2 = up.dot(e2);
                m_rho += (c1 * c1 + c2 * c2).sqrt();
                u_pts.push(up);
            }
            mob_r_maj = m_rho * inv_n;
            let mut m_tube = 0.0_f64;
            let mut m_ell = Vec3::<f64>::ZERO;
            for up in u_pts {
                let c1 = up.dot(e1);
                let c2 = up.dot(e2);
                let c3 = up.dot(e3);
                let rho = (c1 * c1 + c2 * c2).sqrt();
                m_tube = m_tube.max(((rho - mob_r_maj) * (rho - mob_r_maj) + c3 * c3).sqrt());
                m_ell[0] = m_ell[0].max(c1.abs());
                m_ell[1] = m_ell[1].max(c2.abs());
                m_ell[2] = m_ell[2].max(c3.abs());
            }
            mob_r_tube = m_tube.max(0.15 * r_rms);
            mob_r_ell = Vec3::new(
                m_ell[0].max(0.15 * r_rms),
                m_ell[1].max(0.15 * r_rms),
                m_ell[2].max(0.15 * r_rms),
            );
            mob_use_torus = mob_r_maj > 1.12 * ff_r_scale * mob_r_tube;
        }

        let r_roll = (0.45 * ff_r_scale * r_tube.max(0.25 * r_rms))
            .clamp(0.22 * r_rms, 1.35 * r_max);

        Self {
            e1,
            e2,
            e3,
            r_maj,
            r_tube,
            r_ell,
            resolved_shape,
            mob_beta,
            mob_scale,
            mob_r_maj,
            mob_r_tube,
            mob_r_ell,
            mob_use_torus,
            r_roll,
        }
    }

    pub fn shell_radius(&self, lf: &LocalFitResult, cfg: &ProbeConfig) -> f64 {
        let ff_r_scale = cfg.farfield_r_scale.max(1.0);
        match self.resolved_shape {
            FarfieldShape::Sphere => (ff_r_scale * lf.knot_r_max).max(1.1 * lf.knot_r_rms),
            FarfieldShape::Torus => {
                (self.r_maj + ff_r_scale * self.r_tube).max(1.1 * lf.knot_r_rms)
            }
            FarfieldShape::Ellipsoid => {
                let m = self.r_ell[0].max(self.r_ell[1]).max(self.r_ell[2]);
                (ff_r_scale * m).max(1.1 * lf.knot_r_rms)
            }
            _ => (ff_r_scale * lf.knot_r_max).max(1.1 * lf.knot_r_rms),
        }
    }
}

/// Build exterior rolling-sphere probes and oriented interior groove probes.
pub fn build_rolling_probes<F: Fn(Vec3<f64>) -> f64>(
    pts: &[Vec3<f64>],
    lf: &LocalFitResult,
    fg: &FarfieldGeom,
    cfg: &ProbeConfig,
    eval_base_shepard: F,
) -> Vec<FarProbe> {
    let mut probes = Vec::new();
    if pts.is_empty() {
        return probes;
    }
    let ff_v = cfg.farfield_v.max(0.0);
    let ff_r_scale = cfg.farfield_r_scale.max(1.0);
    let r_roll = fg.r_roll;
    let r_far = lf.knot_r_max + 2.5 * r_roll;
    let r_cap = (ff_r_scale * fg.r_tube.max(0.55 * lf.knot_r_rms)).max(0.85 * r_roll);
    let ell_min = fg.r_ell[0].min(fg.r_ell[1]).min(fg.r_ell[2]);
    let r_cap_z = (ff_r_scale * ell_min).max(0.85 * r_roll);

    let nearest_pt = |p: Vec3<f64>| -> (f64, usize) {
        if let Some((idx, dist)) = lf.bvh.find_nearest_with_dist(&[p]) {
            (dist, idx)
        } else {
            let mut best_d2 = f64::INFINITY;
            let mut best_j = 0;
            for (j, &q) in pts.iter().enumerate() {
                let d2 = (p - q).norm_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_j = j;
                }
            }
            (best_d2.sqrt(), best_j)
        }
    };

    let cast_probe = |dir: Vec3<f64>| -> FarProbe {
        let dl = dir.norm();
        let d = if dl > 1e-12 {
            dir * (1.0 / dl)
        } else {
            fg.e3
        };
        let t_max = (r_far - r_cap_z.max(0.45 * lf.knot_r_rms)).max(0.1 * r_roll);
        let mut t = 0.0;
        let mut t_prev = 0.0;
        let mut hit = false;
        let mut hit_j = 0usize;
        for _ in 0..28 {
            let p = lf.knot_mean + d * (r_far - t);
            let (dist, j) = nearest_pt(p);
            if dist <= r_roll * 1.005 {
                hit = true;
                hit_j = j;
                break;
            }
            t_prev = t;
            t += (0.85 * (dist - r_roll)).max(0.05 * r_roll);
            if t >= t_max {
                break;
            }
        }
        if hit {
            let mut lo = t_prev;
            let mut hi = t;
            for _ in 0..8 {
                let mid = 0.5 * (lo + hi);
                let pm = lf.knot_mean + d * (r_far - mid);
                let (dist, j) = nearest_pt(pm);
                if dist <= r_roll {
                    hi = mid;
                    hit_j = j;
                } else {
                    lo = mid;
                }
            }
            let p_hit = lf.knot_mean + d * (r_far - hi);
            let n_raw = p_hit - pts[hit_j];
            let nn = n_raw.norm();
            let n_out = if nn > 1e-12 { n_raw * (1.0 / nn) } else { d };
            FarProbe {
                pos: p_hit,
                n_out,
                radius: r_roll,
                is_groove: false,
            }
        } else {
            FarProbe {
                pos: lf.knot_mean + d * r_cap,
                n_out: d,
                radius: r_roll,
                is_groove: false,
            }
        }
    };

    let n_init = cfg.farfield_sites.clamp(16, 48);
    let n_quads = (n_init + 3).div_ceil(4).max(4);
    let mut dirs = Vec::with_capacity(n_quads * 4);
    let ga = PI * (3.0 - 5.0_f64.sqrt());
    for k in 0..n_quads {
        let kf = k as f64;
        let cz = (kf + 0.5) / (n_quads as f64);
        let rad = (1.0 - cz * cz).max(0.0).sqrt();
        let theta = 0.5 * ga * kf;
        let d_xy = fg.e1 * (theta.cos() * rad) + fg.e2 * (theta.sin() * rad);
        let d_z = fg.e3 * cz;
        for v in [d_xy + d_z, d_xy - d_z, -d_xy + d_z, -d_xy - d_z] {
            let vl = v.norm();
            dirs.push(if vl > 1e-12 { v * (1.0 / vl) } else { fg.e3 });
        }
    }
    for &d in &dirs {
        probes.push(cast_probe(d));
    }

    // Symmetrically densify where base Shepard sheet stays open.
    let open_thresh = 0.15 * ff_v * lf.knot_r_rms;
    let mut extra_budget = 16usize;
    for q_idx in 0..n_quads {
        if extra_budget == 0 {
            break;
        }
        let k0 = 4 * q_idx;
        let any_open = (0..4).any(|s| eval_base_shepard(probes[k0 + s].pos) <= open_thresh);
        if !any_open {
            continue;
        }
        let d0 = dirs[k0];
        let (c1, c2, c3) = (d0.dot(fg.e1), d0.dot(fg.e2), d0.dot(fg.e3));
        let u_ref = if c3.abs() < 0.9 { fg.e3 } else { fg.e1 };
        let t1_raw = u_ref - d0 * u_ref.dot(d0);
        let t1 = t1_raw * (1.0 / t1_raw.norm().max(1e-12_f64));
        let off = t1 * 0.22;
        let (o1, o2, o3) = (off.dot(fg.e1), off.dot(fg.e2), off.dot(fg.e3));
        let subs = [
            fg.e1 * (c1 + o1) + fg.e2 * (c2 + o2) + fg.e3 * (c3 + o3),
            fg.e1 * (c1 + o1) + fg.e2 * (c2 + o2) - fg.e3 * (c3 + o3),
            fg.e1 * (-(c1 + o1)) - fg.e2 * (c2 + o2) + fg.e3 * (c3 + o3),
            fg.e1 * (-(c1 + o1)) - fg.e2 * (c2 + o2) - fg.e3 * (c3 + o3),
        ];
        for ds in subs {
            if extra_budget == 0 {
                break;
            }
            let pr = cast_probe(ds);
            let min_sep2 = (0.32 * pr.radius) * (0.32 * pr.radius);
            if !probes.iter().any(|ex| (ex.pos - pr.pos).norm_sq() < min_sep2) {
                probes.push(pr);
                extra_budget -= 1;
            }
        }
    }

    // Add interior oriented groove spheres bounded by non-local clearance & 1 / |k_neg|.
    let n_pts = pts.len();
    let groove_target = n_pts.min(cfg.groove_max_sites);
    if let Some(q) = n_pts.checked_div(groove_target) {
        let g_step = q.max(1);
        let g_clear = cfg.groove_clear_frac.clamp(0.05, 0.95);
        let g_curv = cfg.groove_curv_scale.max(0.05);
        let g_min_rms = cfg.groove_min_rms_frac.max(1e-4);
        let g_min_seg = cfg.groove_min_seg_scale.max(0.05);
        for i in (0..n_pts).step_by(g_step) {
            let r_clear_cap = g_clear * lf.d_nonlocal[i];
            let (evals, _) = sym_eigen::<2>(lf.s_darboux[i]);
            let k_neg = (-evals[0].min(evals[1])).max(0.0);
            let r_frame_cap = if k_neg > 1e-4 {
                r_roll.min(g_curv / k_neg)
            } else {
                r_roll
            };
            let r_floor = r_roll.min((g_min_seg * lf.l_ref).max(g_min_rms * lf.knot_r_rms));
            let r_g = r_clear_cap.min(r_frame_cap).clamp(r_floor, r_roll);
            if r_g >= 0.95 * r_roll {
                continue;
            }
            let r_clear = 0.95 * r_g;
            let sep2 = (0.75 * r_g) * (0.75 * r_g);
            let out_dirs = [
                -lf.n_in[i],
                lf.bitangents[i] * 0.85 - lf.n_in[i] * 0.52,
                lf.bitangents[i] * (-0.85) - lf.n_in[i] * 0.52,
            ];
            for od in out_dirs {
                let odl = od.norm();
                let u = if odl > 1e-12 { od * (1.0 / odl) } else { continue };
                let c_g = pts[i] + u * r_g;
                let (dist, j_near) = nearest_pt(c_g);
                if dist < r_clear {
                    continue;
                }
                if (c_g - pts[j_near]).dot(lf.n_in[j_near]) > 0.0 {
                    continue;
                }
                if eval_base_shepard(c_g) <= 0.0 {
                    continue;
                }
                if !probes.iter().any(|ex| (ex.pos - c_g).norm_sq() < sep2) {
                    let n_raw = c_g - pts[j_near];
                    let nn = n_raw.norm();
                    let n_out = if nn > 1e-12 { n_raw * (1.0 / nn) } else { u };
                    probes.push(FarProbe {
                        pos: c_g,
                        n_out,
                        radius: r_g,
                        is_groove: true,
                    });
                    break;
                }
            }
        }
    }

    // Keep unused warning away if future callers inspect mat3_id.
    let _ = mat3_id;
    probes
}

/// Sample outer closure sites into `(pos, value, reg)` triples including Hermite guard offsets.
pub fn collect_farfield_sites(
    lf: &LocalFitResult,
    fg: &FarfieldGeom,
    rolling_probes: &[FarProbe],
    cfg: &ProbeConfig,
    reg_hull: f64,
) -> (Vec<Vec3<f64>>, Vec<f64>, Vec<f64>) {
    let mut out_pts = Vec::new();
    let mut out_vals = Vec::new();
    let mut out_reg = Vec::new();

    if fg.resolved_shape == FarfieldShape::None || cfg.farfield_v <= 0.0 || cfg.farfield_sites < 12
    {
        return (out_pts, out_vals, out_reg);
    }

    let r_rms = lf.knot_r_rms;
    let v_outer = cfg.farfield_v * r_rms;
    let ff_r_scale = cfg.farfield_r_scale.max(1.0);
    let ff_slope = cfg.farfield_slope;
    let mut ff_sites: Vec<FarProbe> = Vec::with_capacity(cfg.farfield_sites + 16);

    let collect_torus = |sites: &mut Vec<FarProbe>, nu: usize, nv: usize, r_maj: f64, r_t: f64| {
        let hole_margin = r_maj - r_t;
        for iu in 0..nu {
            let u = 2.0 * PI * (iu as f64) / (nu as f64);
            let er = fg.e1 * u.cos() + fg.e2 * u.sin();
            let c_ring = lf.knot_mean + er * r_maj;
            for iv in 0..nv {
                let v = 2.0 * PI * ((iv as f64) + 0.5 * ((iu & 1) as f64)) / (nv as f64);
                let (cv, sv) = (v.cos(), v.sin());
                let rho = r_maj + r_t * cv;
                if (hole_margin <= 0.08 * r_t && rho <= 0.06 * r_t) || rho <= 0.06 * r_t {
                    continue;
                }
                let n_raw = er * cv + fg.e3 * sv;
                let n_tor = n_raw * (1.0 / n_raw.norm().max(1e-12));
                sites.push(FarProbe {
                    pos: c_ring + n_tor * r_t,
                    n_out: n_tor,
                    radius: r_t,
                    is_groove: false,
                });
            }
        }
    };

    let collect_ellipsoid = |sites: &mut Vec<FarProbe>, count: usize, rad3: Vec3<f64>| {
        let ga = PI * (3.0 - 5.0_f64.sqrt());
        for k in 0..count {
            let y = 1.0 - (2.0 * (k as f64) + 1.0) / (count as f64);
            let rad = (1.0 - y * y).max(0.0).sqrt();
            let theta = ga * (k as f64);
            let u = Vec3::new(theta.cos() * rad, y, theta.sin() * rad);
            let p_loc = Vec3::new(rad3[0] * u[0], rad3[1] * u[1], rad3[2] * u[2]);
            let n_loc = Vec3::new(
                u[0] / rad3[0].max(1e-4),
                u[1] / rad3[1].max(1e-4),
                u[2] / rad3[2].max(1e-4),
            );
            let q = lf.knot_mean + fg.e1 * p_loc[0] + fg.e2 * p_loc[1] + fg.e3 * p_loc[2];
            let nr = fg.e1 * n_loc[0] + fg.e2 * n_loc[1] + fg.e3 * n_loc[2];
            let n_out = nr * (1.0 / nr.norm().max(1e-12));
            sites.push(FarProbe {
                pos: q,
                n_out,
                radius: rad3[0].min(rad3[1]).min(rad3[2]),
                is_groove: false,
            });
        }
    };

    match fg.resolved_shape {
        FarfieldShape::Rolling if !rolling_probes.is_empty() => {
            ff_sites.extend_from_slice(rolling_probes);
        }
        FarfieldShape::MobiusInversion => {
            let nv = 6usize;
            let nu = cfg.farfield_sites.div_ceil(nv).max(8);
            if fg.mob_use_torus {
                collect_torus(
                    &mut ff_sites,
                    nu,
                    nv,
                    fg.mob_r_maj,
                    ff_r_scale * fg.mob_r_tube.max(1e-3),
                );
            } else {
                collect_ellipsoid(&mut ff_sites, cfg.farfield_sites, fg.mob_r_ell * ff_r_scale);
            }
            let inv_l = 1.0 / fg.mob_scale.max(1e-4);
            for pr in &mut ff_sites {
                let du = (pr.pos - lf.knot_mean) * inv_l;
                let (dx, j_fwd) = mobius_boost(du, fg.mob_beta);
                pr.pos = lf.knot_mean + dx * fg.mob_scale;
                let nw = Vec3::new(
                    j_fwd[0][0] * pr.n_out[0]
                        + j_fwd[0][1] * pr.n_out[1]
                        + j_fwd[0][2] * pr.n_out[2],
                    j_fwd[1][0] * pr.n_out[0]
                        + j_fwd[1][1] * pr.n_out[1]
                        + j_fwd[1][2] * pr.n_out[2],
                    j_fwd[2][0] * pr.n_out[0]
                        + j_fwd[2][1] * pr.n_out[1]
                        + j_fwd[2][2] * pr.n_out[2],
                );
                let nn = nw.norm();
                if nn > 1e-12 {
                    pr.n_out = nw * (1.0 / nn);
                }
            }
        }
        FarfieldShape::Torus => {
            let nv = 6usize;
            let nu = cfg.farfield_sites.div_ceil(nv).max(8);
            collect_torus(
                &mut ff_sites,
                nu,
                nv,
                fg.r_maj,
                ff_r_scale * fg.r_tube.max(1e-3),
            );
        }
        FarfieldShape::Ellipsoid => {
            collect_ellipsoid(&mut ff_sites, cfg.farfield_sites, fg.r_ell * ff_r_scale);
        }
        _ => {
            let rs = fg.shell_radius(lf, cfg);
            collect_ellipsoid(&mut ff_sites, cfg.farfield_sites, Vec3::new(rs, rs, rs));
        }
    }

    let n_hull = ff_sites.iter().filter(|p| !p.is_groove).count();
    let hermite_step = if n_hull > 24 {
        (n_hull / 24).max(1)
    } else {
        1
    };
    let dn = if ff_slope > 0.0 {
        (0.14 * r_rms).max(1e-3)
    } else {
        (0.22 * r_rms).max(1e-3)
    };
    let v_guard = if ff_slope > 0.0 {
        v_outer + ff_slope * cfg.farfield_v.max(1.0) * dn
    } else {
        1.5 * v_outer
    };

    let mut hull_idx = 0usize;
    for pr in &ff_sites {
        if !pr.is_groove {
            out_pts.push(pr.pos);
            out_vals.push(v_outer);
            out_reg.push(reg_hull);
            if hull_idx.is_multiple_of(hermite_step) {
                out_pts.push(pr.pos + pr.n_out * dn);
                out_vals.push(v_guard);
                out_reg.push(reg_hull);
            }
            hull_idx += 1;
        } else {
            let r_frac = (pr.radius / fg.r_roll.max(1e-4)).clamp(0.25, 1.0);
            out_pts.push(pr.pos);
            out_vals.push((v_outer * r_frac).min(0.95 * pr.radius));
            out_reg.push(reg_hull);
        }
    }

    (out_pts, out_vals, out_reg)
}
