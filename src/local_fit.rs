#![allow(clippy::needless_range_loop)]

//! Local frames, cyclic `3x3`-block tridiagonal smoothing, Lie-dipole / quadric local fitting,
//! and Lie-sphere foot quadrics `H_sigma` ported from `gaudi/albers/dupin_field.hpp`.

use albers::lie_sphere::{
    lie_curvature_sphere, lie_infinity, lie_metric_mat, lie_plane, Mat6, Vec6,
};
use albers::linalg::{mat_mul, sym_eigen};
use arp::{BvhTree, Vec3};
use calder::kernel::SourceHierarchy;
use calder::pyramid::ComOp;
use calder::treecode::ExcludeBoxOpening;
use crate::curve::CurveComponents;

use crate::kernels::LieDipoleKernel;

pub type Mat3 = [[f64; 3]; 3];
pub type Mat2 = [[f64; 2]; 2];

#[inline]
pub fn mat3_zero() -> Mat3 {
    [[0.0; 3]; 3]
}

#[inline]
pub fn mat3_id() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[inline]
pub fn mat3_add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = mat3_zero();
    for r in 0..3 {
        for k in 0..3 {
            c[r][k] = a[r][k] + b[r][k];
        }
    }
    c
}

#[inline]
pub fn mat3_sub(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = mat3_zero();
    for r in 0..3 {
        for k in 0..3 {
            c[r][k] = a[r][k] - b[r][k];
        }
    }
    c
}

#[inline]
pub fn mat3_scale(a: &Mat3, s: f64) -> Mat3 {
    let mut c = mat3_zero();
    for r in 0..3 {
        for k in 0..3 {
            c[r][k] = a[r][k] * s;
        }
    }
    c
}

#[inline]
pub fn mat3_trans(a: &Mat3) -> Mat3 {
    let mut c = mat3_zero();
    for r in 0..3 {
        for k in 0..3 {
            c[k][r] = a[r][k];
        }
    }
    c
}

#[inline]
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = mat3_zero();
    for r in 0..3 {
        for k in 0..3 {
            let ark = a[r][k];
            for j in 0..3 {
                c[r][j] += ark * b[k][j];
            }
        }
    }
    c
}

#[inline]
pub fn mat3_vec(a: &Mat3, v: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    )
}

#[inline]
pub fn mat3_outer(u: Vec3<f64>, v: Vec3<f64>) -> Mat3 {
    [
        [u[0] * v[0], u[0] * v[1], u[0] * v[2]],
        [u[1] * v[0], u[1] * v[1], u[1] * v[2]],
        [u[2] * v[0], u[2] * v[1], u[2] * v[2]],
    ]
}

#[inline]
pub fn mat3_sym(a: &Mat3) -> Mat3 {
    let mut c = mat3_zero();
    for r in 0..3 {
        for k in 0..3 {
            c[r][k] = 0.5 * (a[r][k] + a[k][r]);
        }
    }
    c
}

#[inline]
pub fn mat3_trace(a: &Mat3) -> f64 {
    a[0][0] + a[1][1] + a[2][2]
}

#[inline]
pub fn mat3_det(a: &Mat3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

#[inline]
pub fn mat3_inv(a: &Mat3) -> Option<Mat3> {
    let det = mat3_det(a);
    if !det.is_finite() || det.abs() < 1e-28 {
        return None;
    }
    let inv_d = 1.0 / det;
    Some([
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_d,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_d,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_d,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv_d,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_d,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_d,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_d,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_d,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_d,
        ],
    ])
}

#[inline]
fn mat34_mul(a: &Mat3, b: &[[f64; 4]; 3]) -> [[f64; 4]; 3] {
    let mut c = [[0.0; 4]; 3];
    for r in 0..3 {
        for j in 0..4 {
            c[r][j] = a[r][0] * b[0][j] + a[r][1] * b[1][j] + a[r][2] * b[2][j];
        }
    }
    c
}

#[inline]
fn mat34_sub(a: &[[f64; 4]; 3], b: &[[f64; 4]; 3]) -> [[f64; 4]; 3] {
    let mut c = [[0.0; 4]; 3];
    for r in 0..3 {
        for j in 0..4 {
            c[r][j] = a[r][j] - b[r][j];
        }
    }
    c
}

#[inline]
fn col0(m: &[[f64; 4]; 3]) -> Vec3<f64> {
    Vec3::new(m[0][0], m[1][0], m[2][0])
}

#[inline]
fn right3(m: &[[f64; 4]; 3]) -> Mat3 {
    [
        [m[0][1], m[0][2], m[0][3]],
        [m[1][1], m[1][2], m[1][3]],
        [m[2][1], m[2][2], m[2][3]],
    ]
}

#[inline]
fn set_right3(m: &mut [[f64; 4]; 3], r: &Mat3) {
    for row in 0..3 {
        m[row][1] = r[row][0];
        m[row][2] = r[row][1];
        m[row][3] = r[row][2];
    }
}

/// Exact `O(m)` SPD cyclic `3x3`-block tridiagonal solver (Thomas elimination + rank-3 Woodbury
/// wrap-edge update), mirroring `dupin_field.hpp::solve_cyclic_tridiag3`:
/// `min sum_k 1/2 y_k^T D_k y_k - b_k^T y_k + 1/2 sum_k w_k ||R_k y_{k+1} - y_k||^2`.
pub fn solve_cyclic_tridiag3(
    d_base: &[Mat3],
    w_edge: &[f64],
    r_edge: &[Mat3],
    rhs: &[Vec3<f64>],
) -> Vec<Vec3<f64>> {
    let m = d_base.len();
    let mut out = vec![Vec3::ZERO; m];
    if m == 0 {
        return out;
    }
    let reg = mat3_scale(&mat3_id(), 1e-8);
    if m == 1 {
        let d0 = mat3_add(&mat3_sym(&d_base[0]), &reg);
        if let Some(inv) = mat3_inv(&d0) {
            out[0] = mat3_vec(&inv, rhs[0]);
        }
        return out;
    }
    if m == 2 {
        let mut a = [[0.0_f64; 6]; 6];
        let d0 = mat3_add(&mat3_sym(&d_base[0]), &reg);
        let d1 = mat3_add(&mat3_sym(&d_base[1]), &reg);
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] = d0[r][c];
                a[r + 3][c + 3] = d1[r][c];
            }
        }
        for e in 0..2 {
            let w = w_edge[e].max(0.0);
            if w <= 0.0 {
                continue;
            }
            let r_mat = r_edge[e];
            let rtr = mat3_mul(&mat3_trans(&r_mat), &r_mat);
            for r in 0..3 {
                for c in 0..3 {
                    if e == 0 {
                        a[r][c] += if r == c { w } else { 0.0 };
                        a[r + 3][c + 3] += w * rtr[r][c];
                        a[r][c + 3] -= w * r_mat[r][c];
                        a[r + 3][c] -= w * r_mat[c][r];
                    } else {
                        a[r + 3][c + 3] += if r == c { w } else { 0.0 };
                        a[r][c] += w * rtr[r][c];
                        a[r + 3][c] -= w * r_mat[r][c];
                        a[r][c + 3] -= w * r_mat[c][r];
                    }
                }
            }
        }
        let b = [rhs[0][0], rhs[0][1], rhs[0][2], rhs[1][0], rhs[1][1], rhs[1][2]];
        if let Some(sol) = albers::linalg::solve_linear(a, b) {
            out[0] = Vec3::new(sol[0], sol[1], sol[2]);
            out[1] = Vec3::new(sol[3], sol[4], sol[5]);
        }
        return out;
    }

    let mut d = vec![mat3_zero(); m];
    let mut u = vec![mat3_zero(); m - 1];
    for k in 0..m {
        d[k] = mat3_add(&mat3_sym(&d_base[k]), &reg);
    }
    for k in 0..(m - 1) {
        let w = w_edge[k].max(0.0);
        if w > 0.0 {
            let r_mat = r_edge[k];
            let rtr = mat3_mul(&mat3_trans(&r_mat), &r_mat);
            d[k] = mat3_add(&d[k], &mat3_scale(&mat3_id(), w));
            d[k + 1] = mat3_add(&d[k + 1], &mat3_scale(&rtr, w));
            u[k] = mat3_scale(&r_mat, -w);
        }
    }

    let w_last = w_edge[m - 1].max(0.0);
    let sw = w_last.sqrt();
    let r_last = r_edge[m - 1];
    let mut f = vec![[[0.0_f64; 4]; 3]; m];
    for k in 0..m {
        f[k][0][0] = rhs[k][0];
        f[k][1][0] = rhs[k][1];
        f[k][2][0] = rhs[k][2];
    }
    if w_last > 0.0 {
        set_right3(&mut f[0], &mat3_scale(&mat3_trans(&r_last), sw));
        set_right3(&mut f[m - 1], &mat3_scale(&mat3_id(), -sw));
    }

    let mut inv_d = vec![mat3_zero(); m];
    for k in 0..m {
        let mut dk = d[k];
        if k > 0 {
            let km = mat3_mul(&mat3_trans(&u[k - 1]), &inv_d[k - 1]);
            dk = mat3_sub(&dk, &mat3_mul(&km, &u[k - 1]));
            f[k] = mat34_sub(&f[k], &mat34_mul(&km, &f[k - 1]));
        }
        dk = mat3_sym(&dk);
        let tr = mat3_trace(&dk).max(1e-8);
        if mat3_det(&dk) <= 1e-18 * tr * tr * tr {
            dk = mat3_add(&dk, &mat3_scale(&mat3_id(), 1e-8 * tr));
        }
        inv_d[k] = mat3_inv(&dk).unwrap_or_else(|| mat3_scale(&mat3_id(), 1.0 / tr));
    }

    let mut x = vec![[[0.0_f64; 4]; 3]; m];
    x[m - 1] = mat34_mul(&inv_d[m - 1], &f[m - 1]);
    for k in (0..(m - 1)).rev() {
        let tmp = mat34_sub(&f[k], &mat34_mul(&u[k], &x[k + 1]));
        x[k] = mat34_mul(&inv_d[k], &tmp);
    }

    if w_last > 0.0 {
        let vt_z0 = (mat3_vec(&r_last, col0(&x[0])) - col0(&x[m - 1])) * sw;
        let vt_z = mat3_scale(
            &mat3_sub(&mat3_mul(&r_last, &right3(&x[0])), &right3(&x[m - 1])),
            sw,
        );
        let cap = mat3_add(&mat3_id(), &vt_z);
        let gamma = mat3_inv(&cap)
            .map(|inv| mat3_vec(&inv, vt_z0))
            .unwrap_or(Vec3::ZERO);
        for k in 0..m {
            out[k] = col0(&x[k]) - mat3_vec(&right3(&x[k]), gamma);
        }
    } else {
        for k in 0..m {
            out[k] = col0(&x[k]);
        }
    }
    out
}

/// Local surface model used to infer contact frames and foot quadrics `H_sigma`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalFitShape {
    /// Conformal bipolar Lie contact-sphere dipole (`braid_planar_demo.hpp` default).
    LieDipole,
    /// Fallback curvature-based Hermite estimate along the curve.
    Quadric,
}

/// Parameters for the conformal bipolar Lie contact-sphere dipole fit.
#[derive(Clone, Copy, Debug)]
pub struct LieDipoleParams {
    pub p: f64,
    pub skip_hops: usize,
    pub eps_frac: f64,
    pub min_coherence: f64,
    pub bh_eps: f64,
}

impl Default for LieDipoleParams {
    fn default() -> Self {
        Self {
            p: 3.5,
            skip_hops: 4,
            eps_frac: 0.25,
            min_coherence: 0.15,
            bh_eps: 0.25,
        }
    }
}

/// Local fitting and cyclic smoothing configuration.
#[derive(Clone, Copy, Debug)]
pub struct LocalFitConfig {
    pub shape: LocalFitShape,
    pub grad_smooth_w: f64,
    pub shape_smooth_w: f64,
    pub ref_seg_len: f64,
    pub lie_dipole: LieDipoleParams,
}

impl Default for LocalFitConfig {
    fn default() -> Self {
        Self {
            shape: LocalFitShape::LieDipole,
            grad_smooth_w: 0.80,
            shape_smooth_w: 0.80,
            ref_seg_len: 0.0,
            lie_dipole: LieDipoleParams::default(),
        }
    }
}

/// Per-vertex local frames, curvature operators, and Lie-sphere foot quadrics.
#[derive(Clone, Debug)]
pub struct LocalFitResult {
    pub tangents: Vec<Vec3<f64>>,
    pub n_in: Vec<Vec3<f64>>,
    pub bitangents: Vec<Vec3<f64>>,
    pub w_seg: Vec<f64>,
    pub kappa_n: Vec<f64>,
    pub tau_g: Vec<f64>,
    pub kappa_perp: Vec<f64>,
    pub s_darboux: Vec<Mat2>,
    pub d_nonlocal: Vec<f64>,
    pub shep_eps2: Vec<f64>,
    pub h_sigma: Vec<Mat6>,
    pub knot_mean: Vec3<f64>,
    pub knot_r_rms: f64,
    pub knot_r_max: f64,
    pub l_ref: f64,
    pub nxt: Vec<usize>,
    pub prv: Vec<usize>,
    pub comp_id: Vec<usize>,
    pub bvh: BvhTree<1>,
}

/// Cyclic loop neighbor maps and component index ranges `(nxt, prv, comp_id, ranges)`.
pub type LoopTopology = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<(usize, usize)>);

/// Build `next` / `prev` cyclic index maps for packed closed loops.
pub fn build_loop_topology(n: usize, comps: &CurveComponents) -> LoopTopology {
    let mut nxt = vec![0; n];
    let mut prv = vec![0; n];
    let mut comp_id = vec![0; n];
    let mut ranges = Vec::with_capacity(comps.count());
    for cid in 0..comps.count() {
        let (c0, c1) = comps.range(cid, n);
        if c1 <= c0 {
            continue;
        }
        ranges.push((c0, c1));
        let mc = c1 - c0;
        for k in 0..mc {
            let i = c0 + k;
            comp_id[i] = cid;
            nxt[i] = c0 + (k + 1) % mc;
            prv[i] = c0 + (k + mc - 1) % mc;
        }
    }
    (nxt, prv, comp_id, ranges)
}

#[inline]
fn fallback_perp(t: Vec3<f64>) -> Vec3<f64> {
    let a = if t[2].abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let v = a - t * a.dot(t);
    let len = v.norm();
    if len > 1e-12 {
        v * (1.0 / len)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    }
}

#[inline]
fn outer6(a: Vec6, b: Vec6) -> Mat6 {
    let mut m = [[0.0; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            m[r][c] = a[r] * b[c];
        }
    }
    m
}

#[inline]
fn mat6_sym(m: &Mat6) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            out[r][c] = 0.5 * (m[r][c] + m[c][r]);
        }
    }
    out
}

#[inline]
fn transport_sym2_op(p: &Mat2) -> Mat3 {
    let (p00, p01, p10, p11) = (p[0][0], p[0][1], p[1][0], p[1][1]);
    [
        [p00 * p00, 2.0 * p00 * p01, p01 * p01],
        [p00 * p10, p00 * p11 + p01 * p10, p01 * p11],
        [p10 * p10, 2.0 * p10 * p11, p11 * p11],
    ]
}

fn mat2_from_tri(sv: Vec3<f64>) -> Mat2 {
    [[sv[0], sv[1]], [sv[1], sv[2]]]
}

fn clamp_sym2_eigenvalues(s: Mat2, k_cap: f64) -> Mat2 {
    let (evals, evecs) = sym_eigen::<2>(s);
    let e0 = evals[0].clamp(-k_cap, k_cap);
    let e1 = evals[1].clamp(-k_cap, k_cap);
    let mut out = [[0.0; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            out[r][c] = e0 * evecs[r][0] * evecs[c][0] + e1 * evecs[r][1] * evecs[c][1];
        }
    }
    out
}

/// Build local frames, cyclic Stage A/B smoothed contact geometry, and Lie-sphere foot quadrics.
pub fn build_local_fit(
    pts: &[Vec3<f64>],
    comps: &CurveComponents,
    cfg: &LocalFitConfig,
    core_eps: f64,
) -> LocalFitResult {
    let n = pts.len();
    let (nxt, prv, comp_id, ranges) = build_loop_topology(n, comps);

    let mut tangents = vec![Vec3::new(1.0, 0.0, 0.0); n];
    let mut edge_len = vec![0.0; n];
    for i in 0..n {
        let e = pts[nxt[i]] - pts[i];
        edge_len[i] = e.norm();
    }
    let mut w_seg = vec![0.0; n];
    for i in 0..n {
        w_seg[i] = 0.5 * (edge_len[prv[i]] + edge_len[i]);
        let tc = pts[nxt[i]] - pts[prv[i]];
        let tl = tc.norm();
        if tl > 1e-12 {
            tangents[i] = tc * (1.0 / tl);
        } else {
            let ef = pts[nxt[i]] - pts[i];
            let el = ef.norm();
            if el > 1e-12 {
                tangents[i] = ef * (1.0 / el);
            }
        }
    }

    let mut knot_mean = Vec3::ZERO;
    for &p in pts {
        knot_mean += p;
    }
    knot_mean *= 1.0 / (n.max(1) as f64);

    let mut r2_sum = 0.0;
    let mut r2_max = 0.0_f64;
    for &p in pts {
        let d2 = (p - knot_mean).norm_sq();
        r2_sum += d2;
        r2_max = r2_max.max(d2);
    }
    let knot_r_rms = (r2_sum / (n.max(1) as f64)).sqrt().max(1e-4);
    let knot_r_max = r2_max.sqrt().max(knot_r_rms);

    let total_len: f64 = edge_len.iter().sum();
    let l_avg = total_len / (n.max(1) as f64);
    let l_ref = if cfg.ref_seg_len > 1e-8 {
        cfg.ref_seg_len
    } else {
        l_avg
    }
    .max(1e-4);

    // Build point BVH for fast nearest-distance queries (used by rolling probes).
    let adj: Vec<usize> = (0..n).collect();
    let bvh = BvhTree::<1>::from_mesh_with_hasher(pts, &adj, &arp::UnitCubeHasher);

    // Initial Seifert/Biot-Savart inward normal seed (projected orthogonal to T_i).
    let a_bs = (0.08 * knot_r_rms).max(1e-3);
    let a_bs2 = a_bs * a_bs;
    let mut n_in = vec![Vec3::ZERO; n];
    for i in 0..n {
        let mut b_vec = Vec3::ZERO;
        for j in 0..n {
            if j == i {
                continue;
            }
            let mid = (pts[j] + pts[nxt[j]]) * 0.5;
            let ej = pts[nxt[j]] - pts[j];
            let r = pts[i] - mid;
            let s = r.norm_sq() + a_bs2;
            let inv_s32 = 1.0 / (s * s.sqrt());
            b_vec += ej.cross(r) * inv_s32;
        }
        let b_perp = b_vec - tangents[i] * b_vec.dot(tangents[i]);
        let bl = b_perp.norm();
        if bl > 1e-12 {
            n_in[i] = b_perp * (1.0 / bl);
        } else {
            let k_vec = tangents[nxt[i]] - tangents[prv[i]];
            let kp = k_vec - tangents[i] * k_vec.dot(tangents[i]);
            let kl = kp.norm();
            n_in[i] = if kl > 1e-12 {
                kp * (1.0 / kl)
            } else {
                fallback_perp(tangents[i])
            };
        }
    }

    // Arc-length and non-local clearance d_nonlocal[i].
    let mut arc_s = vec![0.0; n];
    let mut comp_len = vec![0.0; ranges.len().max(1)];
    let mut comp_size = vec![1usize; ranges.len().max(1)];
    for &(c0, c1) in &ranges {
        let cid = comp_id[c0];
        let mc = c1 - c0;
        comp_size[cid] = mc;
        let mut acc = 0.0;
        for k in 0..mc {
            let i = c0 + k;
            arc_s[i] = acc;
            acc += edge_len[i];
        }
        comp_len[cid] = acc;
    }

    let mut d_nonlocal = vec![0.25 * knot_r_rms; n];
    let mut shep_eps2 = vec![0.0; n];
    for i in 0..n {
        let cid_i = comp_id[i];
        let cl = comp_len[cid_i];
        let ip = prv[i];
        let inx = nxt[i];
        let ipp = prv[ip];
        let inn = nxt[inx];
        let mut best_d2 = f64::INFINITY;
        for j in 0..n {
            if j == i || j == ip || j == inx || j == ipp || j == inn {
                continue;
            }
            let d2 = (pts[j] - pts[i]).norm_sq();
            if comp_id[j] == cid_i {
                let ds_raw = (arc_s[j] - arc_s[i]).abs();
                let ds = ds_raw.min((cl - ds_raw).max(0.0));
                if ds * ds <= 2.10 * d2 {
                    continue;
                }
            }
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        let d_nl = if best_d2.is_finite() {
            best_d2.sqrt()
        } else {
            knot_r_rms
        };
        d_nonlocal[i] = d_nl.max(1e-4 * knot_r_rms);
        let seps = (0.35 * d_nonlocal[i]).clamp(1e-4 * knot_r_rms, core_eps.max(1e-4));
        shep_eps2[i] = seps * seps;
    }

    // Local discrete curvature estimate (circumcircle) as strip fallback.
    let k_cap = (5.0_f64).max(4.0 / knot_r_rms.max(0.1));
    let mut s_darboux = vec![[[0.0; 2]; 2]; n];
    let mut b = vec![Vec3::ZERO; n];
    for i in 0..n {
        b[i] = tangents[i].cross(n_in[i]);
        let bl = b[i].norm();
        if bl > 1e-12 {
            b[i] *= 1.0 / bl;
        } else {
            b[i] = fallback_perp(tangents[i]);
        }
        let a = pts[i] - pts[prv[i]];
        let be = pts[nxt[i]] - pts[i];
        let ce = pts[nxt[i]] - pts[prv[i]];
        let den = a.norm() * be.norm() * ce.norm_sq();
        let k_curve = if den > 1e-24 {
            a.cross(be).cross(ce) * (2.0 / den)
        } else {
            Vec3::ZERO
        };
        let kn = k_curve.dot(n_in[i]).clamp(-k_cap, k_cap);
        s_darboux[i] = [[kn, 0.0], [0.0, -kn]];
    }

    // Local shape model: conformal bipolar Lie dipole (`braid_planar_demo.hpp` default)
    // or curvature-based quadric fallback.
    let mut has_dipole = vec![false; n];
    let mut used_geo = vec![false; n];
    let mut conf_geo = vec![0.0_f64; n];
    let mut n_geo = n_in.clone();
    let mut h_geo = vec![mat3_zero(); n];
    let mut c_grad = vec![mat3_zero(); n];

    let mut bvh = bvh;
    if cfg.shape == LocalFitShape::LieDipole {
        let q_pow = (cfg.lie_dipole.p - 1.0).max(0.0);
        let com_leaves: Vec<(f64, Vec3<f64>)> =
            pts.iter().zip(w_seg.iter()).map(|(&p, &w)| (w, p)).collect();
        let dipole_hier = SourceHierarchy::<BvhTree<1>, ComOp<f64>>::from_orig(bvh, &com_leaves);
        let use_bh = cfg.lie_dipole.bh_eps > 0.0 && n > 128 && !dipole_hier.tree.internal_nodes.is_empty();

        for i in 0..n {
            let cid_i = comp_id[i];
            let mc = comp_size[cid_i];
            let skip_eff = cfg.lie_dipole.skip_hops.min(mc.saturating_sub(3) / 2);
            let eps_d = (cfg.lie_dipole.eps_frac.max(1e-3) * l_ref).max(1e-5 * knot_r_rms);
            let eps2 = eps_d * eps_d;
            let ti = tangents[i];

            let kernel = LieDipoleKernel {
                eps2,
                q_pow,
                t_i: ti,
                i,
                cid_i,
                mc,
                skip_eff,
                comp_id: &comp_id,
            };
            let query = pts[i];
            let acc = if use_bh {
                let mut skip_min = pts[i];
                let mut skip_max = pts[i];
                let mut cur_b = i;
                let mut cur_f = i;
                for _ in 0..skip_eff {
                    cur_b = prv[cur_b];
                    cur_f = nxt[cur_f];
                    for d in 0..3 {
                        skip_min[d] = skip_min[d].min(pts[cur_b][d]).min(pts[cur_f][d]);
                        skip_max[d] = skip_max[d].max(pts[cur_b][d]).max(pts[cur_f][d]);
                    }
                }
                let opening = ExcludeBoxOpening {
                    eps: cfg.lie_dipole.bh_eps,
                    skip_min,
                    skip_max,
                };
                dipole_hier.eval(&kernel, &opening, &query).0
            } else {
                dipole_hier.eval_exact(&kernel, &query)
            };

            let d_sum = acc.d_sum;
            let m_c = acc.m_c;
            let w_sum = acc.w_sum;
            let k_abs_sum = acc.k_abs_sum;

            if w_sum > 1e-24 && k_abs_sum > 1e-24 {
                let d_vec = d_sum * (1.0 / w_sum);
                let k_perp_dip = d_vec.norm();
                let coh = (d_sum.norm() / k_abs_sum).clamp(0.0, 1.0);
                if coh >= cfg.lie_dipole.min_coherence && k_perp_dip > 1e-12 {
                    let mut n_dip = d_vec - ti * d_vec.dot(ti);
                    let nrm = n_dip.norm();
                    if nrm > 1e-12 {
                        n_dip *= 1.0 / nrm;
                        let mut b_dip = ti.cross(n_dip);
                        let bdn = b_dip.norm();
                        if bdn > 1e-12 {
                            b_dip *= 1.0 / bdn;
                        } else {
                            b_dip = fallback_perp(ti);
                        }
                        let a = pts[i] - pts[prv[i]];
                        let be = pts[nxt[i]] - pts[i];
                        let ce = pts[nxt[i]] - pts[prv[i]];
                        let den = a.norm() * be.norm() * ce.norm_sq();
                        let k_curve = if den > 1e-24 {
                            a.cross(be).cross(ce) * (2.0 / den)
                        } else {
                            Vec3::ZERO
                        };
                        let k_cap_dip = k_cap.max(1.0 / (0.75 * l_ref).max(1e-3));
                        let k_t = k_curve.dot(n_dip).clamp(-k_cap_dip, k_cap_dip);
                        let dn_sum = d_sum.dot(n_dip);
                        let k_sph = if dn_sum > 1e-24 {
                            n_dip.dot(mat3_vec(&m_c, n_dip)) / dn_sum
                        } else {
                            k_perp_dip
                        };
                        let k_b = k_sph.clamp(0.0, k_cap_dip);
                        has_dipole[i] = true;
                        used_geo[i] = true;
                        conf_geo[i] = coh;
                        n_geo[i] = n_dip;
                        h_geo[i] = mat3_add(
                            &mat3_scale(&mat3_outer(ti, ti), k_t),
                            &mat3_scale(&mat3_outer(b_dip, b_dip), k_b),
                        );
                        c_grad[i] = mat3_sub(&mat3_id(), &mat3_outer(n_dip, n_dip));
                    }
                }
            }
        }
        bvh = dipole_hier.tree;
    }

    // Stage A: Global coupled cyclic gradient field g_k = -n_k.
    // Canonical Lie-dipole normals are oriented inward toward the enclosing tube/coil and are
    // NEVER flipped against the 1-sided Biot–Savart Seifert seed (`dupin_field.hpp:2688-2941`).
    let is_canon = |ic: usize| has_dipole[ic];
    let grad_sw = cfg.grad_smooth_w.max(0.0);
    for &(c0, c1) in &ranges {
        let mc = c1 - c0;
        if mc < 3 {
            continue;
        }
        let count_canon = (0..mc).filter(|&k| is_canon(c0 + k)).count();
        let tube_component = count_canon >= 3;
        let mut w_bar = 0.0;
        for k in 0..mc {
            w_bar += w_seg[c0 + k].max(1e-6);
        }
        w_bar /= mc as f64;

        let mut d_base = vec![mat3_zero(); mc];
        let r_id = vec![mat3_id(); mc];
        let mut w_edge_g = vec![0.0; mc];
        let mut rhs_g = vec![Vec3::ZERO; mc];
        for k in 0..mc {
            let ic = c0 + k;
            let ic1 = c0 + (k + 1) % mc;
            let el = 0.5 * (w_seg[ic] + w_seg[ic1]);
            w_edge_g[k] = grad_sw * (w_bar / el.max(1e-3 * w_bar));

            let mut dk = mat3_scale(&mat3_outer(tangents[ic], tangents[ic]), 8.0);
            let mut bk = Vec3::ZERO;
            if used_geo[ic] {
                let cw = 0.25 + 1.75 * conf_geo[ic];
                dk = mat3_add(&dk, &mat3_scale(&c_grad[ic], cw));
                let pw = if is_canon(ic) {
                    0.25 * (0.4 + 0.6 * conf_geo[ic])
                } else {
                    0.10
                };
                dk = mat3_add(&dk, &mat3_scale(&mat3_id(), pw));
                bk += (-n_geo[ic]) * pw;
            } else if tube_component {
                dk = mat3_add(&dk, &mat3_scale(&mat3_id(), 1e-3));
            } else {
                let pw = 0.18;
                dk = mat3_add(&dk, &mat3_scale(&mat3_id(), pw));
                bk += (-n_in[ic]) * pw;
            }
            d_base[k] = dk;
            rhs_g[k] = bk;
        }
        let g_sol = solve_cyclic_tridiag3(&d_base, &w_edge_g, &r_id, &rhs_g);
        for k in 0..mc {
            let ic = c0 + k;
            let mut nc = -g_sol[k];
            nc -= tangents[ic] * nc.dot(tangents[ic]);
            let ncn = nc.norm();
            if ncn > 1e-8 {
                n_in[ic] = nc * (1.0 / ncn);
                let bt = tangents[ic].cross(n_in[ic]);
                let btl = bt.norm();
                b[ic] = if btl > 1e-12 {
                    bt * (1.0 / btl)
                } else {
                    fallback_perp(tangents[ic])
                };
            }
        }
    }

    // Stage B: Global coupled cyclic shape operator solve for S_darboux in (T_i, b_i).
    let shape_sw = cfg.shape_smooth_w.max(0.0);
    if n >= 16 {
        for &(c0, c1) in &ranges {
            let mc = c1 - c0;
            if mc < 3 {
                continue;
            }
            let mut w_bar = 0.0;
            for k in 0..mc {
                w_bar += w_seg[c0 + k].max(1e-6);
            }
            w_bar /= mc as f64;

            let mut d_s = vec![mat3_zero(); mc];
            let mut r_s = vec![mat3_id(); mc];
            let mut w_edge_s = vec![0.0; mc];
            let mut rhs_s = vec![Vec3::ZERO; mc];
            for k in 0..mc {
                let ic = c0 + k;
                let ic1 = c0 + (k + 1) % mc;
                let el = 0.5 * (w_seg[ic] + w_seg[ic1]);
                w_edge_s[k] = 0.45 * shape_sw * (w_bar / el.max(1e-3 * w_bar));

                let p_trans: Mat2 = [
                    [
                        tangents[ic].dot(tangents[ic1]),
                        tangents[ic].dot(b[ic1]),
                    ],
                    [b[ic].dot(tangents[ic1]), b[ic].dot(b[ic1])],
                ];
                r_s[k] = transport_sym2_op(&p_trans);

                let mut dk = mat3_scale(&mat3_id(), 1e-4);
                let mut bk = Vec3::ZERO;
                let s_strip = Vec3::new(
                    s_darboux[ic][0][0],
                    s_darboux[ic][0][1],
                    s_darboux[ic][1][1],
                );
                if has_dipole[ic] {
                    let sgn = if n_in[ic].dot(n_geo[ic]) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let s_dip = Vec3::new(
                        tangents[ic].dot(mat3_vec(&h_geo[ic], tangents[ic])),
                        tangents[ic].dot(mat3_vec(&h_geo[ic], b[ic])),
                        b[ic].dot(mat3_vec(&h_geo[ic], b[ic])),
                    ) * sgn;
                    let q_wt = 0.5 * (0.35 + 0.65 * conf_geo[ic]);
                    dk = mat3_add(&dk, &mat3_scale(&mat3_id(), q_wt));
                    bk += s_dip * q_wt;
                    let w_st = 0.02 * (1.0 - 0.75 * conf_geo[ic]);
                    dk = mat3_add(&dk, &mat3_scale(&mat3_id(), w_st));
                    bk += s_strip * w_st;
                } else {
                    let w_st = 0.12;
                    dk = mat3_add(&dk, &mat3_scale(&mat3_id(), w_st));
                    bk += s_strip * w_st;
                }
                d_s[k] = dk;
                rhs_s[k] = bk;
            }
            let s_sol = solve_cyclic_tridiag3(&d_s, &w_edge_s, &r_s, &rhs_s);
            for k in 0..mc {
                let ic = c0 + k;
                s_darboux[ic] = mat2_from_tri(s_sol[k]);
            }
        }
    }

    // Clamp eigenvalues and construct Lie-sphere foot quadrics H_sigma[i] in Sym(R^{4,2}).
    let eta = lie_metric_mat();
    let pinf = lie_infinity();
    let mut kappa_n = vec![0.0; n];
    let mut tau_g = vec![0.0; n];
    let mut kappa_perp = vec![0.0; n];
    let mut h_sigma = vec![[[0.0; 6]; 6]; n];
    let k_cap_dip = k_cap.max(1.0 / (0.75 * l_ref).max(1e-3));

    for i in 0..n {
        let cap_i = if has_dipole[i] { k_cap_dip } else { k_cap };
        let s_loc = clamp_sym2_eigenvalues(s_darboux[i], cap_i);
        s_darboux[i] = s_loc;
        kappa_n[i] = s_loc[0][0];
        tau_g[i] = s_loc[0][1];
        kappa_perp[i] = s_loc[1][1];

        let s1 = lie_curvature_sphere(pts[i], n_in[i], s_loc[0][0]);
        let pi_t = lie_plane(tangents[i], tangents[i].dot(pts[i]));
        let pi_b = lie_plane(b[i], b[i].dot(pts[i]));
        let s1_pinf = outer6(s1, pinf);
        let pinf_s1 = outer6(pinf, s1);
        let bib = outer6(pi_b, pi_b);
        let tib = outer6(pi_t, pi_b);
        let bit = outer6(pi_b, pi_t);

        let mut h = [[0.0; 6]; 6];
        for r in 0..6 {
            for c in 0..6 {
                h[r][c] = 0.5 * (s1_pinf[r][c] + pinf_s1[r][c])
                    + 0.5 * (s_loc[1][1] - s_loc[0][0]) * bib[r][c]
                    + 0.5 * s_loc[0][1] * (tib[r][c] + bit[r][c]);
            }
        }
        let h_eta = mat_mul(&eta, &mat_mul(&h, &eta));
        h_sigma[i] = mat6_sym(&h_eta);
    }

    LocalFitResult {
        tangents,
        n_in,
        bitangents: b,
        w_seg,
        kappa_n,
        tau_g,
        kappa_perp,
        s_darboux,
        d_nonlocal,
        shep_eps2,
        h_sigma,
        knot_mean,
        knot_r_rms,
        knot_r_max,
        l_ref,
        nxt,
        prv,
        comp_id,
        bvh,
    }
}
