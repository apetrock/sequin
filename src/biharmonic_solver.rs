#![allow(clippy::needless_range_loop)]

//! Selectable linear solvers for screened biharmonic saddle-point systems:
//! - [`BiharmonicSolverMode::SampleBased`]: dense pivoted LU collocation (baseline).
//! - [`BiharmonicSolverMode::Gmres`]: matrix-free right-preconditioned FGMRES(40) using
//!   `calder` quadrupole treecode matvecs with an exact leaf-block + 4×4 affine Schur preconditioner.
//! - [`BiharmonicSolverMode::Hss`]: matrix-free randomized Tree-HSS (`calder::hss`) + ULV direct
//!   solve with exact 4×4 affine Schur complement and optional short FGMRES polish.

use arp::{BvhTree, Vec3};
use calder::hss::dense::LuFactor;
use calder::hss::{DenseMat, HssConfig, HssMatrix, HssTree, HssUlvFactor};
use calder::kernel::TreecodeKernel;
use calder::pyramid::Pyramid;
use calder::treecode::{eval_batch, BvhDiagOpening, ExactOpening};

use crate::dupin::eval_screened_bih_kernel;
use crate::quadrature::{BihLeaf, BihMoment, BihMomentOp};

/// Linear solver strategy for the `(m + 4) × (m + 4)` screened biharmonic saddle-point system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BiharmonicSolverMode {
    /// Dense pivoted LU over the assembled `(m + 4) × (m + 4)` collocation matrix.
    #[default]
    SampleBased,
    /// Matrix-free restarted FGMRES accelerated by `calder` quadrupole treecode matvecs and
    /// an exact leaf-block + affine Schur preconditioner.
    Gmres,
    /// Matrix-free randomized Tree-HSS compression + $O(N r^2)$ ULV direct solve with exact
    /// affine Schur complement and short FGMRES residual polish.
    Hss,
}

impl BiharmonicSolverMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SampleBased => "sample based",
            Self::Gmres => "GMRES",
            Self::Hss => "HSS",
        }
    }
}

/// Diagnostic summary returned from [`solve_biharmonic_saddle`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BiharmonicSolveStats {
    pub mode: BiharmonicSolverMode,
    pub num_unknowns: usize,
    pub num_sites: usize,
    pub iterations: usize,
    pub hss_max_rank: usize,
    pub rel_residual: f64,
}

impl BiharmonicSolveStats {
    /// Compact one-line summary for viewer captions.
    pub fn format_short(&self) -> String {
        match self.mode {
            BiharmonicSolverMode::SampleBased => format!(
                "sample based (n={}, res={:.1e})",
                self.num_unknowns, self.rel_residual
            ),
            BiharmonicSolverMode::Gmres => format!(
                "GMRES (n={}, iters={}, res={:.1e})",
                self.num_unknowns, self.iterations, self.rel_residual
            ),
            BiharmonicSolverMode::Hss => {
                if self.iterations > 0 {
                    format!(
                        "HSS (n={}, rank={}, refine={}, res={:.1e})",
                        self.num_unknowns, self.hss_max_rank, self.iterations, self.rel_residual
                    )
                } else {
                    format!(
                        "HSS (n={}, rank={}, res={:.1e})",
                        self.num_unknowns, self.hss_max_rank, self.rel_residual
                    )
                }
            }
        }
    }
}

#[inline]
fn mat3_vec(m: &[[f64; 3]; 3], v: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )
}

/// Scalar-only screened biharmonic 2nd-order quadrupole kernel for fast treecode matvecs.
#[derive(Clone, Copy, Debug)]
pub struct BiharmonicValKernel {
    pub eps2: f64,
    pub tau_eff: f64,
}

impl TreecodeKernel<BihLeaf, BihMoment> for BiharmonicValKernel {
    type Query = Vec3<f64>;
    type Acc = f64;

    #[inline]
    fn zero(&self) -> Self::Acc {
        0.0
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        a + b
    }

    #[inline]
    fn eval_leaf(&self, l: &BihLeaf, _orig_idx: usize, x: &Vec3<f64>) -> Self::Acc {
        let d = *x - l.pos;
        let rho = (d.norm_sq() + self.eps2).sqrt();
        l.c * eval_screened_bih_kernel(rho, self.tau_eff).0
    }

    #[inline]
    fn eval_far(&self, m: &BihMoment, x: &Vec3<f64>) -> Self::Acc {
        if m.count <= 0.0 {
            return 0.0;
        }
        let p0 = m.p_sum * (1.0 / m.count);
        let r = *x - p0;
        let r2 = r.norm_sq();
        let s0 = m.c_sum;
        let s1 = m.cp_sum - p0 * s0;
        let tr_d = m.cp2_sum - 2.0 * p0.dot(m.cp_sum) + s0 * p0.norm_sq();
        let mut qd = [[0.0; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                qd[row][col] = m.cpp_sum[row][col]
                    - p0[row] * m.cp_sum[col]
                    - m.cp_sum[row] * p0[col]
                    + s0 * p0[row] * p0[col];
            }
        }
        let q_r = mat3_vec(&qd, r);
        let r_s1 = r.dot(s1);
        let r_q_r = r.dot(q_r);
        let rho = (r2 + self.eps2).sqrt();
        let (g0, g1, g2) = eval_screened_bih_kernel(rho, self.tau_eff);
        let inv_r = 1.0 / rho;
        let a1 = g1 * inv_r;
        let a2 = (g2 - a1) * inv_r * inv_r;
        s0 * g0 - a1 * r_s1 + 0.5 * (a1 * tr_d + a2 * r_q_r)
    }
}

/// Evaluate `K * weights` at `query_pts` reusing a prebuilt `BvhTree<1>` on `site_pts`.
pub fn eval_bih_val_batch(
    bvh: &BvhTree<1>,
    site_pts: &[Vec3<f64>],
    weights: &[f64],
    query_pts: &[Vec3<f64>],
    eps2: f64,
    tau_eff: f64,
    bh_eps: f64,
) -> Vec<f64> {
    if site_pts.is_empty() || query_pts.is_empty() {
        return vec![0.0; query_pts.len()];
    }
    let leaves: Vec<BihLeaf> = site_pts
        .iter()
        .zip(weights.iter())
        .map(|(&pos, &c)| BihLeaf { pos, c })
        .collect();
    let pyramid = Pyramid::<BihLeaf, BihMoment>::build_from_orig::<f64, BvhTree<1>, BihMomentOp>(
        bvh, &leaves,
    );
    let kernel = BiharmonicValKernel { eps2, tau_eff };
    if bh_eps > 0.0 {
        let opening = BvhDiagOpening { eps: bh_eps };
        eval_batch(
            bvh,
            query_pts,
            &opening,
            || 0.0,
            |a, b| a + b,
            |_qi, nid, q| kernel.eval_far(&pyramid.node_val(nid), q),
            |_qi, lid, orig, q| kernel.eval_leaf(pyramid.leaf_val(lid), orig, q),
        )
        .0
    } else {
        let opening = ExactOpening;
        eval_batch(
            bvh,
            query_pts,
            &opening,
            || 0.0,
            |a, b| a + b,
            |_qi, nid, q| kernel.eval_far(&pyramid.node_val(nid), q),
            |_qi, lid, orig, q| kernel.eval_leaf(pyramid.leaf_val(lid), orig, q),
        )
        .0
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn rel_res(ax: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&ai, &bi) in ax.iter().zip(b.iter()) {
        let r = ai - bi;
        num += r * r;
        den += bi * bi;
    }
    let den_s = den.sqrt();
    if den_s > 1e-30 {
        num.sqrt() / den_s
    } else {
        num.sqrt()
    }
}

fn factor_schur_4x4(p_mat: &[[f64; 4]], zp: &[Vec<f64>; 4]) -> LuFactor {
    let mut s = DenseMat::zeros(4, 4);
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0;
            for (i, pr) in p_mat.iter().enumerate() {
                sum += pr[r] * zp[c][i];
            }
            s.set(r, c, sum);
        }
    }
    // Tiny diagonal guard if any affine column is nearly singular.
    for d in 0..4 {
        if s.get(d, d).abs() < 1e-12 {
            let sgn = if s.get(d, d) < 0.0 { -1.0 } else { 1.0 };
            s.add_at(d, d, sgn * 1e-12);
        }
    }
    LuFactor::factor(&s)
}

fn apply_saddle_precond(
    m: usize,
    p_mat: &[[f64; 4]],
    zp: &[Vec<f64>; 4],
    schur_lu: &LuFactor,
    apply_k_inv: &impl Fn(&[f64]) -> Vec<f64>,
    r_aug: &[f64],
) -> Vec<f64> {
    let z0 = apply_k_inv(&r_aug[..m]);
    let mut schur_rhs = [0.0; 4];
    for c in 0..4 {
        let mut ptz = 0.0;
        for (i, pr) in p_mat.iter().enumerate() {
            ptz += pr[c] * z0[i];
        }
        schur_rhs[c] = ptz - r_aug[m + c];
    }
    let a = schur_lu.solve(&schur_rhs);
    let mut out = vec![0.0; m + 4];
    for i in 0..m {
        out[i] = z0[i] - a[0] * zp[0][i] - a[1] * zp[1][i] - a[2] * zp[2][i] - a[3] * zp[3][i];
    }
    out[m..(m + 4)].copy_from_slice(&a);
    out
}

fn apply_saddle_matvec(
    m: usize,
    p_mat: &[[f64; 4]],
    matvec: &impl Fn(&[f64]) -> Vec<f64>,
    x_aug: &[f64],
) -> Vec<f64> {
    let mut y = matvec(&x_aug[..m]);
    let a = &x_aug[m..(m + 4)];
    let mut pt_u = [0.0; 4];
    for i in 0..m {
        let pr = p_mat[i];
        let ui = x_aug[i];
        y[i] += pr[0] * a[0] + pr[1] * a[1] + pr[2] * a[2] + pr[3] * a[3];
        for c in 0..4 {
            pt_u[c] += pr[c] * ui;
        }
    }
    y.extend_from_slice(&pt_u);
    y
}

/// Right-preconditioned restarted FGMRES with 2-pass MGS orthogonalization.
#[allow(clippy::too_many_arguments)]
fn fgmres_solve(
    n: usize,
    x0: &[f64],
    b: &[f64],
    restart: usize,
    max_iters: usize,
    tol: f64,
    apply_a: &impl Fn(&[f64]) -> Vec<f64>,
    apply_m_inv: &impl Fn(&[f64]) -> Vec<f64>,
) -> (Vec<f64>, usize, f64) {
    let mut x = x0.to_vec();
    let b_norm = norm(b);
    let den = if b_norm > 1e-30 { b_norm } else { 1.0 };
    let mut total_iters = 0usize;
    let m_restart = restart.max(1);

    while total_iters < max_iters {
        let ax = apply_a(&x);
        let mut r = vec![0.0; n];
        for i in 0..n {
            r[i] = b[i] - ax[i];
        }
        let beta = norm(&r);
        let rr = beta / den;
        if rr <= tol || beta <= 1e-30 {
            return (x, total_iters, rr);
        }

        let k_max = m_restart.min(max_iters - total_iters);
        let mut v_vecs: Vec<Vec<f64>> = Vec::with_capacity(k_max + 1);
        let mut z_vecs: Vec<Vec<f64>> = Vec::with_capacity(k_max);
        let inv_beta = 1.0 / beta;
        v_vecs.push(r.iter().map(|&ri| ri * inv_beta).collect());

        let mut h = vec![vec![0.0; k_max]; k_max + 1];
        let mut cs = vec![0.0; k_max];
        let mut sn = vec![0.0; k_max];
        let mut g = vec![0.0; k_max + 1];
        g[0] = beta;

        let mut steps_done = 0usize;
        let mut converged = false;

        for j in 0..k_max {
            let zj = apply_m_inv(&v_vecs[j]);
            let mut w = apply_a(&zj);
            z_vecs.push(zj);

            // Two-pass Modified Gram-Schmidt for numerical stability.
            for _pass in 0..2 {
                for i in 0..=j {
                    let hij = dot(&w, &v_vecs[i]);
                    h[i][j] += hij;
                    for (wk, &vk) in w.iter_mut().zip(v_vecs[i].iter()) {
                        *wk -= hij * vk;
                    }
                }
            }
            let h_next = norm(&w);
            h[j + 1][j] = h_next;
            if h_next > 1e-15 {
                let inv_h = 1.0 / h_next;
                v_vecs.push(w.into_iter().map(|wk| wk * inv_h).collect());
            } else {
                v_vecs.push(vec![0.0; n]);
            }

            // Apply previous Givens rotations to column j.
            for i in 0..j {
                let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = tmp;
            }
            let h_jj = h[j][j];
            let h_jp = h[j + 1][j];
            let denom = (h_jj * h_jj + h_jp * h_jp).sqrt();
            if denom > 1e-30 {
                cs[j] = h_jj / denom;
                sn[j] = h_jp / denom;
            } else {
                cs[j] = 1.0;
                sn[j] = 0.0;
            }
            h[j][j] = cs[j] * h_jj + sn[j] * h_jp;
            h[j + 1][j] = 0.0;

            let g_next = -sn[j] * g[j];
            g[j] *= cs[j];
            g[j + 1] = g_next;

            steps_done = j + 1;
            total_iters += 1;

            if (g_next.abs() / den) <= tol || h_next <= 1e-15 {
                converged = true;
                break;
            }
        }

        // Back-substitution for y in upper-triangular H[0..steps, 0..steps].
        let mut y = vec![0.0; steps_done];
        for i in (0..steps_done).rev() {
            let mut s = g[i];
            for col in (i + 1)..steps_done {
                s -= h[i][col] * y[col];
            }
            y[i] = if h[i][i].abs() > 1e-15 {
                s / h[i][i]
            } else {
                0.0
            };
        }
        for (j, &yj) in y.iter().enumerate() {
            if yj == 0.0 {
                continue;
            }
            for (xi, &zij) in x.iter_mut().zip(z_vecs[j].iter()) {
                *xi += yj * zij;
            }
        }

        if converged {
            let final_r = rel_res(&apply_a(&x), b);
            if final_r <= tol {
                return (x, total_iters, final_r);
            }
        }
    }

    let final_r = rel_res(&apply_a(&x), b);
    (x, total_iters, final_r)
}

/// Solve the symmetric `(m + 4) × (m + 4)` screened biharmonic saddle-point system:
/// ```text
/// [ K   P ] [ u ] = [ rhs ]
/// [ P^T 0 ] [ a ]   [  0  ]
/// ```
#[allow(clippy::too_many_arguments)]
pub fn solve_biharmonic_saddle(
    mode: BiharmonicSolverMode,
    dof_pos: &[Vec3<f64>],
    p_mat: &[[f64; 4]],
    rhs: &[f64],
    num_sites: usize,
    kernel: impl Fn(usize, usize) -> f64,
    matvec: impl Fn(&[f64]) -> Vec<f64>,
    hss_cfg: HssConfig,
) -> (Vec<f64>, BiharmonicSolveStats) {
    let m = dof_pos.len();
    let n_aug = m + 4;
    debug_assert_eq!(p_mat.len(), m);
    debug_assert_eq!(rhs.len(), m);

    if m == 0 {
        return (
            vec![0.0; 4],
            BiharmonicSolveStats {
                mode,
                num_unknowns: 4,
                num_sites,
                ..Default::default()
            },
        );
    }

    let mut rhs_aug = vec![0.0; n_aug];
    rhs_aug[..m].copy_from_slice(rhs);

    match mode {
        BiharmonicSolverMode::SampleBased => {
            let mut a = DenseMat::zeros(n_aug, n_aug);
            for i in 0..m {
                for j in i..m {
                    let val = kernel(i, j);
                    a.set(i, j, val);
                    a.set(j, i, val);
                }
                let pr = p_mat[i];
                for d in 0..4 {
                    a.set(i, m + d, pr[d]);
                    a.set(m + d, i, pr[d]);
                }
            }
            let sol = LuFactor::factor(&a).solve(&rhs_aug);
            let rr = rel_res(&a.matvec(&sol), &rhs_aug);
            (
                sol,
                BiharmonicSolveStats {
                    mode,
                    num_unknowns: n_aug,
                    num_sites,
                    iterations: 0,
                    hss_max_rank: 0,
                    rel_residual: rr,
                },
            )
        }
        BiharmonicSolverMode::Gmres => {
            let adj: Vec<usize> = (0..m).collect();
            let bvh_dof = BvhTree::<1>::from_mesh_with_hasher(dof_pos, &adj, &arp::UnitCubeHasher);
            let tree = HssTree::from_topology(&bvh_dof, hss_cfg.leaf_size.max(8));

            // Fine-level local-cardinal overlapping Restricted Additive Schwarz (RAS) blocks:
            // solving each local `(k + 4) × (k + 4)` saddle-point block kills local 5-pin
            // stiffness while suppressing local monopole/dipole moments.
            let ras_pad = 8usize;
            let mut leaf_ranges: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut leaf_lus: Vec<LuFactor> = Vec::new();
            let mut leaf_spans: Vec<(usize, usize)> = Vec::new();
            for nid in 0..tree.node_count() {
                if !tree.is_leaf(nid) {
                    continue;
                }
                let r = &tree.nodes[nid].range;
                leaf_spans.push((r.start, r.end));
                let es = r.start.saturating_sub(ras_pad);
                let ee = (r.end + ras_pad).min(m);
                let k = ee - es;
                let mut d_loc = DenseMat::zeros(k + 4, k + 4);
                for a in 0..k {
                    let oa = tree.perm[es + a];
                    for b in a..k {
                        let v = kernel(oa, tree.perm[es + b]);
                        d_loc.set(a, b, v);
                        d_loc.set(b, a, v);
                    }
                    let pr = p_mat[oa];
                    for d in 0..4 {
                        d_loc.set(a, k + d, pr[d]);
                        d_loc.set(k + d, a, pr[d]);
                    }
                }
                for d in 0..4 {
                    d_loc.set(k + d, k + d, -1e-12);
                }
                leaf_ranges.push((r.start, r.end, es, ee));
                leaf_lus.push(LuFactor::factor(&d_loc));
            }

            // Coarse-level Galerkin saddle-point matrix covering every leaf evenly (<= 48 DOFs).
            let coarse_cap = m.min(48);
            let coarse_idx: Vec<usize> = if m <= 48 {
                (0..m).collect()
            } else {
                let mut picked = Vec::with_capacity(coarse_cap);
                let two_per_leaf = leaf_spans.len() * 2 <= coarse_cap;
                for &(s, e) in &leaf_spans {
                    let len = e - s;
                    if len == 0 {
                        continue;
                    }
                    if two_per_leaf && len >= 2 {
                        picked.push(tree.perm[s + len / 3]);
                        let idx2 = s + (2 * len) / 3;
                        if idx2 != s + len / 3 {
                            picked.push(tree.perm[idx2]);
                        }
                    } else {
                        picked.push(tree.perm[s + len / 2]);
                    }
                }
                if picked.len() > coarse_cap {
                    let total = picked.len();
                    (0..coarse_cap)
                        .map(|i| picked[(i * total) / coarse_cap])
                        .collect()
                } else {
                    picked
                }
            };
            let nc = coarse_idx.len();
            let mut a_c = DenseMat::zeros(nc + 4, nc + 4);
            for a in 0..nc {
                let oa = coarse_idx[a];
                for b in a..nc {
                    let v = kernel(oa, coarse_idx[b]);
                    a_c.set(a, b, v);
                    a_c.set(b, a, v);
                }
                let pr = p_mat[oa];
                for d in 0..4 {
                    a_c.set(a, nc + d, pr[d]);
                    a_c.set(nc + d, a, pr[d]);
                }
            }
            for d in 0..4 {
                a_c.set(nc + d, nc + d, -1e-12);
            }
            let coarse_lu = LuFactor::factor(&a_c);

            let apply_a = |x: &[f64]| apply_saddle_matvec(m, p_mat, &matvec, x);
            let apply_m_inv = |r_aug: &[f64]| -> Vec<f64> {
                // Step A: fine local-cardinal RAS.
                let vp = tree.permute_in(&r_aug[..m]);
                let mut xp = vec![0.0; m];
                for (&(s, e, es, ee), lu) in leaf_ranges.iter().zip(leaf_lus.iter()) {
                    let k = ee - es;
                    let mut rhs_loc = vec![0.0; k + 4];
                    rhs_loc[..k].copy_from_slice(&vp[es..ee]);
                    let sol_loc = lu.solve(&rhs_loc);
                    let off = s - es;
                    xp[s..e].copy_from_slice(&sol_loc[off..(off + (e - s))]);
                }
                let u1 = tree.unpermute_out(&xp);
                let mut x1 = vec![0.0; n_aug];
                x1[..m].copy_from_slice(&u1);

                // Step B: multiplicative coarse Galerkin saddle-point correction.
                let ax1 = apply_a(&x1);
                let mut rhs_c = vec![0.0; nc + 4];
                for (j, &ci) in coarse_idx.iter().enumerate() {
                    rhs_c[j] = r_aug[ci] - ax1[ci];
                }
                for d in 0..4 {
                    rhs_c[nc + d] = r_aug[m + d] - ax1[m + d];
                }
                let sol_c = coarse_lu.solve(&rhs_c);

                // Step C: combine.
                for (j, &ci) in coarse_idx.iter().enumerate() {
                    x1[ci] += sol_c[j];
                }
                x1[m..(m + 4)].copy_from_slice(&sol_c[nc..(nc + 4)]);
                x1
            };

            let x0 = vec![0.0; n_aug];
            let (sol, iters, rr) =
                fgmres_solve(n_aug, &x0, &rhs_aug, 40, 120, 1e-6, &apply_a, &apply_m_inv);
            (
                sol,
                BiharmonicSolveStats {
                    mode,
                    num_unknowns: n_aug,
                    num_sites,
                    iterations: iters,
                    hss_max_rank: 0,
                    rel_residual: rr,
                },
            )
        }
        BiharmonicSolverMode::Hss => {
            let adj: Vec<usize> = (0..m).collect();
            let bvh_dof = BvhTree::<1>::from_mesh_with_hasher(dof_pos, &adj, &arp::UnitCubeHasher);
            let tree = HssTree::from_topology(&bvh_dof, hss_cfg.leaf_size.max(8));
            let sample_rank = hss_cfg.max_rank + 10;
            let hss = HssMatrix::from_matvec_randomized(
                tree,
                &kernel,
                &matvec,
                &matvec,
                sample_rank,
                hss_cfg.tol,
                hss_cfg.max_rank,
            );
            let hss_max_rank = hss.max_rank();
            let ulv = HssUlvFactor::factor(&hss);
            let apply_k_inv = |v: &[f64]| ulv.solve(v);

            let mut p_cols = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for d in 0..4 {
                p_cols[d] = p_mat.iter().map(|r| r[d]).collect();
            }
            let zp = [
                apply_k_inv(&p_cols[0]),
                apply_k_inv(&p_cols[1]),
                apply_k_inv(&p_cols[2]),
                apply_k_inv(&p_cols[3]),
            ];
            let schur_lu = factor_schur_4x4(p_mat, &zp);

            let apply_a = |x: &[f64]| apply_saddle_matvec(m, p_mat, &matvec, x);
            let apply_m_inv =
                |r: &[f64]| apply_saddle_precond(m, p_mat, &zp, &schur_lu, &apply_k_inv, r);

            // Direct ULV + Schur shot.
            let mut sol = apply_m_inv(&rhs_aug);
            let mut rr = rel_res(&apply_a(&sol), &rhs_aug);
            let mut iters = 0usize;
            if rr > 1e-6 {
                let (polished, p_iters, p_rr) =
                    fgmres_solve(n_aug, &sol, &rhs_aug, 8, 8, 1e-6, &apply_a, &apply_m_inv);
                sol = polished;
                iters = p_iters;
                rr = p_rr;
            }
            (
                sol,
                BiharmonicSolveStats {
                    mode,
                    num_unknowns: n_aug,
                    num_sites,
                    iterations: iters,
                    hss_max_rank,
                    rel_residual: rr,
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_bundle::{DualBundleConfig, DualBundleField};
    use crate::dupin::{DupinField, DupinFieldConfig};
    use std::f64::consts::TAU;

    fn trefoil_curve(n: usize) -> Vec<Vec3<f64>> {
        (0..n)
            .map(|i| {
                let t = TAU * (i as f64) / (n as f64);
                let x = t.sin() + 2.0 * (2.0 * t).sin();
                let y = t.cos() - 2.0 * (2.0 * t).cos();
                let z = -(3.0 * t).sin();
                Vec3::new(x, y, z) * 0.4
            })
            .collect()
    }

    #[test]
    fn dupin_solvers_match_on_trefoil() {
        let pts = trefoil_curve(64);
        let probes = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.5, 0.2, 0.1),
            Vec3::new(-0.4, 0.6, -0.2),
            Vec3::new(0.1, -0.5, 0.35),
        ];

        for decoupled in [false, true] {
            let mut base_cfg = DupinFieldConfig::braid_planar_lightfield();
            base_cfg.willmore.decoupled_slope = decoupled;
            base_cfg.solver_mode = BiharmonicSolverMode::SampleBased;
            let f_ref = DupinField::build(&pts, None, &base_cfg);
            assert!(
                f_ref.solve_stats.rel_residual < 1e-6,
                "sample_based residual too high (decoupled={decoupled}): {}",
                f_ref.solve_stats.rel_residual
            );

            for mode in [BiharmonicSolverMode::Gmres, BiharmonicSolverMode::Hss] {
                let mut cfg = base_cfg;
                cfg.solver_mode = mode;
                let f = DupinField::build(&pts, None, &cfg);
                assert!(
                    f.solve_stats.rel_residual < 1e-4,
                    "{mode:?} residual too high (decoupled={decoupled}): {}",
                    f.solve_stats.rel_residual
                );
                for &p in &probes {
                    let v_ref = f_ref.eval_f(p);
                    let v = f.eval_f(p);
                    let diff = (v - v_ref).abs();
                    assert!(
                        diff < 5e-3,
                        "{mode:?} mismatch (decoupled={decoupled}) at {p:?}: ref={v_ref}, got={v}, diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn dual_bundle_solvers_match_on_trefoil() {
        let pts = trefoil_curve(48);
        let probes = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.45, 0.15, 0.12),
            Vec3::new(-0.35, 0.45, -0.25),
        ];

        let base_cfg = DualBundleConfig {
            solver_mode: BiharmonicSolverMode::SampleBased,
            ..Default::default()
        };
        let d_ref = DualBundleField::build(&pts, None, &base_cfg);

        for mode in [BiharmonicSolverMode::Gmres, BiharmonicSolverMode::Hss] {
            let mut cfg = base_cfg;
            cfg.solver_mode = mode;
            cfg.dupin.solver_mode = mode;
            let d = DualBundleField::build(&pts, None, &cfg);
            assert!(
                d.rectifying_field.solve_stats.rel_residual < 1e-4,
                "dual {mode:?} rectifying residual too high: {}",
                d.rectifying_field.solve_stats.rel_residual
            );
            for &p in &probes {
                let r_ref = d_ref.rectifying_field.eval_f(p);
                let r_got = d.rectifying_field.eval_f(p);
                let diff = (r_got - r_ref).abs();
                assert!(
                    diff < 5e-3,
                    "dual {mode:?} rectifying mismatch at {p:?}: ref={r_ref}, got={r_got}, diff={diff}"
                );
            }
        }
    }
}
