#![allow(clippy::needless_range_loop)]

//! Selectable linear solvers for screened biharmonic saddle-point systems:
//! - [`BiharmonicSolverMode::SampleBased`]: dense pivoted LU collocation (baseline).
//! - [`BiharmonicSolverMode::Gmres`]: matrix-free right-preconditioned FGMRES(40) using
//!   `calder` quadrupole treecode matvecs with an exact leaf-block + 4×4 affine Schur preconditioner.
//! - [`BiharmonicSolverMode::Hss`]: matrix-free randomized Tree-HSS (`calder::hss`) + ULV direct
//!   solve with exact 4×4 affine Schur complement and optional short FGMRES polish.

use arp::{BvhTree, Vec3, UNULL};
use calder::hss::dense::LuFactor;
use calder::hss::{DenseMat, HssConfig, HssMatrix, HssTree, HssUlvFactor};
use calder::kernel::TreecodeKernel;
use calder::pyramid::Pyramid;
use calder::topology::RadixTopology;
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

#[derive(Clone, Copy, Debug)]
struct RawNodeMom {
    s0: f64,
    cp_x: f64,
    cp_y: f64,
    cp_z: f64,
    cp2: f64,
    xx: f64,
    yy: f64,
    zz: f64,
    xy: f64,
    xz: f64,
    yz: f64,
}

impl RawNodeMom {
    const ZERO: Self = Self {
        s0: 0.0,
        cp_x: 0.0,
        cp_y: 0.0,
        cp_z: 0.0,
        cp2: 0.0,
        xx: 0.0,
        yy: 0.0,
        zz: 0.0,
        xy: 0.0,
        xz: 0.0,
        yz: 0.0,
    };

    #[inline]
    fn from_weighted_pos(p: Vec3<f64>, w: f64) -> Self {
        let px = p[0];
        let py = p[1];
        let pz = p[2];
        let wx = w * px;
        let wy = w * py;
        let wz = w * pz;
        Self {
            s0: w,
            cp_x: wx,
            cp_y: wy,
            cp_z: wz,
            cp2: wx * px + wy * py + wz * pz,
            xx: wx * px,
            yy: wy * py,
            zz: wz * pz,
            xy: wx * py,
            xz: wx * pz,
            yz: wy * pz,
        }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            s0: self.s0 + o.s0,
            cp_x: self.cp_x + o.cp_x,
            cp_y: self.cp_y + o.cp_y,
            cp_z: self.cp_z + o.cp_z,
            cp2: self.cp2 + o.cp2,
            xx: self.xx + o.xx,
            yy: self.yy + o.yy,
            zz: self.zz + o.zz,
            xy: self.xy + o.xy,
            xz: self.xz + o.xz,
            yz: self.yz + o.yz,
        }
    }
}

/// Precomputed CSR interaction cache for fast, allocation-free screened biharmonic matvecs
/// (`K * w`), supporting both small exact dense matrices and hierarchical quadrupole treecodes.
pub struct BihMatvecCache {
    m: usize,
    k_dense: Option<Vec<f64>>,
    // Hierarchical CSR cache (when `k_dense` is `None`):
    indices: Vec<usize>,
    pts: Vec<Vec3<f64>>,
    rev_bfs: Vec<usize>,
    left_is_leaf: Vec<bool>,
    right_is_leaf: Vec<bool>,
    left_id: Vec<usize>,
    right_id: Vec<usize>,
    node_p0: Vec<[f64; 3]>,
    near_off: Vec<usize>,
    near_idx: Vec<u32>,
    near_k: Vec<f64>,
    far_off: Vec<usize>,
    far_nid: Vec<u32>,
    /// `[g0, a1, a2, rx, ry, rz]` per far `(target, node)` interaction.
    far_coef: Vec<[f64; 6]>,
}

impl BihMatvecCache {
    /// Build a reusable matvec cache over `pts` reusing a prebuilt `BvhTree<1>`.
    ///
    /// When `decoupled_nc = Some(n_c)`, `pts` is assumed to follow `[p0, p+, p-, hull]` order
    /// and each `(p0_s, p+_s, p-_s)` triple shares the **identical** BVH interaction list to
    /// eliminate node-switching discontinuities in finite-difference slope rows.
    pub fn build(
        bvh: &BvhTree<1>,
        pts: &[Vec3<f64>],
        eps2: f64,
        tau_eff: f64,
        bh_eps: f64,
        decoupled_nc: Option<usize>,
    ) -> Self {
        let m = pts.len();
        if m == 0 || m <= 384 || bh_eps <= 0.0 || bvh.internal_nodes().is_empty() {
            let mut k_dense = vec![0.0; m * m];
            for i in 0..m {
                let pi = pts[i];
                for j in i..m {
                    let rho = ((pi - pts[j]).norm_sq() + eps2).sqrt();
                    let val = eval_screened_bih_kernel(rho, tau_eff).0;
                    k_dense[i * m + j] = val;
                    k_dense[j * m + i] = val;
                }
            }
            return Self {
                m,
                k_dense: Some(k_dense),
                indices: Vec::new(),
                pts: Vec::new(),
                rev_bfs: Vec::new(),
                left_is_leaf: Vec::new(),
                right_is_leaf: Vec::new(),
                left_id: Vec::new(),
                right_id: Vec::new(),
                node_p0: Vec::new(),
                near_off: Vec::new(),
                near_idx: Vec::new(),
                near_k: Vec::new(),
                far_off: Vec::new(),
                far_nid: Vec::new(),
                far_coef: Vec::new(),
            };
        }

        let indices = bvh.indices().to_vec();
        let internal = bvh.internal_nodes();
        let n_int = internal.len();
        let rev_bfs: Vec<usize> = bvh.bfs_order().iter().rev().copied().collect();

        let mut left_is_leaf = vec![false; n_int];
        let mut right_is_leaf = vec![false; n_int];
        let mut left_id = vec![0usize; n_int];
        let mut right_id = vec![0usize; n_int];
        let mut node_p0 = vec![[0.0; 3]; n_int];
        let mut xyz_min = vec![Vec3::ZERO; n_int];
        let mut xyz_max = vec![Vec3::ZERO; n_int];
        let mut half_diag = vec![0.0; n_int];

        for nid in 0..n_int {
            let rn = internal[nid];
            left_is_leaf[nid] = rn.left_leaf();
            right_is_leaf[nid] = rn.right_leaf();
            left_id[nid] = if rn.left_leaf() { rn.start } else { rn.split };
            right_id[nid] = if rn.right_leaf() {
                rn.end
            } else {
                rn.split + 1
            };
            let ext = bvh.bvh.internal[nid];
            xyz_min[nid] = ext.min;
            xyz_max[nid] = ext.max;
            let c = (ext.min + ext.max) * 0.5;
            node_p0[nid] = [c[0], c[1], c[2]];
            half_diag[nid] = 0.5 * (ext.max - ext.min).norm();
        }

        let mac = bh_eps.clamp(0.07, 0.09);
        let mac2 = mac * mac;

        let box_dist2 = |q: Vec3<f64>, lo: Vec3<f64>, hi: Vec3<f64>| -> f64 {
            let mut d2 = 0.0;
            for k in 0..3 {
                let qk = q[k];
                let d = if qk < lo[k] {
                    lo[k] - qk
                } else if qk > hi[k] {
                    qk - hi[k]
                } else {
                    0.0
                };
                d2 += d * d;
            }
            d2
        };

        let traverse = |q: Vec3<f64>, extra_pad: f64, far_out: &mut Vec<u32>, near_out: &mut Vec<u32>| {
            far_out.clear();
            near_out.clear();
            let mut stack = Vec::with_capacity(64);
            stack.push(0usize);
            while let Some(nid) = stack.pop() {
                let rn = internal[nid];
                if rn.split == UNULL {
                    continue;
                }
                let hd = half_diag[nid];
                let d2 = box_dist2(q, xyz_min[nid], xyz_max[nid]);
                let min_sep = 4.0 * hd + 4.0 * extra_pad;
                if d2 > min_sep * min_sep && hd * hd < mac2 * d2 {
                    far_out.push(nid as u32);
                    continue;
                }
                if rn.left_leaf() {
                    near_out.push(indices[rn.start] as u32);
                } else {
                    stack.push(rn.split);
                }
                if rn.right_leaf() {
                    near_out.push(indices[rn.end] as u32);
                } else {
                    stack.push(rn.split + 1);
                }
            }
        };

        let push_target_lists = |q: Vec3<f64>,
                                 far_list: &[u32],
                                 near_list: &[u32],
                                 near_idx: &mut Vec<u32>,
                                 near_k: &mut Vec<f64>,
                                 far_nid: &mut Vec<u32>,
                                 far_coef: &mut Vec<[f64; 6]>| {
            for &j_u32 in near_list {
                let j = j_u32 as usize;
                let rho = ((q - pts[j]).norm_sq() + eps2).sqrt();
                near_idx.push(j_u32);
                near_k.push(eval_screened_bih_kernel(rho, tau_eff).0);
            }
            for &nid_u32 in far_list {
                let p0 = node_p0[nid_u32 as usize];
                let rx = q[0] - p0[0];
                let ry = q[1] - p0[1];
                let rz = q[2] - p0[2];
                let r2 = rx * rx + ry * ry + rz * rz;
                let rho = (r2 + eps2).sqrt();
                let (g0, g1, g2) = eval_screened_bih_kernel(rho, tau_eff);
                let inv_r = 1.0 / rho;
                let a1 = g1 * inv_r;
                let a2 = (g2 - a1) * inv_r * inv_r;
                far_nid.push(nid_u32);
                far_coef.push([g0, a1, a2, rx, ry, rz]);
            }
        };

        let mut near_off = vec![0usize; m + 1];
        let mut far_off = vec![0usize; m + 1];
        let mut near_idx = Vec::with_capacity(m * 32);
        let mut near_k = Vec::with_capacity(m * 32);
        let mut far_nid = Vec::with_capacity(m * 32);
        let mut far_coef = Vec::with_capacity(m * 32);

        let mut row_far: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut row_near: Vec<Vec<u32>> = vec![Vec::new(); m];

        if let Some(n_c) = decoupled_nc {
            let mut f_tmp = Vec::with_capacity(64);
            let mut n_tmp = Vec::with_capacity(64);
            for s in 0..n_c {
                let p0 = pts[s];
                let delta_s = (pts[n_c + s] - p0).norm().max((pts[2 * n_c + s] - p0).norm());
                traverse(p0, delta_s, &mut f_tmp, &mut n_tmp);
                row_far[s] = f_tmp.clone();
                row_near[s] = n_tmp.clone();
                row_far[n_c + s] = f_tmp.clone();
                row_near[n_c + s] = n_tmp.clone();
                row_far[2 * n_c + s] = f_tmp.clone();
                row_near[2 * n_c + s] = n_tmp.clone();
            }
            for a in (3 * n_c)..m {
                traverse(pts[a], 0.0, &mut f_tmp, &mut n_tmp);
                row_far[a] = f_tmp.clone();
                row_near[a] = n_tmp.clone();
            }
        } else {
            let mut f_tmp = Vec::with_capacity(64);
            let mut n_tmp = Vec::with_capacity(64);
            for a in 0..m {
                traverse(pts[a], 0.0, &mut f_tmp, &mut n_tmp);
                row_far[a] = f_tmp.clone();
                row_near[a] = n_tmp.clone();
            }
        }

        for a in 0..m {
            near_off[a] = near_idx.len();
            far_off[a] = far_nid.len();
            push_target_lists(
                pts[a],
                &row_far[a],
                &row_near[a],
                &mut near_idx,
                &mut near_k,
                &mut far_nid,
                &mut far_coef,
            );
        }
        near_off[m] = near_idx.len();
        far_off[m] = far_nid.len();

        Self {
            m,
            k_dense: None,
            indices,
            pts: pts.to_vec(),
            rev_bfs,
            left_is_leaf,
            right_is_leaf,
            left_id,
            right_id,
            node_p0,
            near_off,
            near_idx,
            near_k,
            far_off,
            far_nid,
            far_coef,
        }
    }

    /// Evaluate `y = K * w` using the precomputed dense or hierarchical CSR cache.
    pub fn matvec(&self, w: &[f64]) -> Vec<f64> {
        let m = self.m;
        debug_assert_eq!(w.len(), m);
        if let Some(ref kd) = self.k_dense {
            let mut y = vec![0.0; m];
            for (i, yi) in y.iter_mut().enumerate() {
                let row = &kd[i * m..(i + 1) * m];
                let mut s = 0.0;
                for (&kij, &wj) in row.iter().zip(w.iter()) {
                    s += kij * wj;
                }
                *yi = s;
            }
            return y;
        }

        let n_int = self.node_p0.len();
        let mut leaf_mom = Vec::with_capacity(m);
        for &orig in &self.indices {
            leaf_mom.push(RawNodeMom::from_weighted_pos(self.pts[orig], w[orig]));
        }
        let mut raw_nodes = vec![RawNodeMom::ZERO; n_int];
        for &uid in &self.rev_bfs {
            let l = if self.left_is_leaf[uid] {
                leaf_mom[self.left_id[uid]]
            } else {
                raw_nodes[self.left_id[uid]]
            };
            let r = if self.right_is_leaf[uid] {
                leaf_mom[self.right_id[uid]]
            } else {
                raw_nodes[self.right_id[uid]]
            };
            raw_nodes[uid] = l.add(r);
        }

        // Shift moments once per internal node to its precomputed geometric center `node_p0`.
        // Layout: `[s0, s1x, s1y, s1z, tr_d, qxx, qyy, qzz, qxy, qxz, qyz]`.
        let mut shifted = vec![[0.0; 11]; n_int];
        for (nid, rm) in raw_nodes.iter().enumerate() {
            let s0 = rm.s0;
            let [px, py, pz] = self.node_p0[nid];
            let s1x = rm.cp_x - px * s0;
            let s1y = rm.cp_y - py * s0;
            let s1z = rm.cp_z - pz * s0;
            let p2 = px * px + py * py + pz * pz;
            let tr_d = rm.cp2 - 2.0 * (px * rm.cp_x + py * rm.cp_y + pz * rm.cp_z) + s0 * p2;
            let qxx = rm.xx - 2.0 * px * rm.cp_x + s0 * px * px;
            let qyy = rm.yy - 2.0 * py * rm.cp_y + s0 * py * py;
            let qzz = rm.zz - 2.0 * pz * rm.cp_z + s0 * pz * pz;
            let qxy = rm.xy - px * rm.cp_y - py * rm.cp_x + s0 * px * py;
            let qxz = rm.xz - px * rm.cp_z - pz * rm.cp_x + s0 * px * pz;
            let qyz = rm.yz - py * rm.cp_z - pz * rm.cp_y + s0 * py * pz;
            shifted[nid] = [s0, s1x, s1y, s1z, tr_d, qxx, qyy, qzz, qxy, qxz, qyz];
        }

        let mut y = vec![0.0; m];
        for a in 0..m {
            let mut sum = 0.0;
            for k in self.near_off[a]..self.near_off[a + 1] {
                sum += self.near_k[k] * w[self.near_idx[k] as usize];
            }
            for k in self.far_off[a]..self.far_off[a + 1] {
                let c = self.far_coef[k];
                let sm = shifted[self.far_nid[k] as usize];
                let g0 = c[0];
                let a1 = c[1];
                let a2 = c[2];
                let rx = c[3];
                let ry = c[4];
                let rz = c[5];
                let r_s1 = rx * sm[1] + ry * sm[2] + rz * sm[3];
                let r_q_r = rx * rx * sm[5]
                    + ry * ry * sm[6]
                    + rz * rz * sm[7]
                    + 2.0 * (rx * ry * sm[8] + rx * rz * sm[9] + ry * rz * sm[10]);
                sum += sm[0] * g0 - a1 * r_s1 + 0.5 * (a1 * sm[4] + a2 * r_q_r);
            }
            y[a] = sum;
        }
        y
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
            // Symmetric equilibration of slope/dipole rows and [1, x, y, z] saddle block.
            let is_slope: Vec<bool> = p_mat.iter().map(|pr| pr[0].abs() < 0.5).collect();
            let val_idx: Vec<usize> = (0..m).filter(|&i| !is_slope[i]).collect();
            let slope_idx: Vec<usize> = (0..m).filter(|&i| is_slope[i]).collect();
            let n_val = val_idx.len();
            let n_samp = n_val.clamp(1, 32);
            let step = (n_val / n_samp).max(1);
            let mut k_sum = 0.0;
            let mut k_cnt = 0usize;
            let mut p2_sum = 0.0;
            let mut p_cnt = 0usize;
            for ia in (0..n_val).step_by(step) {
                let i = val_idx[ia];
                p2_sum += dof_pos[i].norm_sq();
                p_cnt += 1;
                for ib in (0..n_val).step_by(step) {
                    k_sum += kernel(i, val_idx[ib]).abs();
                    k_cnt += 1;
                }
            }
            let mean_k00 = if k_cnt > 0 {
                (k_sum / (k_cnt as f64)).max(1e-6)
            } else {
                1.0
            };
            let rms_pos = if p_cnt > 0 {
                (p2_sum / (p_cnt as f64)).max(1e-8).sqrt()
            } else {
                1.0
            };
            let s_d = if !slope_idx.is_empty() {
                let mut d_sum = 0.0;
                for &i in &slope_idx {
                    d_sum += kernel(i, i).abs();
                }
                let mean_kdd = (d_sum / (slope_idx.len() as f64)).max(1e-6);
                (mean_k00 / mean_kdd).sqrt()
            } else {
                1.0
            };
            let s_0 = mean_k00;
            let s_xyz = mean_k00 / rms_pos.max(1e-4);

            let d_eq: Vec<f64> = is_slope
                .iter()
                .map(|&sl| if sl { s_d } else { 1.0 })
                .collect();
            let p_eq: Vec<[f64; 4]> = p_mat
                .iter()
                .zip(d_eq.iter())
                .map(|(pr, &di)| {
                    [
                        pr[0] * di * s_0,
                        pr[1] * di * s_xyz,
                        pr[2] * di * s_xyz,
                        pr[3] * di * s_xyz,
                    ]
                })
                .collect();
            let mut rhs_eq = vec![0.0; n_aug];
            for i in 0..m {
                rhs_eq[i] = d_eq[i] * rhs[i];
            }
            let kernel_eq = |i: usize, j: usize| -> f64 { d_eq[i] * d_eq[j] * kernel(i, j) };
            let matvec_eq = |v: &[f64]| -> Vec<f64> {
                let vs: Vec<f64> = v.iter().zip(d_eq.iter()).map(|(&vi, &di)| vi * di).collect();
                let mut y = matvec(&vs);
                for (yi, &di) in y.iter_mut().zip(d_eq.iter()) {
                    *yi *= di;
                }
                y
            };

            let adj: Vec<usize> = (0..m).collect();
            let bvh_dof = BvhTree::<1>::from_mesh_with_hasher(dof_pos, &adj, &arp::UnitCubeHasher);
            let tree = HssTree::balanced_with_perm(bvh_dof.indices().to_vec(), 32);

            // Equilibrated two-level Beatson–Cherrie–Mouat local-cardinal overlapping RAS
            // + multiplicative coarse saddle-point preconditioner over balanced Morton leaves.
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
                        let v = kernel_eq(oa, tree.perm[es + b]);
                        d_loc.set(a, b, v);
                        d_loc.set(b, a, v);
                    }
                    let pr = p_eq[oa];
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

            // Coarse saddle-point matrix combining spatially isolated DOFs (far-field hull
            // and groove probes detected via Morton-neighbor spacing) with evenly strided
            // leaf DOFs (<= 144 DOFs total).
            let coarse_cap = m.min(144);
            let coarse_idx: Vec<usize> = if m <= coarse_cap {
                (0..m).collect()
            } else {
                let mut picked = Vec::with_capacity(coarse_cap);
                let mut used = vec![false; m];

                let mut iso_scores: Vec<(f64, usize)> = (0..m)
                    .map(|t| {
                        let oi = tree.perm[t];
                        let p = dof_pos[oi];
                        let mut d_min = f64::INFINITY;
                        if t > 0 {
                            d_min = d_min.min((p - dof_pos[tree.perm[t - 1]]).norm());
                        }
                        if t + 1 < m {
                            d_min = d_min.min((p - dof_pos[tree.perm[t + 1]]).norm());
                        }
                        (d_min, oi)
                    })
                    .collect();
                iso_scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                let isolated_cap = (coarse_cap / 2).min(m);
                for &(_, oi) in iso_scores.iter().take(isolated_cap) {
                    if !used[oi] {
                        used[oi] = true;
                        picked.push(oi);
                    }
                }

                let rem = coarse_cap.saturating_sub(picked.len());
                if rem > 0 {
                    let n_leaves = leaf_spans.len().max(1);
                    let per_leaf = rem.div_ceil(n_leaves).max(1);
                    let mut leaf_cands = Vec::with_capacity(rem + n_leaves);
                    for &(s, e) in &leaf_spans {
                        let len = e - s;
                        if len == 0 {
                            continue;
                        }
                        let take = per_leaf.min(len);
                        for t in 0..take {
                            let off = ((2 * t + 1) * len) / (2 * take);
                            let oi = tree.perm[s + off.min(len - 1)];
                            if !used[oi] {
                                used[oi] = true;
                                leaf_cands.push(oi);
                            }
                        }
                    }
                    if leaf_cands.len() > rem {
                        let total = leaf_cands.len();
                        for i in 0..rem {
                            picked.push(leaf_cands[(i * total) / rem]);
                        }
                    } else {
                        picked.extend_from_slice(&leaf_cands);
                    }
                }
                picked
            };
            let nc = coarse_idx.len();
            let mut a_c = DenseMat::zeros(nc + 4, nc + 4);
            for a in 0..nc {
                let oa = coarse_idx[a];
                for b in a..nc {
                    let v = kernel_eq(oa, coarse_idx[b]);
                    a_c.set(a, b, v);
                    a_c.set(b, a, v);
                }
                let pr = p_eq[oa];
                for d in 0..4 {
                    a_c.set(a, nc + d, pr[d]);
                    a_c.set(nc + d, a, pr[d]);
                }
            }
            for d in 0..4 {
                a_c.set(nc + d, nc + d, -1e-12);
            }
            let coarse_lu = LuFactor::factor(&a_c);

            let apply_a_eq = |x: &[f64]| apply_saddle_matvec(m, &p_eq, &matvec_eq, x);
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
                let ax1 = apply_a_eq(&x1);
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
            let (mut sol, iters, _) =
                fgmres_solve(n_aug, &x0, &rhs_eq, 80, 240, 1e-6, &apply_a_eq, &apply_m_inv);
            for i in 0..m {
                sol[i] *= d_eq[i];
            }
            sol[m] *= s_0;
            sol[m + 1] *= s_xyz;
            sol[m + 2] *= s_xyz;
            sol[m + 3] *= s_xyz;
            let apply_a_raw = |x: &[f64]| apply_saddle_matvec(m, p_mat, &matvec, x);
            let rr = rel_res(&apply_a_raw(&sol), &rhs_aug);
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
            // Symmetric equilibration of slope/dipole rows and [1, x, y, z] saddle block.
            let is_slope: Vec<bool> = p_mat.iter().map(|pr| pr[0].abs() < 0.5).collect();
            let val_idx: Vec<usize> = (0..m).filter(|&i| !is_slope[i]).collect();
            let slope_idx: Vec<usize> = (0..m).filter(|&i| is_slope[i]).collect();
            let n_val = val_idx.len();
            let n_samp = n_val.clamp(1, 32);
            let step = (n_val / n_samp).max(1);
            let mut k_sum = 0.0;
            let mut k_cnt = 0usize;
            let mut p2_sum = 0.0;
            let mut p_cnt = 0usize;
            for ia in (0..n_val).step_by(step) {
                let i = val_idx[ia];
                p2_sum += dof_pos[i].norm_sq();
                p_cnt += 1;
                for ib in (0..n_val).step_by(step) {
                    k_sum += kernel(i, val_idx[ib]).abs();
                    k_cnt += 1;
                }
            }
            let mean_k00 = if k_cnt > 0 {
                (k_sum / (k_cnt as f64)).max(1e-6)
            } else {
                1.0
            };
            let rms_pos = if p_cnt > 0 {
                (p2_sum / (p_cnt as f64)).max(1e-8).sqrt()
            } else {
                1.0
            };
            let s_d = if !slope_idx.is_empty() {
                let mut d_sum = 0.0;
                for &i in &slope_idx {
                    d_sum += kernel(i, i).abs();
                }
                let mean_kdd = (d_sum / (slope_idx.len() as f64)).max(1e-6);
                (mean_k00 / mean_kdd).sqrt()
            } else {
                1.0
            };
            let s_0 = mean_k00;
            let s_xyz = mean_k00 / rms_pos.max(1e-4);

            let d_eq: Vec<f64> = is_slope
                .iter()
                .map(|&sl| if sl { s_d } else { 1.0 })
                .collect();
            let p_eq: Vec<[f64; 4]> = p_mat
                .iter()
                .zip(d_eq.iter())
                .map(|(pr, &di)| {
                    [
                        pr[0] * di * s_0,
                        pr[1] * di * s_xyz,
                        pr[2] * di * s_xyz,
                        pr[3] * di * s_xyz,
                    ]
                })
                .collect();
            let mut rhs_eq = vec![0.0; n_aug];
            for i in 0..m {
                rhs_eq[i] = d_eq[i] * rhs[i];
            }
            let kernel_eq = |i: usize, j: usize| -> f64 { d_eq[i] * d_eq[j] * kernel(i, j) };
            let matvec_eq = |v: &[f64]| -> Vec<f64> {
                let vs: Vec<f64> = v.iter().zip(d_eq.iter()).map(|(&vi, &di)| vi * di).collect();
                let mut y = matvec(&vs);
                for (yi, &di) in y.iter_mut().zip(d_eq.iter()) {
                    *yi *= di;
                }
                y
            };

            let adj: Vec<usize> = (0..m).collect();
            let bvh_dof = BvhTree::<1>::from_mesh_with_hasher(dof_pos, &adj, &arp::UnitCubeHasher);
            let tree = HssTree::balanced_with_perm(bvh_dof.indices().to_vec(), 40);
            let max_rank = hss_cfg.max_rank.clamp(16, 28);
            let sample_rank = max_rank + 8;
            let tol = hss_cfg.tol.min(1e-6);
            let hss = HssMatrix::from_sym_matvec_randomized(
                tree,
                kernel_eq,
                matvec_eq,
                sample_rank,
                tol,
                max_rank,
            );
            let hss_max_rank = hss.max_rank();
            let ulv = HssUlvFactor::factor(&hss);
            let apply_k_inv = |v: &[f64]| ulv.solve(v);

            let mut p_cols = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for d in 0..4 {
                p_cols[d] = p_eq.iter().map(|r| r[d]).collect();
            }
            let zp = [
                apply_k_inv(&p_cols[0]),
                apply_k_inv(&p_cols[1]),
                apply_k_inv(&p_cols[2]),
                apply_k_inv(&p_cols[3]),
            ];
            let schur_lu = factor_schur_4x4(&p_eq, &zp);

            let apply_a_eq = |x: &[f64]| apply_saddle_matvec(m, &p_eq, &matvec_eq, x);
            let apply_m_inv =
                |r: &[f64]| apply_saddle_precond(m, &p_eq, &zp, &schur_lu, &apply_k_inv, r);

            // Direct ULV + Schur shot.
            let mut sol = apply_m_inv(&rhs_eq);
            let mut rr_eq = rel_res(&apply_a_eq(&sol), &rhs_eq);
            let mut iters = 0usize;
            if rr_eq > 1e-6 {
                let (polished, p_iters, p_rr) =
                    fgmres_solve(n_aug, &sol, &rhs_eq, 64, 96, 1e-6, &apply_a_eq, &apply_m_inv);
                sol = polished;
                iters = p_iters;
                rr_eq = p_rr;
            }
            let _ = rr_eq;
            for i in 0..m {
                sol[i] *= d_eq[i];
            }
            sol[m] *= s_0;
            sol[m + 1] *= s_xyz;
            sol[m + 2] *= s_xyz;
            sol[m + 3] *= s_xyz;
            let apply_a_raw = |x: &[f64]| apply_saddle_matvec(m, p_mat, &matvec, x);
            let rr = rel_res(&apply_a_raw(&sol), &rhs_aug);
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
                    f.solve_stats.rel_residual < 1e-5,
                    "{mode:?} residual too high (decoupled={decoupled}): {}",
                    f.solve_stats.rel_residual
                );
                for &p in &probes {
                    let v_ref = f_ref.eval_f(p);
                    let v = f.eval_f(p);
                    let diff = (v - v_ref).abs();
                    assert!(
                        diff < 1e-3,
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
                d.rectifying_field.solve_stats.rel_residual < 1e-5,
                "dual {mode:?} rectifying residual too high: {}",
                d.rectifying_field.solve_stats.rel_residual
            );
            for &p in &probes {
                let r_ref = d_ref.rectifying_field.eval_f(p);
                let r_got = d.rectifying_field.eval_f(p);
                let diff = (r_got - r_ref).abs();
                assert!(
                    diff < 1e-3,
                    "dual {mode:?} rectifying mismatch at {p:?}: ref={r_ref}, got={r_got}, diff={diff}"
                );
            }
        }
    }

    #[test]
    fn large_trefoil_solver_parity_and_timing() {
        let pts = trefoil_curve(160);
        let probes = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.5, 0.2, 0.1),
            Vec3::new(-0.4, 0.6, -0.2),
            Vec3::new(0.1, -0.5, 0.35),
        ];
        let mut failures = Vec::new();
        for decoupled in [false, true] {
            let mut base_cfg = DupinFieldConfig::braid_planar_lightfield();
            base_cfg.willmore.decoupled_slope = decoupled;
            base_cfg.solver_mode = BiharmonicSolverMode::SampleBased;
            let t0 = std::time::Instant::now();
            let f_ref = DupinField::build(&pts, None, &base_cfg);
            let ms_ref = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[n=160 decoupled={decoupled}] SampleBased: {ms_ref:.1} ms | {}",
                f_ref.solve_stats.format_short()
            );
            for mode in [BiharmonicSolverMode::Gmres, BiharmonicSolverMode::Hss] {
                let mut cfg = base_cfg;
                cfg.solver_mode = mode;
                let t = std::time::Instant::now();
                let f = DupinField::build(&pts, None, &cfg);
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                let max_diff = probes
                    .iter()
                    .map(|&p| (f.eval_f(p) - f_ref.eval_f(p)).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!(
                    "[n=160 decoupled={decoupled}] {mode:?}: {ms:.1} ms | max_diff={max_diff:.2e} | {}",
                    f.solve_stats.format_short()
                );
                if f.solve_stats.rel_residual >= 1e-5 {
                    failures.push(format!(
                        "large {mode:?} (decoupled={decoupled}) residual too high: {}",
                        f.solve_stats.rel_residual
                    ));
                }
                if max_diff >= 1e-3 {
                    failures.push(format!(
                        "large {mode:?} (decoupled={decoupled}) max_diff={max_diff}"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
