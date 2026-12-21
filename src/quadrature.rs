#![allow(clippy::needless_range_loop)]

//! Shared 3-point Gauss–Legendre edge quadrature and associative `calder::PyramidOp` moments.
//!
//! All tree traversal and Barnes–Hut / exact evaluation live in `calder::SourceHierarchy` and
//! `crate::kernels` — this module defines only quadrature sampling and monoid leaf/node data.

use arp::Vec3;
use calder::pyramid::PyramidOp;

/// 3-point Gauss–Legendre nodes on `[0, 1]`.
pub const GL3_T: [f64; 3] = [
    0.5 * (1.0 - 0.774_596_669_241_483_4),
    0.5,
    0.5 * (1.0 + 0.774_596_669_241_483_4),
];
/// 3-point Gauss–Legendre weights on `[0, 1]` (sum = 1.0).
pub const GL3_W: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

/// Smoothly interpolated 3-point Gauss–Legendre quadrature samples along closed curve loops.
#[derive(Clone, Debug, Default)]
pub struct CurveQuadSamples {
    pub pos: Vec<Vec3<f64>>,
    pub t: Vec<Vec3<f64>>,
    pub n: Vec<Vec3<f64>>,
    pub b: Vec<Vec3<f64>>,
    pub w: Vec<f64>,
    pub mean_edge_len: f64,
}

impl CurveQuadSamples {
    /// Emit 3 Gauss–Legendre samples per edge with linearly interpolated Darboux frames
    /// re-orthonormalized against the edge tangent.
    pub fn from_frames(
        pts: &[Vec3<f64>],
        nxt: &[usize],
        n_in: &[Vec3<f64>],
        bitangents: &[Vec3<f64>],
    ) -> Self {
        let nv = pts.len();
        let mut pos = Vec::with_capacity(nv * 3);
        let mut t_vec = Vec::with_capacity(nv * 3);
        let mut n_vec = Vec::with_capacity(nv * 3);
        let mut b_vec = Vec::with_capacity(nv * 3);
        let mut w = Vec::with_capacity(nv * 3);
        let mut len_sum = 0.0;
        let mut edge_cnt = 0usize;

        for i in 0..nv {
            let j = nxt[i];
            let p0 = pts[i];
            let p1 = pts[j];
            let e = p1 - p0;
            let len = e.norm();
            if len <= 1e-12 || !len.is_finite() {
                continue;
            }
            len_sum += len;
            edge_cnt += 1;
            let tang = e * (1.0 / len);

            let n0 = n_in[i];
            let n1 = n_in[j];
            let b0 = bitangents[i];
            let b1 = bitangents[j];

            for k in 0..3 {
                let u = GL3_T[k];
                let q = p0 + e * u;
                let n_raw = n0 * (1.0 - u) + n1 * u;
                let n_perp = n_raw - tang * n_raw.dot(tang);
                let nl = n_perp.norm();
                let n_unit = if nl > 1e-12 && nl.is_finite() {
                    n_perp * (1.0 / nl)
                } else {
                    let fb = n0 - tang * n0.dot(tang);
                    let fbl = fb.norm();
                    if fbl > 1e-12 {
                        fb * (1.0 / fbl)
                    } else {
                        let up = if tang[2].abs() < 0.9 {
                            Vec3::new(0.0, 0.0, 1.0)
                        } else {
                            Vec3::new(1.0, 0.0, 0.0)
                        };
                        up.cross(tang).normalized()
                    }
                };
                let b_raw = tang.cross(n_unit);
                let bl = b_raw.norm();
                let b_unit = if bl > 1e-12 && bl.is_finite() {
                    b_raw * (1.0 / bl)
                } else {
                    (b0 * (1.0 - u) + b1 * u).normalized()
                };
                pos.push(q);
                t_vec.push(tang);
                n_vec.push(n_unit);
                b_vec.push(b_unit);
                w.push(GL3_W[k] * len);
            }
        }

        let mean_edge_len = if edge_cnt > 0 {
            len_sum / (edge_cnt as f64)
        } else {
            0.0
        };
        Self {
            pos,
            t: t_vec,
            n: n_vec,
            b: b_vec,
            w,
            mean_edge_len,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
}

#[inline]
fn add_mat3(mut a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    for r in 0..3 {
        for c in 0..3 {
            a[r][c] += b[r][c];
        }
    }
    a
}

/// Associative far-field moment for Darboux-frame kernels (`PluckerField`, `MobiusCocycleField`).
#[derive(Clone, Copy, Debug)]
pub struct FrameMoment {
    pub w_sum: f64,
    pub w_pos: Vec3<f64>,
    pub t_sum: Vec3<f64>,
    pub n_sum: Vec3<f64>,
    pub b_sum: Vec3<f64>,
    /// `Σ w_j T_j T_j^T` for Plücker web far-field `|d × T|^2 = |d|^2 - d^T (T T^T) d`.
    pub tt_sum: [[f64; 3]; 3],
    /// `Σ w_j (n_j b_j^T + b_j n_j^T)` for Plücker saddle far-field `2 (n·d)(b·d)`.
    pub nb_sym_sum: [[f64; 3]; 3],
}

impl FrameMoment {
    pub const ZERO: Self = Self {
        w_sum: 0.0,
        w_pos: Vec3::ZERO,
        t_sum: Vec3::ZERO,
        n_sum: Vec3::ZERO,
        b_sum: Vec3::ZERO,
        tt_sum: [[0.0; 3]; 3],
        nb_sym_sum: [[0.0; 3]; 3],
    };

    #[inline]
    pub fn com(&self) -> Vec3<f64> {
        self.w_pos * (1.0 / self.w_sum.max(1e-30))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameLeaf {
    pub pos: Vec3<f64>,
    pub t: Vec3<f64>,
    pub n: Vec3<f64>,
    pub b: Vec3<f64>,
    pub w: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameMomentOp;

impl PyramidOp for FrameMomentOp {
    type Leaf = FrameLeaf;
    type Node = FrameMoment;

    #[inline]
    fn zero() -> Self::Node {
        FrameMoment::ZERO
    }

    #[inline]
    fn from_leaf(l: &Self::Leaf) -> Self::Node {
        let mut tt = [[0.0; 3]; 3];
        let mut nb = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                tt[r][c] = l.w * l.t[r] * l.t[c];
                nb[r][c] = l.w * (l.n[r] * l.b[c] + l.b[r] * l.n[c]);
            }
        }
        FrameMoment {
            w_sum: l.w,
            w_pos: l.pos * l.w,
            t_sum: l.t * l.w,
            n_sum: l.n * l.w,
            b_sum: l.b * l.w,
            tt_sum: tt,
            nb_sym_sum: nb,
        }
    }

    #[inline]
    fn combine(a: Self::Node, b: Self::Node) -> Self::Node {
        FrameMoment {
            w_sum: a.w_sum + b.w_sum,
            w_pos: a.w_pos + b.w_pos,
            t_sum: a.t_sum + b.t_sum,
            n_sum: a.n_sum + b.n_sum,
            b_sum: a.b_sum + b.b_sum,
            tt_sum: add_mat3(a.tt_sum, b.tt_sum),
            nb_sym_sum: add_mat3(a.nb_sym_sum, b.nb_sym_sum),
        }
    }
}

/// Associative 2nd-order quadrupole moment for screened biharmonic radial kernels
/// (matching `gaudi/albers/dupin_field.hpp::bih_bh_tree`).
#[derive(Clone, Copy, Debug)]
pub struct BihMoment {
    pub count: f64,
    pub p_sum: Vec3<f64>,
    pub c_sum: f64,
    pub cp_sum: Vec3<f64>,
    pub cp2_sum: f64,
    pub cpp_sum: [[f64; 3]; 3],
}

impl BihMoment {
    pub const ZERO: Self = Self {
        count: 0.0,
        p_sum: Vec3::ZERO,
        c_sum: 0.0,
        cp_sum: Vec3::ZERO,
        cp2_sum: 0.0,
        cpp_sum: [[0.0; 3]; 3],
    };
}

#[derive(Clone, Copy, Debug)]
pub struct BihLeaf {
    pub pos: Vec3<f64>,
    pub c: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BihMomentOp;

impl PyramidOp for BihMomentOp {
    type Leaf = BihLeaf;
    type Node = BihMoment;

    #[inline]
    fn zero() -> Self::Node {
        BihMoment::ZERO
    }

    #[inline]
    fn from_leaf(l: &Self::Leaf) -> Self::Node {
        let mut cpp = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                cpp[r][c] = l.c * l.pos[r] * l.pos[c];
            }
        }
        BihMoment {
            count: 1.0,
            p_sum: l.pos,
            c_sum: l.c,
            cp_sum: l.pos * l.c,
            cp2_sum: l.c * l.pos.norm_sq(),
            cpp_sum: cpp,
        }
    }

    #[inline]
    fn combine(a: Self::Node, b: Self::Node) -> Self::Node {
        BihMoment {
            count: a.count + b.count,
            p_sum: a.p_sum + b.p_sum,
            c_sum: a.c_sum + b.c_sum,
            cp_sum: a.cp_sum + b.cp_sum,
            cp2_sum: a.cp2_sum + b.cp2_sum,
            cpp_sum: add_mat3(a.cpp_sum, b.cpp_sum),
        }
    }
}

/// Upper-triangular pack of a symmetric 6×6 matrix into 21 floats.
#[inline]
pub fn pack_sym6(m: &[[f64; 6]; 6]) -> [f64; 21] {
    let mut out = [0.0; 21];
    let mut k = 0usize;
    for r in 0..6 {
        for c in r..6 {
            out[k] = m[r][c];
            k += 1;
        }
    }
    out
}

/// Unpack 21 upper-triangular floats into a symmetric 6×6 matrix.
#[inline]
pub fn unpack_sym6(p: &[f64; 21]) -> [[f64; 6]; 6] {
    let mut m = [[0.0; 6]; 6];
    let mut k = 0usize;
    for r in 0..6 {
        for c in r..6 {
            m[r][c] = p[k];
            m[c][r] = p[k];
            k += 1;
        }
    }
    m
}

#[derive(Clone, Copy, Debug)]
pub struct QuadricLeaf {
    pub pos: Vec3<f64>,
    pub w_seg: f64,
    pub eps2: f64,
    pub h21: [f64; 21],
}

#[derive(Clone, Copy, Debug)]
pub struct QuadricMoment {
    pub w_sum: f64,
    pub w_pos: Vec3<f64>,
    pub w_eps2: f64,
    pub wh21: [f64; 21],
}

impl QuadricMoment {
    pub const ZERO: Self = Self {
        w_sum: 0.0,
        w_pos: Vec3::ZERO,
        w_eps2: 0.0,
        wh21: [0.0; 21],
    };
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QuadricMomentOp;

impl PyramidOp for QuadricMomentOp {
    type Leaf = QuadricLeaf;
    type Node = QuadricMoment;

    #[inline]
    fn zero() -> Self::Node {
        QuadricMoment::ZERO
    }

    #[inline]
    fn from_leaf(l: &Self::Leaf) -> Self::Node {
        let mut wh = [0.0; 21];
        for (k, &v) in l.h21.iter().enumerate() {
            wh[k] = l.w_seg * v;
        }
        QuadricMoment {
            w_sum: l.w_seg,
            w_pos: l.pos * l.w_seg,
            w_eps2: l.w_seg * l.eps2,
            wh21: wh,
        }
    }

    #[inline]
    fn combine(a: Self::Node, b: Self::Node) -> Self::Node {
        let mut wh = [0.0; 21];
        for (dst, (&va, &vb)) in wh.iter_mut().zip(a.wh21.iter().zip(b.wh21.iter())) {
            *dst = va + vb;
        }
        QuadricMoment {
            w_sum: a.w_sum + b.w_sum,
            w_pos: a.w_pos + b.w_pos,
            w_eps2: a.w_eps2 + b.w_eps2,
            wh21: wh,
        }
    }
}

/// Filament quadrature sample leaf carrying position, unit tangent, and integration weight.
#[derive(Clone, Copy, Debug)]
pub struct FilamentQuadLeaf {
    pub pos: Vec3<f64>,
    pub t: Vec3<f64>,
    pub w: f64,
}

/// Combined mass-weighted center-of-mass and integrated vorticity moment (`Σ w_j`, `Σ w_j p_j`,
/// `Σ w_j T_j`) replacing dual `com_pyr` + `t_pyr` pyramids in `magnetic` and `clebsch`.
#[derive(Clone, Copy, Debug)]
pub struct FilamentQuadMoment {
    pub w_sum: f64,
    pub w_pos: Vec3<f64>,
    pub wt_sum: Vec3<f64>,
}

impl FilamentQuadMoment {
    pub const ZERO: Self = Self {
        w_sum: 0.0,
        w_pos: Vec3::ZERO,
        wt_sum: Vec3::ZERO,
    };

    #[inline]
    pub fn com(&self) -> Vec3<f64> {
        self.w_pos * (1.0 / self.w_sum.max(1e-30))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FilamentQuadOp;

impl PyramidOp for FilamentQuadOp {
    type Leaf = FilamentQuadLeaf;
    type Node = FilamentQuadMoment;

    #[inline]
    fn zero() -> Self::Node {
        FilamentQuadMoment::ZERO
    }

    #[inline]
    fn from_leaf(l: &Self::Leaf) -> Self::Node {
        FilamentQuadMoment {
            w_sum: l.w,
            w_pos: l.pos * l.w,
            wt_sum: l.t * l.w,
        }
    }

    #[inline]
    fn combine(a: Self::Node, b: Self::Node) -> Self::Node {
        FilamentQuadMoment {
            w_sum: a.w_sum + b.w_sum,
            w_pos: a.w_pos + b.w_pos,
            wt_sum: a.wt_sum + b.wt_sum,
        }
    }
}
