#![allow(clippy::needless_range_loop)]

//! Stateless `calder::TreecodeKernel` implementations for every `sequin` implicit field.
//!
//! Pairing these kernels with `calder::SourceHierarchy` gives exact vs hierarchical Barnes–Hut
//! evaluation (`BvhPolicy`, `CovDirPolicy`, `ExcludeBoxOpening`) for free across every field.

use std::f64::consts::PI;

use arp::Vec3;
use calder::biot_savart_pair_with_jacobian;
use calder::kernel::TreecodeKernel;
use calder::pyramid::ComMoment;

use crate::dupin::eval_screened_bih_kernel;
use crate::quadrature::{
    BihLeaf, BihMoment, FilamentQuadLeaf, FilamentQuadMoment, FrameLeaf, FrameMoment, QuadricLeaf,
    QuadricMoment,
};

#[inline]
fn mat3_vec(m: &[[f64; 3]; 3], v: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )
}

#[inline]
fn reflect_axis(v: Vec3<f64>, d: Vec3<f64>, inv_s: f64, sigma: f64) -> Vec3<f64> {
    (v - d * (2.0 * v.dot(d) * inv_s)) * sigma
}

/// Singularity-free `C^∞` mollified Householder reflection:
/// `(|d|² / s) u - (2 (u·d) / s) d`, where `s = |d|² + a²`.
#[inline]
fn reflect_mol(u: Vec3<f64>, d: Vec3<f64>, d2: f64, inv_s: f64) -> Vec3<f64> {
    u * (d2 * inv_s) - d * (2.0 * u.dot(d) * inv_s)
}

#[inline]
fn grad_dot_reflect(
    u: Vec3<f64>,
    v: Vec3<f64>,
    d: Vec3<f64>,
    inv_s: f64,
    sigma: f64,
) -> Vec3<f64> {
    let ud = u.dot(d);
    let vd = v.dot(d);
    (v * ud + u * vd - d * (2.0 * vd * ud * inv_s)) * (-2.0 * sigma * inv_s)
}

#[inline]
fn grad_dot_reflect_mol(
    c: Vec3<f64>,
    u: Vec3<f64>,
    d: Vec3<f64>,
    inv_s: f64,
    a2: f64,
) -> Vec3<f64> {
    let cd = c.dot(d);
    let ud = u.dot(d);
    let cu = c.dot(u);
    d * (2.0 * a2 * cu * inv_s * inv_s)
        - (u * cd + c * ud - d * (2.0 * ud * cd * inv_s)) * (2.0 * inv_s)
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

/// Accumulator for [`LieDipoleKernel`].
#[derive(Clone, Copy, Debug)]
pub struct LieDipoleAcc {
    pub d_sum: Vec3<f64>,
    pub m_c: [[f64; 3]; 3],
    pub w_sum: f64,
    pub k_abs_sum: f64,
}

impl LieDipoleAcc {
    pub const ZERO: Self = Self {
        d_sum: Vec3::ZERO,
        m_c: [[0.0; 3]; 3],
        w_sum: 0.0,
        k_abs_sum: 0.0,
    };
}

/// Conformal bipolar Lie contact-sphere dipole kernel matching `dupin_field.hpp:2228-2278`.
pub struct LieDipoleKernel<'a> {
    pub eps2: f64,
    pub q_pow: f64,
    pub t_i: Vec3<f64>,
    pub i: usize,
    pub cid_i: usize,
    pub mc: usize,
    pub skip_eff: usize,
    pub comp_id: &'a [usize],
}

impl LieDipoleKernel<'_> {
    #[inline]
    fn eval_sample(&self, pj: Vec3<f64>, wj: f64, x_i: Vec3<f64>) -> LieDipoleAcc {
        if wj <= 1e-12 {
            return LieDipoleAcc::ZERO;
        }
        let r = pj - x_i;
        let s = r.norm_sq() + self.eps2;
        let r_perp = r - self.t_i * r.dot(self.t_i);
        let c = r_perp * (2.0 / s);
        let k = c.norm();
        let w = wj * if self.q_pow > 0.0 {
            (k + 1e-12).powf(self.q_pow)
        } else {
            1.0
        };
        let mut m_c = [[0.0; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                m_c[row][col] = w * c[row] * c[col];
            }
        }
        LieDipoleAcc {
            d_sum: c * w,
            m_c,
            w_sum: w,
            k_abs_sum: w * k,
        }
    }
}

impl TreecodeKernel<(f64, Vec3<f64>), ComMoment<f64>> for LieDipoleKernel<'_> {
    type Query = Vec3<f64>;
    type Acc = LieDipoleAcc;

    #[inline]
    fn zero(&self) -> Self::Acc {
        LieDipoleAcc::ZERO
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        let mut m_c = a.m_c;
        for row in 0..3 {
            for col in 0..3 {
                m_c[row][col] += b.m_c[row][col];
            }
        }
        LieDipoleAcc {
            d_sum: a.d_sum + b.d_sum,
            m_c,
            w_sum: a.w_sum + b.w_sum,
            k_abs_sum: a.k_abs_sum + b.k_abs_sum,
        }
    }

    #[inline]
    fn eval_leaf(&self, leaf: &(f64, Vec3<f64>), orig_idx: usize, x_i: &Vec3<f64>) -> Self::Acc {
        if self.comp_id[orig_idx] == self.cid_i {
            let diff = orig_idx.abs_diff(self.i);
            if diff.min(self.mc - diff) <= self.skip_eff {
                return LieDipoleAcc::ZERO;
            }
        }
        self.eval_sample(leaf.1, leaf.0, *x_i)
    }

    #[inline]
    fn eval_far(&self, moment: &ComMoment<f64>, x_i: &Vec3<f64>) -> Self::Acc {
        if moment.mass <= 1e-12 {
            return LieDipoleAcc::ZERO;
        }
        self.eval_sample(moment.com(), moment.mass, *x_i)
    }
}

/// Screened biharmonic 2nd-order quadrupole kernel `(f, ∇f)` shared by `DupinField` and
/// `DualBundleField` (`BiharmonicScalarField`).
#[derive(Clone, Copy, Debug)]
pub struct BiharmonicQuadrupoleKernel {
    pub eps2: f64,
    pub tau_eff: f64,
}

impl BiharmonicQuadrupoleKernel {
    #[inline]
    fn bih_a1_a2_a3(rho: f64, tau_eff: f64) -> (f64, f64, f64, f64) {
        let inv_r = 1.0 / rho;
        if tau_eff <= 1e-5 {
            let inv_r3 = inv_r * inv_r * inv_r;
            let inv_r5 = inv_r3 * inv_r * inv_r;
            return (-rho, -inv_r, inv_r3, -3.0 * inv_r5);
        }
        let (g0, g1, g2) = eval_screened_bih_kernel(rho, tau_eff);
        let a1 = g1 * inv_r;
        let a2 = (g2 - a1) * inv_r * inv_r;
        let h = 1e-5 * rho;
        let a2_at = |rr: f64| -> f64 {
            let ir = 1.0 / rr;
            let (_, k1, k2) = eval_screened_bih_kernel(rr, tau_eff);
            let aa1 = k1 * ir;
            (k2 - aa1) * ir * ir
        };
        let a3 = (a2_at(rho + h) - a2_at(rho - h)) / (2.0 * h) * inv_r;
        (g0, a1, a2, a3)
    }
}

impl TreecodeKernel<BihLeaf, BihMoment> for BiharmonicQuadrupoleKernel {
    type Query = Vec3<f64>;
    type Acc = (f64, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (0.0, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1)
    }

    #[inline]
    fn eval_leaf(&self, l: &BihLeaf, _orig_idx: usize, x: &Vec3<f64>) -> Self::Acc {
        let d = *x - l.pos;
        let rho = (d.norm_sq() + self.eps2).sqrt();
        let (g0, g1, _) = eval_screened_bih_kernel(rho, self.tau_eff);
        (l.c * g0, d * (l.c * g1 / rho))
    }

    #[inline]
    fn eval_far(&self, m: &BihMoment, x: &Vec3<f64>) -> Self::Acc {
        if m.count <= 0.0 {
            return (0.0, Vec3::ZERO);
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
        let (g0, a1, a2, a3) = Self::bih_a1_a2_a3(rho, self.tau_eff);

        let val = s0 * g0 - a1 * r_s1 + 0.5 * (a1 * tr_d + a2 * r_q_r);
        let gval =
            r * (s0 * a1 + 0.5 * (a2 * tr_d + a3 * r_q_r) - a2 * r_s1) - s1 * a1 + q_r * a2;
        (val, gval)
    }
}

/// Accumulator for [`ShepardQuadricKernel`].
#[derive(Clone, Copy, Debug)]
pub struct ShepardQuadricAcc {
    pub w0: f64,
    pub w1: Vec3<f64>,
    pub a0: [f64; 21],
    pub a1: [[f64; 21]; 3],
}

impl ShepardQuadricAcc {
    pub const ZERO: Self = Self {
        w0: 0.0,
        w1: Vec3::ZERO,
        a0: [0.0; 21],
        a1: [[0.0; 21]; 3],
    };
}

/// Direct `1 / r^p` Shepard blend kernel over Lie-sphere foot quadrics `H_sigma`.
#[derive(Clone, Copy, Debug)]
pub struct ShepardQuadricKernel {
    pub shepard_p: f64,
}

impl ShepardQuadricKernel {
    #[inline]
    fn eval_term(
        &self,
        x: Vec3<f64>,
        pos: Vec3<f64>,
        w_seg: f64,
        eps2: f64,
        wh21: &[f64; 21],
    ) -> ShepardQuadricAcc {
        let d = x - pos;
        let s = d.norm_sq() + eps2;
        let inv_s = 1.0 / s;
        let k0 = s.powf(-0.5 * self.shepard_p);
        let gk0 = d * (-self.shepard_p * k0 * inv_s);
        let mut a0 = [0.0; 21];
        let mut a1 = [[0.0; 21]; 3];
        for k in 0..21 {
            let v = wh21[k];
            a0[k] = k0 * v;
            a1[0][k] = gk0[0] * v;
            a1[1][k] = gk0[1] * v;
            a1[2][k] = gk0[2] * v;
        }
        ShepardQuadricAcc {
            w0: w_seg * k0,
            w1: gk0 * w_seg,
            a0,
            a1,
        }
    }
}

impl TreecodeKernel<QuadricLeaf, QuadricMoment> for ShepardQuadricKernel {
    type Query = Vec3<f64>;
    type Acc = ShepardQuadricAcc;

    #[inline]
    fn zero(&self) -> Self::Acc {
        ShepardQuadricAcc::ZERO
    }

    #[inline]
    fn combine(&self, mut a: Self::Acc, b: Self::Acc) -> Self::Acc {
        a.w0 += b.w0;
        a.w1 += b.w1;
        for k in 0..21 {
            a.a0[k] += b.a0[k];
            a.a1[0][k] += b.a1[0][k];
            a.a1[1][k] += b.a1[1][k];
            a.a1[2][k] += b.a1[2][k];
        }
        a
    }

    #[inline]
    fn eval_leaf(&self, l: &QuadricLeaf, _orig_idx: usize, x: &Vec3<f64>) -> Self::Acc {
        let mut wh = [0.0; 21];
        for k in 0..21 {
            wh[k] = l.w_seg * l.h21[k];
        }
        self.eval_term(*x, l.pos, l.w_seg, l.eps2, &wh)
    }

    #[inline]
    fn eval_far(&self, m: &QuadricMoment, x: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return ShepardQuadricAcc::ZERO;
        }
        let inv_mw = 1.0 / m.w_sum;
        self.eval_term(*x, m.w_pos * inv_mw, m.w_sum, m.w_eps2 * inv_mw, &m.wh21)
    }
}

/// Closed Plücker line-congruence web kernel `(+Φ_Pl(q), +∇Φ_Pl(q))`.
#[derive(Clone, Copy, Debug)]
pub struct PluckerWebKernel {
    pub core_a2: f64,
}

impl TreecodeKernel<FrameLeaf, FrameMoment> for PluckerWebKernel {
    type Query = Vec3<f64>;
    type Acc = (f64, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (0.0, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1)
    }

    #[inline]
    fn eval_leaf(&self, l: &FrameLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let d = *q - l.pos;
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let inv_s2 = inv_s * inv_s;
        let d_perp = d - l.t * d.dot(l.t);
        let n_perp = d_perp.norm_sq();
        let phi = l.w * n_perp * inv_s2;
        let grad = (d_perp - d * (2.0 * n_perp * inv_s)) * (2.0 * l.w * inv_s2);
        (phi, grad)
    }

    #[inline]
    fn eval_far(&self, m: &FrameMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return (0.0, Vec3::ZERO);
        }
        let d = *q - m.com();
        let d2 = d.norm_sq();
        let s = d2 + self.core_a2;
        let inv_s = 1.0 / s;
        let inv_s2 = inv_s * inv_s;
        let tt_d = mat3_vec(&m.tt_sum, d);
        let num = (m.w_sum * d2 - d.dot(tt_d)).max(0.0);
        let g_num = (d * m.w_sum - tt_d) * 2.0;
        let phi = num * inv_s2;
        let grad = g_num * inv_s2 - d * (4.0 * num * inv_s2 * inv_s);
        (phi, grad)
    }
}

/// Hyperbolic ruled Plücker saddle kernel accumulating `(w_sum, dw_sum, n_sum, dn_sum)`.
#[derive(Clone, Copy, Debug)]
pub struct PluckerSaddleKernel {
    pub core_a2: f64,
    pub shepard_p: f64,
}

impl TreecodeKernel<FrameLeaf, FrameMoment> for PluckerSaddleKernel {
    type Query = Vec3<f64>;
    type Acc = (f64, Vec3<f64>, f64, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (0.0, Vec3::ZERO, 0.0, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    }

    #[inline]
    fn eval_leaf(&self, l: &FrameLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let d = *q - l.pos;
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let wj = l.w * s.powf(-0.5 * self.shepard_p);
        let dwj = d * (-self.shepard_p * wj * inv_s);
        let an = l.n.dot(d);
        let ab = l.b.dot(d);
        let qj = 2.0 * an * ab * inv_s;
        let dqj = (l.n * ab + l.b * an - d * qj) * (2.0 * inv_s);
        (wj, dwj, wj * qj, dwj * qj + dqj * wj)
    }

    #[inline]
    fn eval_far(&self, m: &FrameMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        let d = *q - m.com();
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let k0 = s.powf(-0.5 * self.shepard_p);
        let wj = m.w_sum * k0;
        let dwj = d * (-self.shepard_p * wj * inv_s);
        let nb_d = mat3_vec(&m.nb_sym_sum, d);
        let q_node = d.dot(nb_d) * inv_s;
        let dq_node = (nb_d - d * q_node) * (2.0 * inv_s);
        (
            wj,
            dwj,
            k0 * q_node,
            d * (-self.shepard_p * k0 * inv_s * q_node) + dq_node * k0,
        )
    }
}

/// Plücker Gram incoherence kernel accumulating `(w_sum, n_sum, b_sum)`.
#[derive(Clone, Copy, Debug)]
pub struct PluckerIncoherenceKernel {
    pub core_a2: f64,
    pub shepard_p: f64,
}

impl TreecodeKernel<FrameLeaf, FrameMoment> for PluckerIncoherenceKernel {
    type Query = Vec3<f64>;
    type Acc = (f64, Vec3<f64>, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (0.0, Vec3::ZERO, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2)
    }

    #[inline]
    fn eval_leaf(&self, l: &FrameLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let d = *q - l.pos;
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let wj = l.w * s.powf(-0.5 * self.shepard_p);
        let n_tilde = l.n - d * (2.0 * l.n.dot(d) * inv_s);
        let b_tilde = l.b - d * (2.0 * l.b.dot(d) * inv_s);
        (wj, n_tilde * wj, b_tilde * wj)
    }

    #[inline]
    fn eval_far(&self, m: &FrameMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        let d = *q - m.com();
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let k0 = s.powf(-0.5 * self.shepard_p);
        (
            m.w_sum * k0,
            (m.n_sum - d * (2.0 * m.n_sum.dot(d) * inv_s)) * k0,
            (m.b_sum - d * (2.0 * m.b_sum.dot(d) * inv_s)) * k0,
        )
    }
}

/// Möbius-reflected proper `SO(3)` frame-mean kernel accumulating `(w_sum, t_sum, n_sum, b_sum)`.
#[derive(Clone, Copy, Debug)]
pub struct MobiusFrameMeanKernel {
    pub core_a2: f64,
    pub shepard_p: f64,
}

impl TreecodeKernel<FrameLeaf, FrameMoment> for MobiusFrameMeanKernel {
    type Query = Vec3<f64>;
    type Acc = (f64, Vec3<f64>, Vec3<f64>, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    }

    #[inline]
    fn eval_leaf(&self, l: &FrameLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let d = *q - l.pos;
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let wj = l.w * s.powf(-0.5 * self.shepard_p);
        (
            wj,
            reflect_axis(l.t, d, inv_s, -1.0) * wj,
            reflect_axis(l.n, d, inv_s, 1.0) * wj,
            reflect_axis(l.b, d, inv_s, 1.0) * wj,
        )
    }

    #[inline]
    fn eval_far(&self, m: &FrameMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        let d = *q - m.com();
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let k0 = s.powf(-0.5 * self.shepard_p);
        (
            m.w_sum * k0,
            reflect_axis(m.t_sum, d, inv_s, -1.0) * k0,
            reflect_axis(m.n_sum, d, inv_s, 1.0) * k0,
            reflect_axis(m.b_sum, d, inv_s, 1.0) * k0,
        )
    }
}

/// Second-pass Möbius frame-cocycle defect gradient kernel accumulating `(dw_sum, g_coh_acc)`.
#[derive(Clone, Copy, Debug)]
pub struct MobiusFrameGradKernel {
    pub core_a2: f64,
    pub shepard_p: f64,
    pub t_bar: Vec3<f64>,
    pub n_bar: Vec3<f64>,
    pub b_bar: Vec3<f64>,
}

impl TreecodeKernel<FrameLeaf, FrameMoment> for MobiusFrameGradKernel {
    type Query = Vec3<f64>;
    type Acc = (Vec3<f64>, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (Vec3::ZERO, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1)
    }

    #[inline]
    fn eval_leaf(&self, l: &FrameLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let d = *q - l.pos;
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let wj = l.w * s.powf(-0.5 * self.shepard_p);
        let dwj = d * (-self.shepard_p * wj * inv_s);

        let tt = reflect_axis(l.t, d, inv_s, -1.0);
        let nt = reflect_axis(l.n, d, inv_s, 1.0);
        let bt = reflect_axis(l.b, d, inv_s, 1.0);
        let scalar_w = self.t_bar.dot(tt - self.t_bar)
            + self.n_bar.dot(nt - self.n_bar)
            + self.b_bar.dot(bt - self.b_bar);
        let vec_refl = grad_dot_reflect(self.t_bar, l.t, d, inv_s, -1.0)
            + grad_dot_reflect(self.n_bar, l.n, d, inv_s, 1.0)
            + grad_dot_reflect(self.b_bar, l.b, d, inv_s, 1.0);
        (dwj, dwj * scalar_w + vec_refl * wj)
    }

    #[inline]
    fn eval_far(&self, m: &FrameMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        let d = *q - m.com();
        let s = d.norm_sq() + self.core_a2;
        let inv_s = 1.0 / s;
        let k0 = s.powf(-0.5 * self.shepard_p);
        let wj = m.w_sum * k0;
        let dwj = d * (-self.shepard_p * wj * inv_s);

        let tt = reflect_axis(m.t_sum, d, inv_s, -1.0);
        let nt = reflect_axis(m.n_sum, d, inv_s, 1.0);
        let bt = reflect_axis(m.b_sum, d, inv_s, 1.0);
        let scalar_w = self.t_bar.dot(tt - self.t_bar * m.w_sum)
            + self.n_bar.dot(nt - self.n_bar * m.w_sum)
            + self.b_bar.dot(bt - self.b_bar * m.w_sum);
        let vec_refl = grad_dot_reflect(self.t_bar, m.t_sum, d, inv_s, -1.0)
            + grad_dot_reflect(self.n_bar, m.n_sum, d, inv_s, 1.0)
            + grad_dot_reflect(self.b_bar, m.b_sum, d, inv_s, 1.0);
        (
            dwj,
            d * (-self.shepard_p * k0 * inv_s * scalar_w) + vec_refl * k0,
        )
    }
}

/// First-pass intrinsic Möbius quaternion sheet kernel (`(w_sum, a_sum, d_sum)`) using the
/// `C^∞` mollified Householder reflection.
#[derive(Clone, Copy, Debug)]
pub struct MobiusSheetPass1Kernel {
    pub core_a2: f64,
    pub shepard_p: f64,
    pub dir: [f64; 3],
}

impl MobiusSheetPass1Kernel {
    #[inline]
    pub fn new(core_a2: f64, shepard_p: f64, local_dir: [f64; 3]) -> Self {
        Self {
            core_a2,
            shepard_p,
            dir: normalize_dir3(local_dir),
        }
    }
}

impl TreecodeKernel<FrameLeaf, FrameMoment> for MobiusSheetPass1Kernel {
    type Query = Vec3<f64>;
    type Acc = (f64, Vec3<f64>, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (0.0, Vec3::ZERO, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2)
    }

    #[inline]
    fn eval_leaf(&self, l: &FrameLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let [vt, vn, vb] = self.dir;
        let uj = l.t * (-vt) + l.n * vn + l.b * vb;
        let d = *q - l.pos;
        let d2 = d.norm_sq();
        let s = d2 + self.core_a2;
        let inv_s = 1.0 / s;
        let wj = l.w * s.powf(-0.5 * self.shepard_p);
        (wj, reflect_mol(uj, d, d2, inv_s) * wj, d * (wj * inv_s))
    }

    #[inline]
    fn eval_far(&self, m: &FrameMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        let [vt, vn, vb] = self.dir;
        let u_node = m.t_sum * (-vt) + m.n_sum * vn + m.b_sum * vb;
        let d = *q - m.com();
        let d2 = d.norm_sq();
        let s = d2 + self.core_a2;
        let inv_s = 1.0 / s;
        let k0 = s.powf(-0.5 * self.shepard_p);
        (
            m.w_sum * k0,
            reflect_mol(u_node, d, d2, inv_s) * k0,
            d * (m.w_sum * k0 * inv_s),
        )
    }
}

/// Second-pass intrinsic Möbius quaternion sheet gradient kernel
/// `(dw_sum, grad_a_dot_dbar, grad_d_dot_vbar)`.
#[derive(Clone, Copy, Debug)]
pub struct MobiusSheetPass2Kernel {
    pub core_a2: f64,
    pub shepard_p: f64,
    pub dir: [f64; 3],
    pub v_bar: Vec3<f64>,
    pub d_bar: Vec3<f64>,
}

impl TreecodeKernel<FrameLeaf, FrameMoment> for MobiusSheetPass2Kernel {
    type Query = Vec3<f64>;
    type Acc = (Vec3<f64>, Vec3<f64>, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2)
    }

    #[inline]
    fn eval_leaf(&self, l: &FrameLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let [vt, vn, vb] = self.dir;
        let uj = l.t * (-vt) + l.n * vn + l.b * vb;
        let d = *q - l.pos;
        let d2 = d.norm_sq();
        let s = d2 + self.core_a2;
        let inv_s = 1.0 / s;
        let wj = l.w * s.powf(-0.5 * self.shepard_p);
        let dwj = d * (-self.shepard_p * wj * inv_s);
        let vt_j = reflect_mol(uj, d, d2, inv_s);
        let grad_a = dwj * vt_j.dot(self.d_bar)
            + grad_dot_reflect_mol(self.d_bar, uj, d, inv_s, self.core_a2) * wj;
        let dv = d.dot(self.v_bar) * inv_s;
        let grad_d = dwj * dv + (self.v_bar - d * (2.0 * dv)) * (wj * inv_s);
        (dwj, grad_a, grad_d)
    }

    #[inline]
    fn eval_far(&self, m: &FrameMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        let [vt, vn, vb] = self.dir;
        let u_node = m.t_sum * (-vt) + m.n_sum * vn + m.b_sum * vb;
        let d = *q - m.com();
        let d2 = d.norm_sq();
        let s = d2 + self.core_a2;
        let inv_s = 1.0 / s;
        let k0 = s.powf(-0.5 * self.shepard_p);
        let dk0 = d * (-self.shepard_p * k0 * inv_s);
        let wj = m.w_sum * k0;
        let dwj = dk0 * m.w_sum;
        let vt_node = reflect_mol(u_node, d, d2, inv_s);
        let grad_a = dk0 * vt_node.dot(self.d_bar)
            + grad_dot_reflect_mol(self.d_bar, u_node, d, inv_s, self.core_a2) * k0;
        let dv = d.dot(self.v_bar) * inv_s;
        let grad_d = dwj * dv + (self.v_bar - d * (2.0 * dv)) * (wj * inv_s);
        (dwj, grad_a, grad_d)
    }
}

/// Combined harmonic envelope `Φ(q)` and Biot–Savart `B(q)` kernel over [`FilamentQuadOp`].
#[derive(Clone, Copy, Debug)]
pub struct MagneticPhiBKernel {
    pub core_a2: f64,
}

impl TreecodeKernel<FilamentQuadLeaf, FilamentQuadMoment> for MagneticPhiBKernel {
    type Query = Vec3<f64>;
    type Acc = (f64, Vec3<f64>);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (0.0, Vec3::ZERO)
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        (a.0 + b.0, a.1 + b.1)
    }

    #[inline]
    fn eval_leaf(&self, l: &FilamentQuadLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let inv_4pi = 1.0 / (4.0 * PI);
        let r = *q - l.pos;
        let s = r.norm_sq() + self.core_a2;
        let inv_s12 = 1.0 / s.sqrt();
        let inv_s32 = inv_s12 / s;
        (l.w * inv_s12, l.t.cross(r) * (inv_4pi * inv_s32 * l.w))
    }

    #[inline]
    fn eval_far(&self, m: &FilamentQuadMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        let inv_4pi = 1.0 / (4.0 * PI);
        let r = *q - m.com();
        let s = r.norm_sq() + self.core_a2;
        let inv_s12 = 1.0 / s.sqrt();
        let inv_s32 = inv_s12 / s;
        (m.w_sum * inv_s12, m.wt_sum.cross(r) * (inv_4pi * inv_s32))
    }
}

/// Analytic gradient kernel `∇(-Φ)(q)` over [`FilamentQuadOp`].
#[derive(Clone, Copy, Debug)]
pub struct MagneticNegPhiGradKernel {
    pub core_a2: f64,
}

impl TreecodeKernel<FilamentQuadLeaf, FilamentQuadMoment> for MagneticNegPhiGradKernel {
    type Query = Vec3<f64>;
    type Acc = Vec3<f64>;

    #[inline]
    fn zero(&self) -> Self::Acc {
        Vec3::ZERO
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        a + b
    }

    #[inline]
    fn eval_leaf(&self, l: &FilamentQuadLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        let r = *q - l.pos;
        let s = r.norm_sq() + self.core_a2;
        r * (l.w / (s * s.sqrt()))
    }

    #[inline]
    fn eval_far(&self, m: &FilamentQuadMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return Vec3::ZERO;
        }
        let r = *q - m.com();
        let s = r.norm_sq() + self.core_a2;
        r * (m.w_sum / (s * s.sqrt()))
    }
}

/// Biot–Savart field and spatial Jacobian `(B, J_B)` kernel over [`FilamentQuadOp`].
#[derive(Clone, Copy, Debug)]
pub struct MagneticBJacKernel {
    pub core_a: f64,
}

impl TreecodeKernel<FilamentQuadLeaf, FilamentQuadMoment> for MagneticBJacKernel {
    type Query = Vec3<f64>;
    type Acc = (Vec3<f64>, [[f64; 3]; 3]);

    #[inline]
    fn zero(&self) -> Self::Acc {
        (Vec3::ZERO, [[0.0; 3]; 3])
    }

    #[inline]
    fn combine(&self, mut a: Self::Acc, b: Self::Acc) -> Self::Acc {
        a.0 += b.0;
        for r in 0..3 {
            for c in 0..3 {
                a.1[r][c] += b.1[r][c];
            }
        }
        a
    }

    #[inline]
    fn eval_leaf(&self, l: &FilamentQuadLeaf, _orig_idx: usize, q: &Vec3<f64>) -> Self::Acc {
        biot_savart_pair_with_jacobian(*q, l.pos, l.t * l.w, self.core_a)
    }

    #[inline]
    fn eval_far(&self, m: &FilamentQuadMoment, q: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return self.zero();
        }
        biot_savart_pair_with_jacobian(*q, m.com(), m.wt_sum, self.core_a)
    }
}

/// Normalized-space Biot–Savart gradient kernel `∇θ(u)` used by `ClebschHopfField`.
#[derive(Clone, Copy, Debug)]
pub struct ClebschThetaGradKernel {
    pub core_a2: f64,
}

impl TreecodeKernel<FilamentQuadLeaf, FilamentQuadMoment> for ClebschThetaGradKernel {
    type Query = Vec3<f64>;
    type Acc = Vec3<f64>;

    #[inline]
    fn zero(&self) -> Self::Acc {
        Vec3::ZERO
    }

    #[inline]
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc {
        a + b
    }

    #[inline]
    fn eval_leaf(&self, l: &FilamentQuadLeaf, _orig_idx: usize, u: &Vec3<f64>) -> Self::Acc {
        let r = *u - l.pos;
        let s = r.norm_sq() + self.core_a2;
        l.t.cross(r) * (0.5 * l.w / (s * s.sqrt()))
    }

    #[inline]
    fn eval_far(&self, m: &FilamentQuadMoment, u: &Vec3<f64>) -> Self::Acc {
        if m.w_sum <= 1e-30 {
            return Vec3::ZERO;
        }
        let r = *u - m.com();
        let s = r.norm_sq() + self.core_a2;
        m.wt_sum.cross(r) * (0.5 / (s * s.sqrt()))
    }
}
