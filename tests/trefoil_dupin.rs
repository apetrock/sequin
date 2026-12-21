use std::f64::consts::PI;

use arp::Vec3;
use calder::hss::dense::LuFactor;
use calder::hss::DenseMat;
use gabo::KnotCurve;
use lipchitz::{
    extract_branch_cut_surface, extract_isosurface, BranchCutConfig, ClusterMethod, ExtractConfig,
    ScalarField3D,
};

struct SeqMesh {
    positions: Vec<Vec3<f64>>,
    indices: Vec<[usize; 3]>,
}

impl From<lipchitz::IsoMesh> for SeqMesh {
    fn from(m: lipchitz::IsoMesh) -> Self {
        Self {
            positions: m.positions.into_iter().map(Vec3).collect(),
            indices: m.indices,
        }
    }
}

fn extract_iso<F: ScalarField3D>(field: &F, seeds: &[Vec3<f64>], cfg: &ExtractConfig) -> SeqMesh {
    let raw: Vec<[f64; 3]> = seeds.iter().map(|p| p.0).collect();
    extract_isosurface(field, &raw, cfg).into()
}

fn extract_branch<F: Fn(Vec3<f64>) -> (f64, f64)>(
    eval_sin_cos: F,
    boundary_loops: &[&[Vec3<f64>]],
    cfg: &BranchCutConfig,
) -> SeqMesh {
    let raw_loops: Vec<Vec<[f64; 3]>> = boundary_loops
        .iter()
        .map(|lp| lp.iter().map(|p| p.0).collect())
        .collect();
    let refs: Vec<&[[f64; 3]]> = raw_loops.iter().map(|lp| lp.as_slice()).collect();
    extract_branch_cut_surface(|p| eval_sin_cos(Vec3(p)), &refs, cfg).into()
}
use sequin::{
    build_local_fit, eval_screened_bih_kernel, solve_cyclic_tridiag3, BiharmonicScalarField,
    ClebschHopfConfig, ClebschHopfField, DualBundleConfig, DualBundleField, DupinField,
    DupinFieldConfig, DupinFieldMode, FarfieldShape, LocalFitConfig, MagneticEnvelopeConfig,
    MagneticEnvelopeField, MobiusCocycleConfig, MobiusCocycleField, PluckerField,
    PluckerFieldConfig, RectifyingClosure, SeifertField, SeifertFieldConfig,
};

struct DupinAdapter<'a>(&'a DupinField);

impl ScalarField3D for DupinAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_f(Vec3(p))
    }

    fn eval_batch(&self, pts: &[[f64; 3]]) -> Vec<f64> {
        let v: Vec<Vec3<f64>> = pts.iter().map(|&p| Vec3(p)).collect();
        self.0.eval_f_batch(&v)
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_grad_f(Vec3(p)).0)
    }

    fn eval_val_grad_batch(&self, pts: &[[f64; 3]]) -> Option<(Vec<f64>, Vec<[f64; 3]>)> {
        let v: Vec<Vec3<f64>> = pts.iter().map(|&p| Vec3(p)).collect();
        let (vals, grads) = self.0.eval_val_grad_batch(&v);
        Some((vals, grads.into_iter().map(|g| g.0).collect()))
    }
}

struct MagneticAdapter<'a>(&'a MagneticEnvelopeField);

impl ScalarField3D for MagneticAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_neg_phi(Vec3(p))
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_neg_phi_grad(Vec3(p)).0)
    }
}

struct BmagAdapter<'a>(&'a MagneticEnvelopeField);

impl ScalarField3D for BmagAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_neg_bmag(Vec3(p))
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_neg_bmag_grad(Vec3(p)).0)
    }
}

struct ClebschAdapter<'a>(&'a ClebschHopfField);

impl ScalarField3D for ClebschAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_rho_and_grad(Vec3(p)).0
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_rho_and_grad(Vec3(p)).1.0)
    }
}

struct BihAdapter<'a>(&'a BiharmonicScalarField);

impl ScalarField3D for BihAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_f(Vec3(p))
    }

    fn eval_batch(&self, pts: &[[f64; 3]]) -> Vec<f64> {
        let v: Vec<Vec3<f64>> = pts.iter().map(|&p| Vec3(p)).collect();
        self.0.eval_f_batch(&v)
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_grad_f(Vec3(p)).0)
    }

    fn eval_val_grad_batch(&self, pts: &[[f64; 3]]) -> Option<(Vec<f64>, Vec<[f64; 3]>)> {
        let v: Vec<Vec3<f64>> = pts.iter().map(|&p| Vec3(p)).collect();
        let (vals, grads) = self.0.eval_val_grad_batch(&v);
        Some((vals, grads.into_iter().map(|g| g.0).collect()))
    }
}

struct PluckerWebAdapter<'a>(&'a PluckerField);

impl ScalarField3D for PluckerWebAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_neg_web_and_grad(Vec3(p)).0
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_neg_web_and_grad(Vec3(p)).1.0)
    }
}

struct PluckerSaddleAdapter<'a>(&'a PluckerField);

impl ScalarField3D for PluckerSaddleAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_saddle_and_grad(Vec3(p)).0
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_saddle_and_grad(Vec3(p)).1.0)
    }
}

struct CocycleMedialAdapter<'a>(&'a MobiusCocycleField);

impl ScalarField3D for CocycleMedialAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_neg_medial_and_grad(Vec3(p)).0
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_neg_medial_and_grad(Vec3(p)).1.0)
    }
}

struct CocycleDefectAdapter<'a>(&'a MobiusCocycleField);

impl ScalarField3D for CocycleDefectAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_defect_and_grad(Vec3(p)).0
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_defect_and_grad(Vec3(p)).1.0)
    }
}

#[test]
fn screened_biharmonic_kernel_derivatives_match_fd() {
    let h = 1e-6;
    for tau in [0.0, 0.005, 1.5] {
        for rho in [0.3, 0.9, 2.1] {
            let (g0, g1, g2) = eval_screened_bih_kernel(rho, tau);
            let (gp, g1p, _) = eval_screened_bih_kernel(rho + h, tau);
            let (gm, g1m, _) = eval_screened_bih_kernel(rho - h, tau);
            let fd1 = (gp - gm) / (2.0 * h);
            let fd2 = (g1p - g1m) / (2.0 * h);
            assert!(g0.is_finite());
            assert!(
                (g1 - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
                "tau={tau} rho={rho}: g1={g1} fd1={fd1}"
            );
            assert!(
                (g2 - fd2).abs() < 1e-5 * (1.0 + fd2.abs()),
                "tau={tau} rho={rho}: g2={g2} fd2={fd2}"
            );
        }
    }
}

#[test]
fn cyclic_tridiag3_matches_dense_lu() {
    let m = 24usize;
    let mut d_base = Vec::with_capacity(m);
    let mut r_edge = Vec::with_capacity(m);
    let mut w_edge = Vec::with_capacity(m);
    let mut rhs = Vec::with_capacity(m);
    for k in 0..m {
        let ang = 0.25 * (k as f64);
        let (ca, sa) = (ang.cos(), ang.sin());
        d_base.push([
            [2.0 + 0.3 * ca, 0.1 * sa, -0.05],
            [0.1 * sa, 1.8 - 0.2 * ca, 0.08],
            [-0.05, 0.08, 2.4 + 0.15 * sa],
        ]);
        let th = 0.18 * (k as f64 + 1.0);
        let (ct, st) = (th.cos(), th.sin());
        r_edge.push([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]]);
        w_edge.push(0.7 + 0.4 * (0.3 * k as f64).sin().abs());
        rhs.push(Vec3::new((k as f64 * 0.4).sin(), (k as f64 * 0.7).cos(), 0.2 * (k as f64 * 0.2).sin()));
    }

    let sol = solve_cyclic_tridiag3(&d_base, &w_edge, &r_edge, &rhs);

    let mut a = DenseMat::zeros(3 * m, 3 * m);
    let mut b = vec![0.0; 3 * m];
    for k in 0..m {
        for r in 0..3 {
            b[3 * k + r] = rhs[k][r];
            for (c, &val) in d_base[k][r].iter().enumerate() {
                a.add_at(3 * k + r, 3 * k + c, val);
            }
            a.add_at(3 * k + r, 3 * k + r, 1e-8);
        }
        let k1 = (k + 1) % m;
        let w = w_edge[k];
        let rm = r_edge[k];
        for r in 0..3 {
            a.add_at(3 * k + r, 3 * k + r, w);
            for c in 0..3 {
                a.add_at(3 * k + r, 3 * k1 + c, -w * rm[r][c]);
                a.add_at(3 * k1 + c, 3 * k + r, -w * rm[r][c]);
                let rtr: f64 = rm.iter().map(|row| row[r] * row[c]).sum();
                a.add_at(3 * k1 + r, 3 * k1 + c, w * rtr);
            }
        }
    }
    let dense_sol = LuFactor::factor(&a).solve(&b);
    let mut max_err = 0.0_f64;
    for k in 0..m {
        for r in 0..3 {
            max_err = max_err.max((sol[k][r] - dense_sol[3 * k + r]).abs());
        }
    }
    assert!(max_err < 1e-11, "max_err={max_err}");
}

fn make_trefoil(n: usize) -> KnotCurve {
    let mut c = KnotCurve::trefoil(n);
    c.reparameterize_equal_arc();
    c.center_and_scale(1.0);
    c
}

#[test]
fn trefoil_dupin_biharmonic_field_and_derivatives() {
    let curve = make_trefoil(64);
    for (label, shape, decoupled) in [
        ("rolling", FarfieldShape::Rolling, false),
        ("mobius", FarfieldShape::MobiusInversion, false),
        ("decoupled", FarfieldShape::Rolling, true),
    ] {
        let mut cfg = DupinFieldConfig::default();
        cfg.probes.farfield_shape = shape;
        cfg.willmore.decoupled_slope = decoupled;
        cfg.bh_eps = 0.0;
        let df = DupinField::build(&curve.verts, None, &cfg);
        assert!(!df.bih_pts.is_empty(), "{label}: empty biharmonic basis");

        let mut max_abs_f = 0.0_f64;
        let mut aligned = 0usize;
        for (i, &p) in curve.verts.iter().enumerate() {
            let (fv, gv) = df.eval_val_grad(p);
            max_abs_f = max_abs_f.max(fv.abs());
            if gv.dot(-df.n_in[i]) > 0.0 {
                aligned += 1;
            }
        }
        assert!(
            max_abs_f < 1e-3,
            "{label}: trefoil pin residual max |f| = {max_abs_f}"
        );
        assert!(
            aligned >= curve.verts.len() * 3 / 4,
            "{label}: only {aligned}/{} normals aligned",
            curve.verts.len()
        );

        // Far-field points should be strictly positive (closed bubbly coverage).
        let ext = df.suggested_extents(0.25);
        for corner in [
            Vec3::new(ext[0], ext[1], ext[2]),
            Vec3::new(ext[3], ext[4], ext[5]),
            Vec3::new(ext[0], ext[4], ext[2]),
        ] {
            assert!(
                df.eval_f(corner) > 0.0,
                "{label}: far corner {corner:?} has f <= 0 ({})",
                df.eval_f(corner)
            );
        }

        // Analytic gradient and Hessian vs central finite differences.
        let q = Vec3::new(0.45, -0.32, 0.27);
        let s = df.eval(q, None);
        let h = 1e-5;
        let mut max_g_err = 0.0_f64;
        let mut max_h_err = 0.0_f64;
        for a in 0..3 {
            let mut qp = q;
            let mut qm = q;
            qp[a] += h;
            qm[a] -= h;
            let gfd = (df.eval_f(qp) - df.eval_f(qm)) / (2.0 * h);
            let scale_g = 1.0 + gfd.abs();
            max_g_err = max_g_err.max((s.grad_f[a] - gfd).abs() / scale_g);
            let hfd = (df.eval_grad_f(qp) - df.eval_grad_f(qm)) * (0.5 / h);
            for r in 0..3 {
                let scale_h = 1.0 + hfd[r].abs();
                max_h_err = max_h_err.max((s.hess_f[r][a] - hfd[r]).abs() / scale_h);
            }
        }
        assert!(max_g_err < 1e-5, "{label}: grad rel err = {max_g_err}");
        assert!(max_h_err < 1e-5, "{label}: hess rel err = {max_h_err}");
    }
}

#[test]
fn trefoil_dupin_and_magnetic_extract_with_lipchitz() {
    let curve = make_trefoil(64);
    let seeds = curve.verts.clone();

    for (label, mode, shape) in [
        ("bih_rolling", DupinFieldMode::DarbouxBiharmonic, FarfieldShape::Rolling),
        ("bih_mobius", DupinFieldMode::DarbouxBiharmonic, FarfieldShape::MobiusInversion),
        ("shepard", DupinFieldMode::DarbouxSheet, FarfieldShape::None),
    ] {
        let mut cfg = DupinFieldConfig {
            mode,
            ..Default::default()
        };
        cfg.probes.farfield_shape = shape;
        let df = DupinField::build(&curve.verts, None, &cfg);
        let extents = df.suggested_extents(0.18);
        let res = 0.11;
        let ecfg = ExtractConfig {
            extents,
            resolution: res,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        };
        let mesh = extract_iso(&DupinAdapter(&df), &seeds, &ecfg);
        assert!(
            mesh.positions.len() > 200 && mesh.indices.len() > 300,
            "{label}: unexpected mesh size v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
        for &p in &mesh.positions {
            assert!(p.0.iter().all(|v| v.is_finite()));
        }
        if mode == DupinFieldMode::DarbouxBiharmonic {
            let mut max_d = 0.0_f64;
            for &kp in &curve.verts {
                let d_min = mesh
                    .positions
                    .iter()
                    .map(|&sp| (sp - kp).norm())
                    .fold(f64::INFINITY, f64::min);
                max_d = max_d.max(d_min);
            }
            assert!(
                max_d < 1.5 * res,
                "{label}: knot curve too far from extracted surface: max_d={max_d}, res={res}"
            );
        }
    }

    // Magnetic envelope isosurface extraction (BH vs exact + lipchitz extract).
    let mcfg = MagneticEnvelopeConfig::default();
    let mf = MagneticEnvelopeField::build(&curve.verts, None, &mcfg);
    let mut exact_cfg = mcfg.clone();
    exact_cfg.bh_eps = 0.0;
    let mf_exact = MagneticEnvelopeField::build(&curve.verts, None, &exact_cfg);
    let (ph_bh, b_bh) = mf.eval_phi_and_b(Vec3::new(0.6, 0.5, 0.4));
    let (ph_ex, b_ex) = mf_exact.eval_phi_and_b(Vec3::new(0.6, 0.5, 0.4));
    assert!(
        (ph_bh - ph_ex).abs() / ph_ex.max(1e-6) < 0.02,
        "magnetic phi BH mismatch: {ph_bh} vs {ph_ex}"
    );
    assert!(
        (b_bh - b_ex).norm() / b_ex.norm().max(1e-6) < 0.05,
        "magnetic B BH mismatch"
    );

    let extents = [-1.9, -1.9, -1.9, 1.9, 1.9, 1.9];
    let (isos, _) = mf.resolve_shell_isos(&extents, 24);
    assert_eq!(isos.len(), 2);
    for (si, &iso) in isos.iter().enumerate() {
        let m_seeds = mf.seed_points_for_iso(iso);
        assert!(!m_seeds.is_empty(), "shell {si}: empty seeds");
        let ecfg = ExtractConfig {
            extents,
            resolution: 0.14,
            isovalue: -iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        };
        let mesh = extract_iso(&MagneticAdapter(&mf), &m_seeds, &ecfg);
        assert!(
            mesh.positions.len() > 200 && mesh.indices.len() > 300,
            "magnetic shell {si}: v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
    }
}

#[test]
fn braid_planar_lightfield_preset_extracts_closed_rolling_dupin() {
    let curve = make_trefoil(64);
    let cfg = DupinFieldConfig::braid_planar_lightfield();
    let df = DupinField::build(&curve.verts, None, &cfg);
    assert!(!df.bih_pts.is_empty());

    let max_abs_f = curve
        .verts
        .iter()
        .map(|&p| df.eval_f(p).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs_f < 0.05,
        "braid_planar_lightfield pin residual too large: max |f| = {max_abs_f}"
    );

    let extents = df.suggested_extents(0.22);
    for corner in [
        Vec3::new(extents[0], extents[1], extents[2]),
        Vec3::new(extents[3], extents[4], extents[5]),
    ] {
        assert!(
            df.eval_f(corner) > 0.0,
            "braid_planar_lightfield far corner {corner:?} has f <= 0 ({})",
            df.eval_f(corner)
        );
    }

    let res = 0.11;
    let mesh = extract_iso(
        &DupinAdapter(&df),
        &curve.verts,
        &ExtractConfig {
            extents,
            resolution: res,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    assert!(mesh.positions.len() > 200 && mesh.indices.len() > 300);

    let max_d = curve
        .verts
        .iter()
        .map(|&kp| {
            mesh.positions
                .iter()
                .map(|&sp| (sp - kp).norm())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_d < 1.5 * res,
        "braid_planar_lightfield curve too far from surface: max_d={max_d}, res={res}"
    );
}

#[test]
fn biot_savart_intensity_grad_and_extract() {
    let curve = make_trefoil(64);
    let mcfg = MagneticEnvelopeConfig {
        bh_eps: 0.0,
        ..Default::default()
    };
    let mf = MagneticEnvelopeField::build(&curve.verts, None, &mcfg);

    let q = Vec3::new(0.45, 0.32, 0.25);
    assert!(mf.eval_antipodal_phase(q).is_finite());
    let g_an = mf.eval_neg_bmag_grad(q);
    let h = 1e-6;
    let mut max_rel = 0.0_f64;
    for a in 0..3 {
        let mut qp = q;
        let mut qm = q;
        qp[a] += h;
        qm[a] -= h;
        let fd = (mf.eval_neg_bmag(qp) - mf.eval_neg_bmag(qm)) / (2.0 * h);
        max_rel = max_rel.max((g_an[a] - fd).abs() / (1.0 + fd.abs()));
    }
    assert!(max_rel < 1e-5, "bmag grad rel err = {max_rel}");

    let extents = [-1.9, -1.9, -1.9, 1.9, 1.9, 1.9];
    let b_iso = mf.resolve_bmag_iso(&extents, 20, 0.92);
    let b_seeds = mf.seed_points_for_bmag(b_iso);
    assert!(!b_seeds.is_empty(), "empty bmag seeds for iso={b_iso}");
    let b_mesh = extract_iso(
        &BmagAdapter(&mf),
        &b_seeds,
        &ExtractConfig {
            extents,
            resolution: 0.12,
            isovalue: -b_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    assert!(
        b_mesh.positions.len() > 200 && b_mesh.indices.len() > 300,
        "bmag mesh too small: v={} f={}",
        b_mesh.positions.len(),
        b_mesh.indices.len()
    );

    let p_iso = mf.resolve_phi_iso(&extents, 20, 0.92);
    let p_seeds = mf.seed_points_for_iso(p_iso);
    assert!(!p_seeds.is_empty(), "empty harmonic seeds");
    let p_mesh = extract_iso(
        &MagneticAdapter(&mf),
        &p_seeds,
        &ExtractConfig {
            extents,
            resolution: 0.12,
            isovalue: -p_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    assert!(
        p_mesh.positions.len() > 200 && p_mesh.indices.len() > 300,
        "harmonic mesh too small: v={} f={}",
        p_mesh.positions.len(),
        p_mesh.indices.len()
    );
}

#[test]
fn clebsch_hopf_grad_and_trefoil_extract() {
    let curve = make_trefoil(64);
    let cf = ClebschHopfField::build(&curve.verts, None, &ClebschHopfConfig::default());

    let q = Vec3::new(0.35, -0.45, 0.22);
    let (_, g_an) = cf.eval_rho_and_grad(q);
    let h = 1e-6;
    let mut max_rel = 0.0_f64;
    for a in 0..3 {
        let mut qp = q;
        let mut qm = q;
        qp[a] += h;
        qm[a] -= h;
        let fd = (cf.eval_rho_and_grad(qp).0 - cf.eval_rho_and_grad(qm).0) / (2.0 * h);
        max_rel = max_rel.max((g_an[a] - fd).abs() / (1.0 + fd.abs()));
    }
    assert!(max_rel < 1e-5, "clebsch grad rel err = {max_rel}");

    let (isos, extents) = cf.resolve_shell_isos();
    assert_eq!(isos.len(), 2);
    for (si, &iso) in isos.iter().enumerate() {
        let seeds = cf.seed_points_for_iso(iso);
        assert!(!seeds.is_empty(), "clebsch shell {si}: empty seeds");
        let mesh = extract_iso(
            &ClebschAdapter(&cf),
            &seeds,
            &ExtractConfig {
                extents,
                resolution: 0.14,
                isovalue: iso,
                cluster_method: ClusterMethod::CurvatureWeighted,
                ..ExtractConfig::default()
            },
        );
        assert!(
            mesh.positions.len() > 200 && mesh.indices.len() > 300,
            "clebsch shell {si}: v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
    }
}

#[test]
fn trefoil_dual_bundle_rectifying_orthogonality_and_extract() {
    let curve = make_trefoil(64);
    let cfg = DualBundleConfig {
        curve_compliance: 0.0,
        bh_eps: 0.0,
        ..Default::default()
    };
    let dual = DualBundleField::build(&curve.verts, None, &cfg);

    let mut max_abs_fb = 0.0_f64;
    let mut aligned = 0usize;
    let mut cos_abs_sum = 0.0_f64;
    for (i, &p) in curve.verts.iter().enumerate() {
        let s = dual.eval_complex(p);
        max_abs_fb = max_abs_fb.max(s.f_b.abs());
        if s.grad_b.dot(-dual.bitangents[i]) > 0.0 {
            aligned += 1;
        }
        cos_abs_sum += s.cos_angle.abs();
    }
    let mean_abs_cos = cos_abs_sum / (curve.verts.len() as f64);
    assert!(max_abs_fb < 1e-3, "rectifying pin max |f_b| = {max_abs_fb}");
    assert!(
        aligned >= curve.verts.len() * 9 / 10,
        "only {aligned}/{} bitangent normals aligned",
        curve.verts.len()
    );
    assert!(
        mean_abs_cos < 0.25,
        "expected orthogonal dual sheets along trefoil, mean |cos| = {mean_abs_cos}"
    );

    // Analytic gradient vs central FD on rectifying field.
    let q = Vec3::new(0.41, -0.29, 0.33);
    let g_an = dual.rectifying_field.eval_grad_f(q);
    let h = 1e-5;
    let mut max_rel = 0.0_f64;
    for a in 0..3 {
        let mut qp = q;
        let mut qm = q;
        qp[a] += h;
        qm[a] -= h;
        let fd = (dual.rectifying_field.eval_f(qp) - dual.rectifying_field.eval_f(qm)) / (2.0 * h);
        max_rel = max_rel.max((g_an[a] - fd).abs() / (1.0 + fd.abs()));
    }
    assert!(max_rel < 1e-5, "rectifying grad rel err = {max_rel}");

    // Poincaré-Steklov trace forces span T_i^⊥ (strictly orthogonal to tangent).
    let forces = dual.trace_forces();
    let torques = dual.dipole_torques();
    assert_eq!(forces.len(), dual.site_indices.len());
    assert_eq!(torques.len(), dual.site_indices.len());
    let mut any_nonzero = false;
    for (s, &i) in dual.site_indices.iter().enumerate() {
        let f = forces[s];
        assert!(f.0.iter().all(|v| v.is_finite()));
        if f.norm() > 1e-12 {
            any_nonzero = true;
        }
        assert!(
            f.dot(dual.tangents[i]).abs() < 1e-10 * (1.0 + f.norm()),
            "trace force not orthogonal to tangent: {}",
            f.dot(dual.tangents[i])
        );
    }
    assert!(any_nonzero, "all trace forces were zero");

    let res = 0.11;
    let mesh = extract_iso(
        &BihAdapter(&dual.rectifying_field),
        &curve.verts,
        &ExtractConfig {
            extents: dual.suggested_extents(0.18),
            resolution: res,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    assert!(
        mesh.positions.len() > 200 && mesh.indices.len() > 300,
        "rectifying mesh too small: v={} f={}",
        mesh.positions.len(),
        mesh.indices.len()
    );
    let max_d = curve
        .verts
        .iter()
        .map(|&kp| {
            mesh.positions
                .iter()
                .map(|&sp| (sp - kp).norm())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_d < 1.5 * res,
        "trefoil too far from rectifying sheet: max_d={max_d}, res={res}"
    );
}

#[test]
fn trefoil_rectifying_closed_rolling_and_mobius_extract() {
    let curve = make_trefoil(64);
    for (tag, closure) in [
        ("rolling", RectifyingClosure::ClosedRolling),
        ("mobius", RectifyingClosure::ClosedMobius),
    ] {
        let cfg = DualBundleConfig {
            rectifying_closure: closure,
            ..Default::default()
        };
        let dual = DualBundleField::build(&curve.verts, None, &cfg);
        let far_pt = Vec3::new(0.0, 0.0, 2.5);
        let (fv, fg) = dual.rectifying_field.eval_val_grad(far_pt);
        assert!(
            fv.is_finite() && fg.0.iter().all(|x| x.is_finite()),
            "{tag}: non-finite far-field eval ({fv}, {fg:?})"
        );
        assert!(
            fv > 0.0,
            "{tag}: expected positive exterior far-field sign at {far_pt:?}, got {fv}"
        );
        let mesh = extract_iso(
            &BihAdapter(&dual.rectifying_field),
            &curve.verts,
            &ExtractConfig {
                extents: dual.suggested_extents(0.18),
                resolution: 0.12,
                isovalue: 0.0,
                cluster_method: ClusterMethod::CurvatureWeighted,
                ..ExtractConfig::default()
            },
        );
        assert!(
            mesh.positions.len() > 200 && mesh.indices.len() > 300,
            "{tag}: closed rectifying mesh too small: v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
    }
}

#[test]
fn trefoil_plucker_web_and_saddle_grad_and_extract() {
    let curve = make_trefoil(64);
    let pf = PluckerField::build(&curve.verts, None, &PluckerFieldConfig::default());

    let q = Vec3::new(0.42, -0.31, 0.24);
    let (_, gw) = pf.eval_neg_web_and_grad(q);
    let (_, gs) = pf.eval_saddle_and_grad(q);
    let h = 1e-6;
    let mut err_w = 0.0_f64;
    let mut err_s = 0.0_f64;
    for a in 0..3 {
        let mut qp = q;
        let mut qm = q;
        qp[a] += h;
        qm[a] -= h;
        let fdw = (pf.eval_neg_web_and_grad(qp).0 - pf.eval_neg_web_and_grad(qm).0) / (2.0 * h);
        let fds = (pf.eval_saddle_and_grad(qp).0 - pf.eval_saddle_and_grad(qm).0) / (2.0 * h);
        err_w = err_w.max((gw[a] - fdw).abs() / (1.0 + fdw.abs()));
        err_s = err_s.max((gs[a] - fds).abs() / (1.0 + fds.abs()));
    }
    assert!(err_w < 1e-5, "plucker web grad rel err = {err_w}");
    assert!(err_s < 1e-5, "plucker saddle grad rel err = {err_s}");

    let inc = pf.eval_gram_incoherence(q);
    assert!(inc.is_finite() && (0.0..=1.0).contains(&inc));

    let extents = pf.suggested_extents(0.30);
    let web_iso = pf.resolve_web_iso(&extents, 22);
    let web_seeds = pf.seed_points_for_web(web_iso);
    assert!(!web_seeds.is_empty(), "empty plucker web seeds");
    let web_mesh = extract_iso(
        &PluckerWebAdapter(&pf),
        &web_seeds,
        &ExtractConfig {
            extents,
            resolution: 0.11,
            isovalue: -web_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    assert!(
        web_mesh.positions.len() > 200 && web_mesh.indices.len() > 300,
        "plucker web mesh too small: v={} f={}",
        web_mesh.positions.len(),
        web_mesh.indices.len()
    );

    let sad_iso = pf.resolve_saddle_iso(&extents, 22);
    for sign in [1.0_f64, -1.0_f64] {
        let seeds = pf.seed_points_for_saddle(sad_iso, sign);
        assert!(!seeds.is_empty(), "empty plucker saddle seeds (sign={sign})");
        let mesh = extract_iso(
            &PluckerSaddleAdapter(&pf),
            &seeds,
            &ExtractConfig {
                extents,
                resolution: 0.12,
                isovalue: sign * sad_iso,
                cluster_method: ClusterMethod::CurvatureWeighted,
                ..ExtractConfig::default()
            },
        );
        assert!(
            mesh.positions.len() > 200 && mesh.indices.len() > 300,
            "plucker saddle (sign={sign}): v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
    }
}

#[test]
fn trefoil_mobius_cocycle_grad_and_extract() {
    let curve = make_trefoil(64);
    let mf = MobiusCocycleField::build(&curve.verts, None, &MobiusCocycleConfig::default());

    let q = Vec3::new(0.41, -0.28, 0.23);
    let (m_q, gm) = mf.eval_defect_and_grad(q);
    let (em_q, gem) = mf.eval_neg_medial_and_grad(q);
    let h = 1e-6;
    let mut err_m = 0.0_f64;
    let mut err_e = 0.0_f64;
    for a in 0..3 {
        let mut qp = q;
        let mut qm = q;
        qp[a] += h;
        qm[a] -= h;
        let fdm = (mf.eval_defect_and_grad(qp).0 - mf.eval_defect_and_grad(qm).0) / (2.0 * h);
        let fde =
            (mf.eval_neg_medial_and_grad(qp).0 - mf.eval_neg_medial_and_grad(qm).0) / (2.0 * h);
        err_m = err_m.max((gm[a] - fdm).abs() / (1.0 + fdm.abs()));
        err_e = err_e.max((gem[a] - fde).abs() / (1.0 + fde.abs()));
    }
    assert!(err_m < 1e-5, "mobius defect grad rel err = {err_m}");
    assert!(err_e < 1e-5, "mobius medial grad rel err = {err_e}");
    assert!(m_q.is_finite() && (0.0..=1.0).contains(&m_q));

    let extents = mf.suggested_extents(0.30);
    let far_val = -mf
        .eval_neg_medial_and_grad(Vec3::new(extents[3] * 2.5, extents[4] * 2.5, extents[5] * 2.5))
        .0;
    let peak_val = (-em_q).max(1e-6);
    assert!(far_val < 0.05 * peak_val, "medial field did not decay: far={far_val}, q={peak_val}");

    let med_iso = mf.resolve_medial_iso(&extents, 22);
    let med_seeds = mf.seed_points_for_medial(med_iso, &extents, 16);
    assert!(!med_seeds.is_empty(), "empty medial seeds");
    let med_mesh = extract_iso(
        &CocycleMedialAdapter(&mf),
        &med_seeds,
        &ExtractConfig {
            extents,
            resolution: 0.11,
            isovalue: -med_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    assert!(
        med_mesh.positions.len() > 200 && med_mesh.indices.len() > 300,
        "cocycle medial mesh too small: v={} f={}",
        med_mesh.positions.len(),
        med_mesh.indices.len()
    );

    let def_iso = 0.65;
    let def_seeds = mf.seed_points_for_defect(def_iso);
    assert!(!def_seeds.is_empty(), "empty defect seeds");
    let def_mesh = extract_iso(
        &CocycleDefectAdapter(&mf),
        &def_seeds,
        &ExtractConfig {
            extents,
            resolution: 0.10,
            isovalue: def_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    assert!(
        def_mesh.positions.len() > 200 && def_mesh.indices.len() > 300,
        "cocycle defect mesh too small: v={} f={}",
        def_mesh.positions.len(),
        def_mesh.indices.len()
    );
}

struct CocycleSheetAdapter<'a>(&'a MobiusCocycleField, [f64; 3]);

impl ScalarField3D for CocycleSheetAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_sheet_and_grad(Vec3(p), self.1).0
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_sheet_and_grad(Vec3(p), self.1).1.0)
    }
}

fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q;
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn mat3_vec(m: [[f64; 3]; 3], v: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )
}

#[test]
fn trefoil_mobius_cocycle_quaternion_sheets_and_s3_cut() {
    let curve = make_trefoil(64);
    let mf = MobiusCocycleField::build(&curve.verts, None, &MobiusCocycleConfig::default());

    let dirs = [
        ("binormal", [0.0, 0.0, 1.0]),
        ("normal", [0.0, 1.0, 0.0]),
        ("twist45", MobiusCocycleField::twist_dir_around_tangent(PI / 4.0)),
        ("tangent", [1.0, 0.0, 0.0]),
    ];
    let samples = [
        Vec3::new(0.41, -0.28, 0.23),
        Vec3::new(-0.33, 0.52, -0.17),
        Vec3::new(0.18, 0.12, 0.61),
    ];

    // 1. Finite-difference gradient check across all 4 directions.
    let h = 1e-6;
    for (tag, dir) in dirs {
        for &q in &samples {
            let (_f, g) = mf.eval_sheet_and_grad(q, dir);
            let mut max_rel = 0.0_f64;
            for a in 0..3 {
                let mut qp = q;
                let mut qm = q;
                qp[a] += h;
                qm[a] -= h;
                let fd = (mf.eval_sheet_and_grad(qp, dir).0 - mf.eval_sheet_and_grad(qm, dir).0)
                    / (2.0 * h);
                max_rel = max_rel.max((g[a] - fd).abs() / (1.0 + fd.abs()));
            }
            assert!(
                max_rel < 1e-4,
                "sheet ({tag}) grad rel err = {max_rel} at {q:?}"
            );
        }
    }

    // 2. Exact SO(3) rotation invariance of F(q) = (M̄(q) v₀) · d̄(q).
    let rot_q = sequin::quat_from_axis_angle([0.3, -0.5, 0.8], 1.13);
    let r_mat = quat_to_mat3(rot_q);
    let rot_verts: Vec<Vec3<f64>> = curve.verts.iter().map(|&p| mat3_vec(r_mat, p)).collect();
    let mf_rot = MobiusCocycleField::build(&rot_verts, None, &MobiusCocycleConfig::default());
    for (tag, dir) in dirs {
        for &q in &samples {
            let f0 = mf.eval_sheet_and_grad(q, dir).0;
            let f1 = mf_rot.eval_sheet_and_grad(mat3_vec(r_mat, q), dir).0;
            assert!(
                (f0 - f1).abs() < 1e-10,
                "sheet ({tag}) broke SO(3) invariance: {f0} vs {f1}"
            );
        }
    }

    // 3. Horn quaternion frame optimality & eigengap range.
    let q_test = Vec3::new(0.41, -0.28, 0.23);
    let (qbar, gap) = mf.eval_quat_frame(q_test);
    let qnorm = (qbar[0] * qbar[0] + qbar[1] * qbar[1] + qbar[2] * qbar[2] + qbar[3] * qbar[3]).sqrt();
    assert!((qnorm - 1.0).abs() < 1e-12, "qbar not unit: {qnorm}");
    assert!((0.0..=1.0).contains(&gap), "eigengap out of range: {gap}");
    let (_w, cols) = mf.eval_frame_mean(q_test);
    let score = |qq: [f64; 4]| -> f64 {
        let rm = quat_to_mat3(qq);
        let mut tr = 0.0;
        for c in 0..3 {
            for r in 0..3 {
                tr += rm[r][c] * cols[c][r];
            }
        }
        tr
    };
    let s_opt = score(qbar);
    let s_id = score([0.0, 0.0, 0.0, 1.0]);
    assert!(s_opt + 1e-10 >= s_id, "Horn optimum {s_opt} < identity {s_id}");

    // 4. S³ branch-cut equator pair unit norm + extraction.
    let (s2, c2) = mf.eval_s3_equator_sin_cos(q_test, [0.0, 0.0, 0.0, 1.0], Vec3::new(0.0, 0.0, 1.0));
    assert!((s2 * s2 + c2 * c2 - 1.0).abs() < 1e-12);
    let extents = mf.suggested_extents(0.30);
    let s3_mesh = extract_branch(
        |p| mf.eval_s3_equator_sin_cos(p, [0.0, 0.0, 0.0, 1.0], Vec3::new(0.0, 0.0, 1.0)),
        &[],
        &BranchCutConfig {
            extents,
            grid_res: 28,
            ..BranchCutConfig::default()
        },
    );
    assert!(
        !s3_mesh.indices.is_empty(),
        "cocycle S3 branch-cut surface is empty"
    );

    // 5. Extract all 4 intrinsic quaternion sheets.
    for (tag, dir) in dirs {
        let seeds = mf.seed_points_for_sheet(dir, &extents, 16);
        assert!(!seeds.is_empty(), "empty seeds for sheet {tag}");
        let mesh = extract_iso(
            &CocycleSheetAdapter(&mf, dir),
            &seeds,
            &ExtractConfig {
                extents,
                resolution: 0.14,
                isovalue: 0.0,
                cluster_method: ClusterMethod::CurvatureWeighted,
                ..ExtractConfig::default()
            },
        );
        assert!(
            !mesh.indices.is_empty(),
            "cocycle sheet ({tag}) mesh is empty"
        );
        assert!(mesh
            .positions
            .iter()
            .all(|p| p.0.iter().all(|c| c.is_finite())));
    }
}

#[test]
fn hierarchical_bh_vs_exact_parity_and_mollification() {
    let curve = make_trefoil(64);
    let probes = [
        Vec3::new(0.45, -0.32, 0.28),
        Vec3::new(-0.61, 0.48, -0.22),
        Vec3::new(0.15, 0.25, 0.92),
        Vec3::new(1.12, -0.84, 0.35),
    ];

    // 1. DupinField quadrupole BH vs exact
    let cfg_d_ex = DupinFieldConfig {
        bh_eps: 0.0,
        ..DupinFieldConfig::braid_planar_lightfield()
    };
    let cfg_d_bh = DupinFieldConfig::braid_planar_lightfield();
    let d_ex = DupinField::build(&curve.verts, None, &cfg_d_ex);
    let d_bh = DupinField::build(&curve.verts, None, &cfg_d_bh);
    for &q in &probes {
        let (fe, ge) = d_ex.eval_val_grad(q);
        let (fb, gb) = d_bh.eval_val_grad(q);
        let ef = (fb - fe).abs() / (1.0 + fe.abs());
        let eg = (gb - ge).norm() / (1.0 + ge.norm());
        assert!(ef < 0.02, "Dupin BH val rel err = {ef} at {q:?}");
        assert!(eg < 0.02, "Dupin BH grad rel err = {eg} at {q:?}");
    }

    // 2. DualBundleField (BiharmonicScalarField) quadrupole BH vs exact
    let cfg_db_ex = DualBundleConfig {
        bh_eps: 0.0,
        ..Default::default()
    };
    let db_ex = DualBundleField::build(&curve.verts, None, &cfg_db_ex);
    let db_bh = DualBundleField::build(&curve.verts, None, &DualBundleConfig::default());
    for &q in &probes {
        let (fe, ge) = db_ex.rectifying_field.eval_val_grad(q);
        let (fb, gb) = db_bh.rectifying_field.eval_val_grad(q);
        let ef = (fb - fe).abs() / (1.0 + fe.abs());
        let eg = (gb - ge).norm() / (1.0 + ge.norm());
        assert!(ef < 0.02, "Rectifying BH val rel err = {ef} at {q:?}");
        assert!(eg < 0.02, "Rectifying BH grad rel err = {eg} at {q:?}");
    }

    // 3. PluckerField CovDirTree BH vs exact
    let cfg_p_ex = PluckerFieldConfig {
        bh_eps: 0.0,
        ..Default::default()
    };
    let p_ex = PluckerField::build(&curve.verts, None, &cfg_p_ex);
    let p_bh = PluckerField::build(&curve.verts, None, &PluckerFieldConfig::default());
    for &q in &probes {
        let (we, _) = p_ex.eval_neg_web_and_grad(q);
        let (wb, _) = p_bh.eval_neg_web_and_grad(q);
        let ew = (wb - we).abs() / (1.0 + we.abs());
        let (se, _) = p_ex.eval_saddle_and_grad(q);
        let (sb, _) = p_bh.eval_saddle_and_grad(q);
        let es = (sb - se).abs() / (1.0 + se.abs());
        assert!(ew < 0.03, "Plucker web BH rel err = {ew} at {q:?}");
        assert!(es < 0.03, "Plucker saddle BH rel err = {es} at {q:?}");
    }

    // 4. MobiusCocycleField CovDirTree BH vs exact + mollified reflection smoothness near curve
    let cfg_m_ex = MobiusCocycleConfig {
        bh_eps: 0.0,
        ..Default::default()
    };
    let m_ex = MobiusCocycleField::build(&curve.verts, None, &cfg_m_ex);
    let m_bh = MobiusCocycleField::build(&curve.verts, None, &MobiusCocycleConfig::default());
    for &q in &probes {
        let (de, _) = m_ex.eval_defect_and_grad(q);
        let (db, _) = m_bh.eval_defect_and_grad(q);
        let ed = (db - de).abs() / (1.0 + de.abs());
        let (fe, _) = m_ex.eval_sheet_and_grad(q, [0.0, 0.0, 1.0]);
        let (fb, _) = m_bh.eval_sheet_and_grad(q, [0.0, 0.0, 1.0]);
        let ef = (fb - fe).abs() / (1.0 + fe.abs());
        assert!(ed < 0.03, "Mobius defect BH rel err = {ed} at {q:?}");
        assert!(ef < 0.03, "Mobius sheet BH rel err = {ef} at {q:?}");
    }

    // Smooth near-curve check: no spike or spurious sign flip at r = core_a
    let p0 = m_bh.em[0];
    let n0 = m_bh.en[0];
    let (_, g_near) = m_bh.eval_sheet_and_grad(p0 + n0 * 0.05, [0.0, 0.0, 1.0]);
    let (_, g_mid) = m_bh.eval_sheet_and_grad(p0 + n0 * 0.12, [0.0, 0.0, 1.0]);
    assert!(g_near.norm().is_finite() && g_near.norm() < 50.0, "near-curve spike: {}", g_near.norm());
    assert!(g_mid.norm().is_finite() && g_mid.norm() < 50.0, "mid-curve spike: {}", g_mid.norm());

    // 5. MagneticEnvelopeField BH vs exact
    let cfg_mag_ex = MagneticEnvelopeConfig {
        bh_eps: 0.0,
        ..Default::default()
    };
    let mag_ex = MagneticEnvelopeField::build(&curve.verts, None, &cfg_mag_ex);
    let mag_bh = MagneticEnvelopeField::build(&curve.verts, None, &MagneticEnvelopeConfig::default());
    for &q in &probes {
        let (pe, be) = mag_ex.eval_phi_and_b(q);
        let (pb, bb) = mag_bh.eval_phi_and_b(q);
        let ep = (pb - pe).abs() / (1.0 + pe.abs());
        let eb = (bb - be).norm() / (1.0 + be.norm());
        assert!(ep < 0.03, "Magnetic phi BH rel err = {ep} at {q:?}");
        assert!(eb < 0.03, "Magnetic B BH rel err = {eb} at {q:?}");
        let ge = mag_ex.eval_neg_bmag_grad(q);
        let gb = mag_bh.eval_neg_bmag_grad(q);
        let eg = (gb - ge).norm() / (1.0 + ge.norm());
        assert!(eg < 0.03, "Magnetic grad|B| BH rel err = {eg} at {q:?}");
    }
}

#[test]
fn trefoil_harmonic_seifert_surface_single_and_dual_extract() {
    let curve = make_trefoil(64);
    let sf = SeifertField::build(&curve.verts, None, &SeifertFieldConfig::default());
    let extents = sf.suggested_extents(0.32);
    let grid_res = 44usize;
    let voxel_h = (extents[3] - extents[0] + extents[4] - extents[1] + extents[5] - extents[2])
        / (3.0 * ((grid_res - 1) as f64));
    let cfg = BranchCutConfig {
        extents,
        grid_res,
        ..BranchCutConfig::default()
    };

    for (tag, phi0) in [("2pi", 2.0 * PI), ("3pi", 3.0 * PI)] {
        let mesh = extract_branch(
            |p| sf.eval_sin_cos(p, phi0),
            &[&curve.verts],
            &cfg,
        );
        assert!(
            mesh.positions.len() > 200 && mesh.indices.len() > 300,
            "seifert {tag} mesh too small: v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
        // Must remain bounded strictly inside the padded AABB (no outer-wall escape).
        let margin = 0.05;
        for &p in &mesh.positions {
            for d in 0..3 {
                assert!(
                    p[d] > extents[d] + margin && p[d] < extents[d + 3] - margin,
                    "seifert {tag} hit box wall on axis {d}: {} not in ({}, {})",
                    p[d],
                    extents[d] + margin,
                    extents[d + 3] - margin
                );
            }
        }
        // Must attach closely to the trefoil curve.
        let max_d = curve
            .verts
            .iter()
            .map(|&kp| {
                mesh.positions
                    .iter()
                    .map(|&sp| (sp - kp).norm())
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_d < 1.5 * voxel_h,
            "seifert {tag} too far from trefoil: max_d={max_d}, voxel_h={voxel_h}"
        );
    }
}

#[test]
fn lie_dipole_canonical_orientation_and_bh_parity() {
    let curve = make_trefoil(160);
    let comps = sequin::CurveComponents::single(curve.verts.len());

    let mut cfg_ex = LocalFitConfig::default();
    cfg_ex.lie_dipole.bh_eps = 0.0;
    let lf_ex = build_local_fit(&curve.verts, &comps, &cfg_ex, 0.055);

    let mut cfg_bh = LocalFitConfig::default();
    cfg_bh.lie_dipole.bh_eps = 0.25;
    let lf_bh = build_local_fit(&curve.verts, &comps, &cfg_bh, 0.055);

    let mut dot_sum = 0.0;
    let mut inward_sum = 0.0;
    let mut kperp_sum = 0.0;
    for i in 0..curve.verts.len() {
        dot_sum += lf_ex.n_in[i].dot(lf_bh.n_in[i]);
        inward_sum += (lf_ex.knot_mean - curve.verts[i]).dot(lf_ex.n_in[i]);
        kperp_sum += lf_ex.kappa_perp[i];
    }
    let n = curve.verts.len() as f64;
    let mean_dot = dot_sum / n;
    let mean_inward = inward_sum / n;
    let mean_kperp = kperp_sum / n;

    assert!(
        mean_dot > 0.99,
        "Lie-dipole BH vs exact normal agreement too low: mean_dot={mean_dot}"
    );
    assert!(
        mean_inward > 0.0,
        "canonical Lie-dipole normals must point inward: mean_inward={mean_inward}"
    );
    assert!(
        mean_kperp > 0.0,
        "canonical Lie-dipole mean kappa_perp must be positive: mean_kperp={mean_kperp}"
    );

    // Verify braid_planar_lightfield preset matches braid_planar_demo.hpp bih_eps upper bound.
    let df_cfg = DupinFieldConfig::braid_planar_lightfield();
    let df = DupinField::build(&curve.verts, None, &df_cfg);
    let bih_eps = df.bih_eps2.sqrt();
    assert!(
        bih_eps <= df_cfg.core_eps * df.knot_r_rms + 1e-6,
        "bih_eps={bih_eps} exceeded core_eps*r_rms={}",
        df_cfg.core_eps * df.knot_r_rms
    );
    let ext = df.suggested_extents(0.25);
    for corner in [
        Vec3::new(ext[0], ext[1], ext[2]),
        Vec3::new(ext[3], ext[4], ext[5]),
    ] {
        assert!(
            df.eval_f(corner) > 0.0,
            "far corner {corner:?} has f <= 0 ({})",
            df.eval_f(corner)
        );
    }
    let mesh = extract_iso(
        &DupinAdapter(&df),
        &curve.verts,
        &ExtractConfig {
            extents: df.suggested_extents(0.18),
            resolution: 0.12,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            ..ExtractConfig::default()
        },
    );
    let max_d = curve
        .verts
        .iter()
        .map(|&kp| {
            mesh.positions
                .iter()
                .map(|&sp| (sp - kp).norm())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_d < 1.5 * 0.12,
        "trefoil curve too far from Dupin surface: max_d={max_d}"
    );
}
