//! Exports trefoil implicit surfaces extracted with `lipchitz` (`ferreus_rmt`) for
//! `sequin_web_toy.html`:
//!   - `biharmonic`: screened biharmonic Dupin coverage (`Rolling` farfield)
//!   - `mobius`:     screened biharmonic Dupin coverage (`MobiusInversion` farfield)
//!   - `shepard`:    direct Lie-sphere foot-quadric Shepard blend
//!   - `magnetic`:   nested magnetic envelope isosurfaces colored by `|B(x)|` (no streamlines)

use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};

use arp::Vec3;
use gabo::{
    conformal_flow_step_with, eval_conformal_unified_energy, BracketBisect, ConformalFlowConfig,
    ConformalRod, GraphDynamicConfig, KnotCurve, PreconditionedLbfgs, SteepestDescent,
};
use lipchitz::{
    extract_branch_cut_surface, extract_isosurface, BranchCutConfig, ClusterMethod, ExtractConfig,
    ScalarField3D,
};

struct SeqMesh {
    positions: Vec<Vec3<f64>>,
    normals: Vec<Vec3<f64>>,
    indices: Vec<[usize; 3]>,
}

impl From<lipchitz::IsoMesh> for SeqMesh {
    fn from(m: lipchitz::IsoMesh) -> Self {
        Self {
            positions: m.positions.into_iter().map(Vec3).collect(),
            normals: m.normals.into_iter().map(Vec3).collect(),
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
    phase_color, BiharmonicScalarField, ClebschHopfConfig, ClebschHopfField, DualBundleConfig,
    DualBundleField, DupinField, DupinFieldConfig, DupinFieldMode, FarfieldShape,
    MagneticEnvelopeConfig, MagneticEnvelopeField, MobiusCocycleConfig, MobiusCocycleField,
    PluckerField, PluckerFieldConfig, RectifyingClosure, SeifertField, SeifertFieldConfig,
};

const OUT_PATH: &str =
    "/Users/johndelaney/.gemini/antigravity/brain/2c8bbb7c-545e-47d6-bb80-452029fb34f4/scratch/sequin_toy_data.json";
const STALLED_XYZ_PATH: &str =
    "/Users/johndelaney/.gemini/antigravity/brain/2c8bbb7c-545e-47d6-bb80-452029fb34f4/scratch/pretzel_8_20_stalled.xyz";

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

struct CocycleSheetAdapter<'a>(&'a MobiusCocycleField, [f64; 3]);

impl ScalarField3D for CocycleSheetAdapter<'_> {
    fn eval(&self, p: [f64; 3]) -> f64 {
        self.0.eval_sheet_and_grad(Vec3(p), self.1).0
    }

    fn eval_grad(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        Some(self.0.eval_sheet_and_grad(Vec3(p), self.1).1.0)
    }
}

#[inline]
fn fmt4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[inline]
fn fmt3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

fn write_f64_list(w: &mut BufWriter<File>, vals: &[f64]) -> std::io::Result<()> {
    w.write_all(b"[")?;
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{v}")?;
    }
    w.write_all(b"]")
}

fn write_u32_list(w: &mut BufWriter<File>, vals: &[u32]) -> std::io::Result<()> {
    w.write_all(b"[")?;
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{v}")?;
    }
    w.write_all(b"]")
}

fn write_layer(
    w: &mut BufWriter<File>,
    mesh: &SeqMesh,
    colors: &[[f64; 3]],
    alpha: f64,
) -> std::io::Result<()> {
    let mut pos = Vec::with_capacity(mesh.positions.len() * 3);
    let mut nor = Vec::with_capacity(mesh.normals.len() * 3);
    let mut col = Vec::with_capacity(colors.len() * 3);
    for (p, n) in mesh.positions.iter().zip(mesh.normals.iter()) {
        pos.push(fmt4(p[0]));
        pos.push(fmt4(p[1]));
        pos.push(fmt4(p[2]));
        nor.push(fmt3(n[0]));
        nor.push(fmt3(n[1]));
        nor.push(fmt3(n[2]));
    }
    for c in colors {
        col.push(fmt3(c[0]));
        col.push(fmt3(c[1]));
        col.push(fmt3(c[2]));
    }
    let mut idx = Vec::with_capacity(mesh.indices.len() * 3);
    for &[a, b, c] in &mesh.indices {
        idx.push(a as u32);
        idx.push(b as u32);
        idx.push(c as u32);
    }
    write!(w, "{{\"alpha\":{:.2},\"v\":", alpha)?;
    write_f64_list(w, &pos)?;
    w.write_all(b",\"n\":")?;
    write_f64_list(w, &nor)?;
    w.write_all(b",\"c\":")?;
    write_f64_list(w, &col)?;
    w.write_all(b",\"i\":")?;
    write_u32_list(w, &idx)?;
    w.write_all(b"}")
}

fn dupin_colors(mesh: &SeqMesh, df: &DupinField, base: [f64; 3]) -> Vec<[f64; 3]> {
    mesh.positions
        .iter()
        .map(|&p| {
            let mut best_d = f64::INFINITY;
            for &kp in &df.pts {
                let d = (p - kp).norm_sq();
                if d < best_d {
                    best_d = d;
                }
            }
            let dist = best_d.sqrt();
            let u = (dist / (1.1 * df.knot_r_rms)).clamp(0.0, 1.0);
            [
                (base[0] * (1.0 - 0.35 * u) + 0.12 * u).clamp(0.0, 1.0),
                (base[1] * (1.0 - 0.20 * u) + 0.18 * u).clamp(0.0, 1.0),
                (base[2] * (1.0 - 0.05 * u) + 0.22 * u).clamp(0.0, 1.0),
            ]
        })
        .collect()
}

fn curve_extents(pts: &[Vec3<f64>], pad: f64) -> [f64; 6] {
    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }
    [
        min_p[0] - pad,
        min_p[1] - pad,
        min_p[2] - pad,
        max_p[0] + pad,
        max_p[1] + pad,
        max_p[2] + pad,
    ]
}

fn relax_pretzel_to_stall() -> std::io::Result<KnotCurve> {
    let curve0 = KnotCurve::pretzel(&[3, -3, 2], 120);
    let mut rod = ConformalRod::from_knot_curve(&curve0, 0.025);
    let avg_len = rod.rest.total_length / (curve0.len() as f64);

    let mut cfg = ConformalFlowConfig {
        remesh: Some(GraphDynamicConfig {
            cs: avg_len,
            cc: 0.55,
            split_factor: 1.65,
            smooth_subdivision: true,
            preserve_nodes: true,
            enable_isotopy_guard: true,
            max_split_iters: 2,
            max_collapse_iters: 2,
            ..GraphDynamicConfig::default()
        }),
        ..Default::default()
    };
    let ls = BracketBisect {
        shrink: cfg.line_search.shrink,
        max_backtracks: cfg.line_search.max_backtracks,
        max_refine: cfg.line_search.max_refine,
        e_tol: 0.0,
    };

    let e_init = {
        let p = rod.extract_packed_loops();
        eval_conformal_unified_energy(&p.x, Some(&p.d_ref), None, &cfg.conformal, Some(&p.comps), 0)
    };

    // Phase 1: unwinding with isotopy-guarded remeshing
    let mut lbfgs = PreconditionedLbfgs::new(8);
    let mut sd = SteepestDescent;
    let mut p1_steps = 0usize;
    let mut slow_streak = 0usize;
    for _ in 0..180 {
        let mut info = conformal_flow_step_with(&mut rod, &cfg, &mut lbfgs, &ls);
        p1_steps += 1;
        if info.used_fallback {
            info = conformal_flow_step_with(&mut rod, &cfg, &mut sd, &ls);
            p1_steps += 1;
        }
        let rel_drop = if info.e0 > 1e-12 {
            (info.e0 - info.e_accepted) / info.e0
        } else {
            0.0
        };
        if info.used_fallback || rel_drop < 1e-4 {
            slow_streak += 1;
            if slow_streak >= 5 {
                break;
            }
        } else {
            slow_streak = 0;
        }
    }

    // Phase 2: fixed-topology polish to stall
    cfg.remesh = None;
    let mut lbfgs2 = PreconditionedLbfgs::new(8);
    let mut use_sd = false;
    let mut p2_steps = 0usize;
    slow_streak = 0;
    for _ in 0..150 {
        let info = if use_sd {
            conformal_flow_step_with(&mut rod, &cfg, &mut sd, &ls)
        } else {
            let i = conformal_flow_step_with(&mut rod, &cfg, &mut lbfgs2, &ls);
            let rd = if i.e0 > 1e-12 {
                (i.e0 - i.e_accepted) / i.e0
            } else {
                0.0
            };
            if i.used_fallback || rd < 1e-6 {
                use_sd = true;
            }
            i
        };
        p2_steps += 1;
        let rel_drop = if info.e0 > 1e-12 {
            (info.e0 - info.e_accepted) / info.e0
        } else {
            0.0
        };
        if info.used_fallback || rel_drop < 1e-5 {
            slow_streak += 1;
            if slow_streak >= 5 {
                break;
            }
        } else {
            slow_streak = 0;
        }
    }

    let e_final = {
        let p = rod.extract_packed_loops();
        eval_conformal_unified_energy(&p.x, Some(&p.d_ref), None, &cfg.conformal, Some(&p.comps), 0)
    };
    assert!(
        rod.shell.check_invariants(false).ok,
        "pretzel shell invariants failed after relaxation"
    );
    assert!(
        e_final < e_init,
        "pretzel conformal energy {e_init:.3} -> {e_final:.3} did not decrease"
    );

    let mut curve = rod.to_knot_curve();
    curve.center_and_scale(1.0);
    let min_gap = curve.min_self_gap(3);
    eprintln!(
        "pretzel P(3,-3,2) (8_20): n0=120 -> n={} | steps={} (p1={p1_steps}, p2={p2_steps}) | E {e_init:.2} -> {e_final:.2} | min_gap={min_gap:.4}",
        curve.len(),
        p1_steps + p2_steps
    );

    let mut xyz = BufWriter::new(File::create(STALLED_XYZ_PATH)?);
    for p in &curve.verts {
        writeln!(xyz, "{:.8} {:.8} {:.8}", p[0], p[1], p[2])?;
    }
    xyz.flush()?;
    Ok(curve)
}

fn main() -> std::io::Result<()> {
    let curve = relax_pretzel_to_stall()?;

    let mut curve_flat = Vec::with_capacity(curve.verts.len() * 3);
    for &p in &curve.verts {
        curve_flat.push(fmt4(p[0]));
        curve_flat.push(fmt4(p[1]));
        curve_flat.push(fmt4(p[2]));
    }

    // 1. Biharmonic Dupin (Rolling farfield — exact braid_planar_demo.hpp preset)
    let cfg_bih = DupinFieldConfig::braid_planar_lightfield();
    let df_bih = DupinField::build(&curve.verts, None, &cfg_bih);
    let mesh_bih = extract_iso(
        &DupinAdapter(&df_bih),
        &curve.verts,
        &ExtractConfig {
            extents: df_bih.suggested_extents(0.18),
            resolution: 0.11,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    assert!(!mesh_bih.indices.is_empty(), "biharmonic mesh is empty");
    let col_bih = dupin_colors(&mesh_bih, &df_bih, [0.18, 0.56, 0.72]);
    eprintln!(
        "biharmonic (rolling): v={} f={}",
        mesh_bih.positions.len(),
        mesh_bih.indices.len()
    );

    // 2. Biharmonic Dupin (MobiusInversion farfield — apples-to-apples A/B)
    let mut cfg_mob = DupinFieldConfig::braid_planar_lightfield();
    cfg_mob.probes.farfield_shape = FarfieldShape::MobiusInversion;
    let df_mob = DupinField::build(&curve.verts, None, &cfg_mob);
    let mesh_mob = extract_iso(
        &DupinAdapter(&df_mob),
        &curve.verts,
        &ExtractConfig {
            extents: df_mob.suggested_extents(0.18),
            resolution: 0.11,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    assert!(!mesh_mob.indices.is_empty(), "mobius mesh is empty");
    let col_mob = dupin_colors(&mesh_mob, &df_mob, [0.68, 0.34, 0.56]);
    eprintln!(
        "biharmonic (mobius): v={} f={}",
        mesh_mob.positions.len(),
        mesh_mob.indices.len()
    );

    // 3. Direct Shepard Lie-sphere foot quadric blend
    let mut cfg_shp = DupinFieldConfig {
        mode: DupinFieldMode::DarbouxSheet,
        core_eps: 0.055,
        bh_eps: 0.40,
        ..Default::default()
    };
    cfg_shp.probes.farfield_shape = FarfieldShape::None;
    let df_shp = DupinField::build(&curve.verts, None, &cfg_shp);
    let mesh_shp = extract_iso(
        &DupinAdapter(&df_shp),
        &curve.verts,
        &ExtractConfig {
            extents: df_shp.suggested_extents(0.24),
            resolution: 0.11,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    assert!(!mesh_shp.indices.is_empty(), "shepard mesh is empty");
    let col_shp = dupin_colors(&mesh_shp, &df_shp, [0.24, 0.62, 0.46]);
    eprintln!(
        "shepard: v={} f={}",
        mesh_shp.positions.len(),
        mesh_shp.indices.len()
    );

    // 4. Nested magnetic envelope isosurfaces colored by |B(x)| (NO streamlines)
    let mcfg = MagneticEnvelopeConfig::default();
    let mf = MagneticEnvelopeField::build(&curve.verts, None, &mcfg);
    let m_ext = curve_extents(&curve.verts, 0.75);
    let (isos, b_ref) = mf.resolve_shell_isos(&m_ext, 28);
    let mut mag_layers = Vec::new();
    for (si, &iso) in isos.iter().enumerate() {
        let seeds = mf.seed_points_for_iso(iso);
        let mesh = extract_iso(
            &MagneticAdapter(&mf),
            &seeds,
            &ExtractConfig {
                extents: m_ext,
                resolution: 0.10,
                isovalue: -iso,
                cluster_method: ClusterMethod::CurvatureWeighted,
                taubin_iters: 1,
                ..ExtractConfig::default()
            },
        );
        let cols: Vec<[f64; 3]> = mesh
            .positions
            .iter()
            .map(|&p| {
                let (_, bv) = mf.eval_phi_and_b(p);
                mf.color_from_bmag(bv.norm(), b_ref, si)
            })
            .collect();
        assert!(!mesh.indices.is_empty(), "magnetic shell {si} mesh is empty");
        eprintln!(
            "magnetic shell {si} (iso={iso:.3}): v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
        mag_layers.push((mesh, cols, if si == 0 { 0.62 } else { 0.30 }));
    }

    // 5. Biot-Savart intensity |B(x)| = iso colored by Seifert antipodal phase
    let b_iso = mf.resolve_bmag_iso(&m_ext, 24, 0.92);
    let b_seeds = mf.seed_points_for_bmag(b_iso);
    let mesh_bmag = extract_iso(
        &BmagAdapter(&mf),
        &b_seeds,
        &ExtractConfig {
            extents: m_ext,
            resolution: 0.11,
            isovalue: -b_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    let col_bmag: Vec<[f64; 3]> = mesh_bmag
        .positions
        .iter()
        .map(|&p| phase_color(mf.eval_antipodal_phase(p)))
        .collect();
    assert!(!mesh_bmag.indices.is_empty(), "bmag mesh is empty");
    eprintln!(
        "bmag (iso={b_iso:.3}): v={} f={}",
        mesh_bmag.positions.len(),
        mesh_bmag.indices.len()
    );

    // 6. Harmonic channel Φ(x) = iso colored by Seifert antipodal phase
    let p_iso = mf.resolve_phi_iso(&m_ext, 24, 0.92);
    let p_seeds = mf.seed_points_for_iso(p_iso);
    let mesh_harm = extract_iso(
        &MagneticAdapter(&mf),
        &p_seeds,
        &ExtractConfig {
            extents: m_ext,
            resolution: 0.11,
            isovalue: -p_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    let col_harm: Vec<[f64; 3]> = mesh_harm
        .positions
        .iter()
        .map(|&p| phase_color(mf.eval_antipodal_phase(p)))
        .collect();
    assert!(!mesh_harm.indices.is_empty(), "harmonic mesh is empty");
    eprintln!(
        "harmonic (iso={p_iso:.3}): v={} f={}",
        mesh_harm.positions.len(),
        mesh_harm.indices.len()
    );

    // 7. Volumetric S³ Clebsch Hopf-lobe isosurfaces (NO streamlines)
    let cf = ClebschHopfField::build(&curve.verts, None, &ClebschHopfConfig::default());
    let (c_isos, c_ext) = cf.resolve_shell_isos();
    let mut c_bref = 1e-6_f64;
    let mut clebsch_layers = Vec::new();
    let mut clebsch_meshes = Vec::new();
    for (si, &iso) in c_isos.iter().enumerate() {
        let seeds = cf.seed_points_for_iso(iso);
        let mesh = extract_iso(
            &ClebschAdapter(&cf),
            &seeds,
            &ExtractConfig {
                extents: c_ext,
                resolution: if si == 0 { 0.12 } else { 0.16 },
                isovalue: iso,
                cluster_method: ClusterMethod::CurvatureWeighted,
                taubin_iters: 1,
                ..ExtractConfig::default()
            },
        );
        let bmags: Vec<f64> = mesh
            .positions
            .iter()
            .map(|&p| cf.eval_rho_and_bmag(p).1)
            .collect();
        for &bv in &bmags {
            c_bref = c_bref.max(bv);
        }
        assert!(!mesh.indices.is_empty(), "clebsch shell {si} mesh is empty");
        eprintln!(
            "clebsch shell {si} (iso={iso:.3}): v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
        clebsch_meshes.push((mesh, bmags, if si == 0 { 0.56 } else { 0.28 }));
    }
    let b_norm = (0.35 * c_bref).max(1e-6);
    for (si, (mesh, bmags, alpha)) in clebsch_meshes.into_iter().enumerate() {
        let cols: Vec<[f64; 3]> = bmags
            .into_iter()
            .map(|bv| cf.color_from_bmag(bv, b_norm, si))
            .collect();
        clebsch_layers.push((mesh, cols, alpha));
    }

    // 8. Dual-bundle Writhe / Seifert-rectifying bitangent sheet (ψ = f_n + i f_b)
    let dual = DualBundleField::build(&curve.verts, None, &DualBundleConfig::default());
    let mesh_rect = extract_iso(
        &BihAdapter(&dual.rectifying_field),
        &curve.verts,
        &ExtractConfig {
            extents: dual.suggested_extents(0.18),
            resolution: 0.11,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    let col_rect = dupin_colors(&mesh_rect, &dual.normal_field, [0.84, 0.56, 0.20]);
    assert!(!mesh_rect.indices.is_empty(), "rectifying mesh is empty");
    eprintln!(
        "rectifying (open): v={} f={}",
        mesh_rect.positions.len(),
        mesh_rect.indices.len()
    );

    let dual_rect_roll = DualBundleField::build(
        &curve.verts,
        None,
        &DualBundleConfig {
            rectifying_closure: RectifyingClosure::ClosedRolling,
            ..Default::default()
        },
    );
    let mesh_rect_roll = extract_iso(
        &BihAdapter(&dual_rect_roll.rectifying_field),
        &curve.verts,
        &ExtractConfig {
            extents: dual_rect_roll.suggested_extents(0.18),
            resolution: 0.11,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    assert!(
        !mesh_rect_roll.indices.is_empty(),
        "rectifying_rolling mesh is empty"
    );
    let col_rect_roll = dupin_colors(
        &mesh_rect_roll,
        &dual_rect_roll.normal_field,
        [0.84, 0.56, 0.20],
    );
    eprintln!(
        "rectifying (rolling): v={} f={}",
        mesh_rect_roll.positions.len(),
        mesh_rect_roll.indices.len()
    );

    let dual_rect_mob = DualBundleField::build(
        &curve.verts,
        None,
        &DualBundleConfig {
            rectifying_closure: RectifyingClosure::ClosedMobius,
            ..Default::default()
        },
    );
    let mesh_rect_mob = extract_iso(
        &BihAdapter(&dual_rect_mob.rectifying_field),
        &curve.verts,
        &ExtractConfig {
            extents: dual_rect_mob.suggested_extents(0.18),
            resolution: 0.11,
            isovalue: 0.0,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    assert!(
        !mesh_rect_mob.indices.is_empty(),
        "rectifying_mobius mesh is empty"
    );
    let col_rect_mob = dupin_colors(
        &mesh_rect_mob,
        &dual_rect_mob.normal_field,
        [0.82, 0.44, 0.34],
    );
    eprintln!(
        "rectifying (mobius): v={} f={}",
        mesh_rect_mob.positions.len(),
        mesh_rect_mob.indices.len()
    );

    // 9. Plücker ruled line-congruence web + paired hyperbolic saddle sheets
    let pf = PluckerField::build(&curve.verts, None, &PluckerFieldConfig::default());
    let p_ext = pf.suggested_extents(0.30);
    let web_iso = pf.resolve_web_iso(&p_ext, 24);
    let web_seeds = pf.seed_points_for_web(web_iso);
    let mesh_plucker = extract_iso(
        &PluckerWebAdapter(&pf),
        &web_seeds,
        &ExtractConfig {
            extents: p_ext,
            resolution: 0.11,
            isovalue: -web_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    let col_plucker: Vec<[f64; 3]> = mesh_plucker
        .positions
        .iter()
        .map(|&p| PluckerField::color_from_incoherence(pf.eval_gram_incoherence(p)))
        .collect();
    assert!(!mesh_plucker.indices.is_empty(), "plucker web mesh is empty");
    eprintln!(
        "plucker web (iso={web_iso:.3}): v={} f={}",
        mesh_plucker.positions.len(),
        mesh_plucker.indices.len()
    );

    let sad_iso = pf.resolve_saddle_iso(&p_ext, 24);
    let sad_pos_seeds = pf.seed_points_for_saddle(sad_iso, 1.0);
    let mesh_sad_pos = extract_iso(
        &PluckerSaddleAdapter(&pf),
        &sad_pos_seeds,
        &ExtractConfig {
            extents: p_ext,
            resolution: 0.13,
            isovalue: sad_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    let col_sad_pos = vec![[0.18, 0.58, 0.68]; mesh_sad_pos.positions.len()];
    let sad_neg_seeds = pf.seed_points_for_saddle(sad_iso, -1.0);
    let mesh_sad_neg = extract_iso(
        &PluckerSaddleAdapter(&pf),
        &sad_neg_seeds,
        &ExtractConfig {
            extents: p_ext,
            resolution: 0.13,
            isovalue: -sad_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    let col_sad_neg = vec![[0.84, 0.36, 0.34]; mesh_sad_neg.positions.len()];
    assert!(
        !mesh_sad_pos.indices.is_empty() && !mesh_sad_neg.indices.is_empty(),
        "plucker saddle mesh is empty"
    );
    eprintln!(
        "plucker saddle (iso=±{sad_iso:.3}): +v={}/f={} -v={}/f={}",
        mesh_sad_pos.positions.len(),
        mesh_sad_pos.indices.len(),
        mesh_sad_neg.positions.len(),
        mesh_sad_neg.indices.len()
    );

    // 10. Möbius quaternion-cocycle medial singular-locus field (w_mobius ‖Q_ij‖²)
    let mc = MobiusCocycleField::build(&curve.verts, None, &MobiusCocycleConfig::default());
    let c_ext_mc = mc.suggested_extents(0.30);
    let med_iso = mc.resolve_medial_iso(&c_ext_mc, 24);
    let med_seeds = mc.seed_points_for_medial(med_iso, &c_ext_mc, 16);
    let mesh_cocycle = extract_iso(
        &CocycleMedialAdapter(&mc),
        &med_seeds,
        &ExtractConfig {
            extents: c_ext_mc,
            resolution: 0.11,
            isovalue: -med_iso,
            cluster_method: ClusterMethod::CurvatureWeighted,
            taubin_iters: 1,
            ..ExtractConfig::default()
        },
    );
    let col_cocycle: Vec<[f64; 3]> = mesh_cocycle
        .positions
        .iter()
        .map(|&p| MobiusCocycleField::color_from_defect(mc.eval_defect_and_grad(p).0))
        .collect();
    assert!(!mesh_cocycle.indices.is_empty(), "cocycle medial mesh is empty");
    eprintln!(
        "cocycle medial (iso={med_iso:.3}): v={} f={}",
        mesh_cocycle.positions.len(),
        mesh_cocycle.indices.len()
    );

    // 10b. Intrinsic Möbius quaternion sheets F(q) = (M̄(q) v₀) · d̄(q) = 0
    let sheet_specs = [
        ("cocycle_binormal", [0.0, 0.0, 1.0]),
        ("cocycle_normal", [0.0, 1.0, 0.0]),
        (
            "cocycle_twist45",
            MobiusCocycleField::twist_dir_around_tangent(PI / 4.0),
        ),
        ("cocycle_tangent", [1.0, 0.0, 0.0]),
    ];
    let mut sheet_meshes: Vec<(&str, SeqMesh, Vec<[f64; 3]>)> = Vec::new();
    for (name, local_dir) in sheet_specs {
        let seeds = mc.seed_points_for_sheet(local_dir, &c_ext_mc, 16);
        let mesh = extract_iso(
            &CocycleSheetAdapter(&mc, local_dir),
            &seeds,
            &ExtractConfig {
                extents: c_ext_mc,
                resolution: 0.115,
                isovalue: 0.0,
                cluster_method: ClusterMethod::CurvatureWeighted,
                taubin_iters: 1,
                ..ExtractConfig::default()
            },
        );
        let cols: Vec<[f64; 3]> = mesh
            .positions
            .iter()
            .map(|&p| MobiusCocycleField::color_from_defect(mc.eval_defect_and_grad(p).0))
            .collect();
        assert!(!mesh.indices.is_empty(), "{name} mesh is empty");
        eprintln!(
            "{name}: v={} f={}",
            mesh.positions.len(),
            mesh.indices.len()
        );
        sheet_meshes.push((name, mesh, cols));
    }

    // 10c. Purely quaternionic S³ branch-cut equator surface Im(q̄(q) q_twist⁻¹) · u₀ = 0
    let mesh_cocycle_s3 = extract_branch(
        |p| mc.eval_s3_equator_sin_cos(p, [0.0, 0.0, 0.0, 1.0], Vec3::new(0.0, 0.0, 1.0)),
        &[],
        &BranchCutConfig {
            extents: c_ext_mc,
            grid_res: 52,
            ..BranchCutConfig::default()
        },
    );
    let col_cocycle_s3: Vec<[f64; 3]> = mesh_cocycle_s3
        .positions
        .iter()
        .map(|&p| MobiusCocycleField::color_from_defect(mc.eval_defect_and_grad(p).0))
        .collect();
    assert!(!mesh_cocycle_s3.indices.is_empty(), "cocycle_s3 mesh is empty");
    eprintln!(
        "cocycle_s3: v={} f={}",
        mesh_cocycle_s3.positions.len(),
        mesh_cocycle_s3.indices.len()
    );

    // 11. Harmonic Seifert surface Ω(x) ≡ φ₀ (mod 4π) with branch-cut filtering + stitch
    let sf = SeifertField::build(&curve.verts, None, &SeifertFieldConfig::default());
    let sf_ext = sf.suggested_extents(0.32);
    let sf_cfg = BranchCutConfig {
        extents: sf_ext,
        grid_res: 60,
        ..BranchCutConfig::default()
    };
    let mesh_seifert_0 = extract_branch(
        |p| sf.eval_sin_cos(p, 2.0 * PI),
        &[&curve.verts],
        &sf_cfg,
    );
    let mesh_seifert_1 = extract_branch(
        |p| sf.eval_sin_cos(p, 3.0 * PI),
        &[&curve.verts],
        &sf_cfg,
    );
    assert!(
        !mesh_seifert_0.indices.is_empty() && !mesh_seifert_1.indices.is_empty(),
        "seifert surface mesh is empty"
    );
    let b0: Vec<f64> = mesh_seifert_0
        .positions
        .iter()
        .map(|&p| sf.eval_bmag(p))
        .collect();
    let b1: Vec<f64> = mesh_seifert_1
        .positions
        .iter()
        .map(|&p| sf.eval_bmag(p))
        .collect();
    let b_max = b0
        .iter()
        .chain(b1.iter())
        .copied()
        .fold(1e-6_f64, f64::max);
    let sf_bref = (0.35 * b_max).max(1e-6);
    let col_seifert_0: Vec<[f64; 3]> = b0
        .into_iter()
        .map(|bv| sf.color_from_bmag(bv, sf_bref, false))
        .collect();
    let col_seifert_1: Vec<[f64; 3]> = b1
        .into_iter()
        .map(|bv| sf.color_from_bmag(bv, sf_bref, true))
        .collect();
    eprintln!(
        "seifert (2π): v={} f={} | (3π): v={} f={}",
        mesh_seifert_0.positions.len(),
        mesh_seifert_0.indices.len(),
        mesh_seifert_1.positions.len(),
        mesh_seifert_1.indices.len()
    );

    let file = File::create(OUT_PATH)?;
    let mut w = BufWriter::new(file);
    w.write_all(b"{\"curve\":")?;
    write_f64_list(&mut w, &curve_flat)?;
    w.write_all(b",\"demos\":{\"biharmonic\":[")?;
    write_layer(&mut w, &mesh_bih, &col_bih, 0.56)?;
    w.write_all(b"],\"mobius\":[")?;
    write_layer(&mut w, &mesh_mob, &col_mob, 0.56)?;
    w.write_all(b"],\"shepard\":[")?;
    write_layer(&mut w, &mesh_shp, &col_shp, 0.52)?;
    w.write_all(b"],\"magnetic\":[")?;
    for (li, (mesh, cols, alpha)) in mag_layers.iter().enumerate() {
        if li > 0 {
            w.write_all(b",")?;
        }
        write_layer(&mut w, mesh, cols, *alpha)?;
    }
    w.write_all(b"],\"bmag\":[")?;
    write_layer(&mut w, &mesh_bmag, &col_bmag, 0.58)?;
    w.write_all(b"],\"harmonic\":[")?;
    write_layer(&mut w, &mesh_harm, &col_harm, 0.56)?;
    w.write_all(b"],\"clebsch\":[")?;
    for (li, (mesh, cols, alpha)) in clebsch_layers.iter().enumerate() {
        if li > 0 {
            w.write_all(b",")?;
        }
        write_layer(&mut w, mesh, cols, *alpha)?;
    }
    w.write_all(b"],\"rectifying\":[")?;
    write_layer(&mut w, &mesh_rect, &col_rect, 0.54)?;
    w.write_all(b"],\"rectifying_rolling\":[")?;
    write_layer(&mut w, &mesh_rect_roll, &col_rect_roll, 0.54)?;
    w.write_all(b"],\"rectifying_mobius\":[")?;
    write_layer(&mut w, &mesh_rect_mob, &col_rect_mob, 0.54)?;
    w.write_all(b"],\"dual\":[")?;
    write_layer(&mut w, &mesh_bih, &col_bih, 0.44)?;
    w.write_all(b",")?;
    write_layer(&mut w, &mesh_rect, &col_rect, 0.44)?;
    w.write_all(b"],\"plucker\":[")?;
    write_layer(&mut w, &mesh_plucker, &col_plucker, 0.56)?;
    w.write_all(b"],\"saddle\":[")?;
    write_layer(&mut w, &mesh_sad_pos, &col_sad_pos, 0.50)?;
    w.write_all(b",")?;
    write_layer(&mut w, &mesh_sad_neg, &col_sad_neg, 0.50)?;
    w.write_all(b"],\"cocycle\":[")?;
    write_layer(&mut w, &mesh_cocycle, &col_cocycle, 0.58)?;
    for (name, mesh, cols) in &sheet_meshes {
        write!(w, "],\"{name}\":[")?;
        write_layer(&mut w, mesh, cols, 0.56)?;
    }
    w.write_all(b"],\"cocycle_s3\":[")?;
    write_layer(&mut w, &mesh_cocycle_s3, &col_cocycle_s3, 0.56)?;
    w.write_all(b"],\"seifert\":[")?;
    write_layer(&mut w, &mesh_seifert_0, &col_seifert_0, 0.62)?;
    w.write_all(b"],\"seifert_dual\":[")?;
    write_layer(&mut w, &mesh_seifert_0, &col_seifert_0, 0.48)?;
    w.write_all(b",")?;
    write_layer(&mut w, &mesh_seifert_1, &col_seifert_1, 0.48)?;
    w.write_all(b"]}}\n")?;
    w.flush()?;
    println!("wrote {OUT_PATH}");
    Ok(())
}
