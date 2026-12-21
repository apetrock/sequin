# sequin

*Named for Carlo H. Séquin (b. 1941).*

Pure-CPU implicit surface-field computation over closed curves and links using `calder` Barnes-Hut treecodes and `albers` Lie-dipole fitting. Decoupled from `gabo` and mesh extraction (`lipchitz` is a dev-dependency only).

## Included Fields

- **Dupin & dual-bundle**: screened biharmonic Dupin coverage (`DupinField`), Shepard quadric sheets, and rectifying bitangent sheets (`DualBundleField` with open, rolling, and Möbius far-field closures).
- **Seifert & magnetic**: harmonic Seifert surfaces (`SeifertField`) and Biot-Savart magnetic envelope/intensity fields (`MagneticEnvelopeField`).
- **Higher-order loci**: $S^3$-conformal Clebsch Hopf lobes (`ClebschHopfField`), Plücker ruled/saddle webs (`PluckerField`), and Möbius quaternion-cocycle medial loci & twisted sheets (`MobiusCocycleField`).
- **Stateless kernels (`sequin::kernels`)**: `calder::TreecodeKernel` implementations evaluated over reusable `SourceHierarchy` trees.

## Usage

```toml
[dependencies]
sequin = { git = "https://github.com/apetrock/sequin" }
```

## Live Demos

Try `dupin`, `rectifying`, `seifert`, `magnetic`, `clebsch`, `plucker`, and `cocycle` live in WebGPU:
<https://apetrock.github.io/#/libgaudi/sequin/dupin>

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
