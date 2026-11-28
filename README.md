# Core‑DSP — Motore Audio Puro

## Visione
Fornire un motore DSP di base per tutte le suite (Analog‑Vibe, Digital‑Vibe, Mastering‑Vibe, Creative‑Vibe), scritto in Rust puro (`#![forbid(unsafe_code)]`), precisione 64‑bit (`f64`), zero allocazioni in tempo reale, nessun I/O nel thread audio.

## Missione
- Implementare filtri ZDF (Zero‑Delay Feedback) e TPT.
- Implementare dinamica, saturazione, nastro, riverbero, metering.
- Fornire API sicure e deterministiche per i plugin host.
- Garantire silenzio digitale: 0.0 in -> 0.0 out, sanitizzazione NaN/Inf.
- Nessun uso di nomi commerciali o marchi registrati.

## Come includerlo
Aggiungere al workspace:
```toml
[dependencies]
core-dsp = { path = "../core-dsp" }
```

## Compilazione e test
```bash
cargo build -p core-dsp
cargo test -p core-dsp
cargo clippy -p core-dsp -- -D warnings
```

## Struttura
- `src/lib.rs` — esporta tutti i moduli.
- `src/core_dsp_modules.rs` — dichiara i sottomoduli.
- `src/core_dsp_modules/` — implementazioni:
  - `filters.rs` — Biquad, SVF, TPT.
  - `zdf_filters.rs` — ZdfSvf, CombFilter, NaturalPhaseEq.
  - `nonlinear_stages.rs` — saturazione, MillerRollOff, AcCoupling.
  - `dynamics.rs` — compressore, limiter, sidechain.
  - `tape_physics.rs` — simulazione nastro.
  - `fdn_reverb.rs` — riverbero FDN.
  - `acoustic_room.rs` — sala acustica.
  - `spatial_3d.rs` — posizionamento 3D.
  - `loudness_metering.rs` — LUFS, True‑Peak.
  - `psychoacoustics.rs` — curve isofoniche.
  - `resampler_bitdepth.rs` — dither, oversampling.
  - `dsp_graph.rs` — routing modulare.
  - `reference_profiles.rs` — profili hardware di riferimento.
  - altri moduli elencati in `core_dsp_modules.rs`.

## Regole
- Nessun `unsafe`, nessun `unwrap()` nel thread audio.
- Nessuna allocazione heap in `process()`.
- Tutto in `f64`.
- Zero lock, zero I/O.
- Se `NaN` o `Inf` viene rilevato, azzerare l'uscita.

## Stato
- ✅ Implementato: filtri, saturazione, dinamica, riverbero, metering.
- ⏳ Da completare: verifica completa di tutti i moduli, rimozione di eventuali `unwrap()` residui.