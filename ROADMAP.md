# Core‑DSP — ROADMAP

## Milestone 0 — Fondamenta (in corso)
- [ ] Verificare che ogni file in `src/core_dsp_modules/` rispetti `#![forbid(unsafe_code)]`.
- [ ] Eliminare ogni `.unwrap()` o `expect()` dentro le funzioni `process()`.
- [ ] Aggiungere test unitari per ogni filtro (input zero → output zero, NaN → 0).
- [ ] Creare documentazione `ARCHITECTURE.md` e `CATALOGO.md`.

## Milestone 1 — Stabilità & Sicurezza Real‑Time
- [ ] Controllare assenza di allocazioni heap (`Vec`, `String`, `Box`) nei percorsi critici.
- [ ] Aggiungere `flush_denormal` su ogni stato di feedback.
- [ ] Aggiungere test di stabilità numerica su frequenze 20 Hz‑20 kHz e vari `sample_rate`.
- [ ] Integrazione con `clap-validator-host` per test THD e latenza.

## Milestone 2 — Espansione Catalogo
- [ ] Implementare `transformer_hysteresis.rs` (isteresi nucleo ferromagnetico).
- [ ] Implementare `tape_physics.rs` completa (bias, head bump, EQ curve).
- [ ] Implementare `psu_sag.rs` (caduta tensione alimentazione).
- [ ] Implementare `console_mixer.rs` (sommatore console).

## Milestone 3 — Integrazione Suite
- [ ] Collegare `core-dsp` a tutti i plugin Analog‑Vibe.
- [ ] Preparare API per Digital‑Vibe (bitcrusher, delay, harmonizer).
- [ ] Preparare API per Mastering‑Vibe (speaker‑sim, loudness).
- [ ] Implementare demistoria con U-Net (separazione vocali, battere, bassa, ecc.) e worker ONNX via ort/candle.
