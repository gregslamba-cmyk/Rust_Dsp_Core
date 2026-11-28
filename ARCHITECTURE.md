# Core‑DSP — ARCHITECTURE.md

## 1. Principi fondamentali

1. **Rust puro**: `#![forbid(unsafe_code)]` su ogni crate.
2. **Precisione 64‑bit**: elaborazione interna sempre in `f64`. Conversioni `f32 <-> f64` solo ai bordi host.
3. **Zero alloc in `process()`**: nessuna `Vec`, `String`, `Box`, `HashMap` all'interno dei loop di campione.
4. **Zero lock / zero I/O**: nessun mutex, nessun disco, nessuna rete durante l'elaborazione audio.
5. **Silenzio assoluto**: `0.0` in -> `0.0` out. Nessun rumore di default; se presente, deve poter essere disattivato.
6. **Sanitizzazione**: ogni `NaN` o `Inf` generato internamente viene azzerato prima dell'uscita.
7. **Nessun marchio registrato**: niente nomi commerciali nei nomi di file, struct, enum, preset, commenti o UI.

## 2. Struttura dei file

| Percorso | Responsabilità | Garanzie |
|----------|----------------|----------|
| `src/lib.rs` | Esporta tutti i moduli pubblici, aggiunge attributi `forbid` | `forbid(unsafe_code)` |
| `src/core_dsp_modules.rs` | Dichiara tutti i sottomoduli | Nessun codice di processo |
| `src/core_dsp_modules/filters.rs` | Biquad IIR (RBJ) e State‑Variable Filter TPT | `process()` zero‑alloc, sanitizzazione |
| `src/core_dsp_modules/zdf_filters.rs` | ZDF SVF con saturazione Newton‑Raphson, CombFilter, NaturalPhaseEq | `process()` zero‑alloc, test unitari |
| `src/core_dsp_modules/nonlinear_stages.rs` | Saturazione valvolare/trasformatore, Miller roll‑off, AC‑coupling | `process()` zero‑alloc, denormal flush |
| `src/core_dsp_modules/dynamics.rs` | RMS/Peak/True‑Peak, compressore, limiter, sidechain | `process()` zero‑alloc, clamp output |
| `src/core_dsp_modules/tape_physics.rs` | Simulazione nastro magnetico (bias, head bump, EQ curve) | `process()` zero‑alloc |
| `src/core_dsp_modules/fdn_reverb.rs` | Riverbero FDN 8/16 linee | `process()` zero‑alloc |
| `src/core_dsp_modules/acoustic_room.rs` | Sala acustica, prime riflessioni | `process()` zero‑alloc |
| `src/core_dsp_modules/spatial_3d.rs` | Posizionamento 3D, crossfeed | `process()` zero‑alloc |
| `src/core_dsp_modules/loudness_metering.rs` | LUFS ITU‑R BS.1770‑4, True‑Peak 4× | `process()` zero‑alloc |
| `src/core_dsp_modules/psychoacoustics.rs` | Curve isofoniche, mascheramento | `process()` zero‑alloc |
| `src/core_dsp_modules/resampler_bitdepth.rs` | Oversampling, dither TPDF | `process()` zero‑alloc |
| `src/core_dsp_modules/dsp_graph.rs` | Routing modulare zero‑allocazione | `process()` zero‑alloc |
| `src/core_dsp_modules/reference_profiles.rs` | Profili target hardware per validazione | Solo dati, nessuna alloc |
| `src/core_dsp_modules/*.rs` (altri) | Moduli ausiliari (pan, sottosistemi) | Stesse regole di sicurezza |

## 3. Flusso di un singolo campione

```
input(f64) → [modulo DSP] → output(f64)
   └─> sanitizzazione NaN/Inf → 0.0 se necessario
```

Ogni modulo implementa almeno:
- `fn configure(&mut self, ...)` (configurazione iniziale).
- `fn process(&mut self, input: f64) -> f64` (elaborazione per campione, senza allocazioni).
- `fn reset(&mut self)` (riporta lo stato a zero).

## 4. Gestione delle saturazioni e non‑linearità

Il core fornisce:
- `flush_denormal(x)` — azzera valori sotto `1e-28` o non finiti.
- `drive_with_unity_compensation(sample, drive, mode)` — saturazione con compensazione di unità di guadagno rispetto a 0 VU.
- `MillerRollOff` — roll‑off dinamico proporzionale al drive.
- `AcCoupling` — passa‑alto DC blocking a 1 polo.

## 5. Regole per i contributi

1. **Nessuna allocazione** nei percorsi `process()`.
2. **Nessuna chiamata `unwrap()` o `expect()`** nel thread audio; usare `if !x.is_finite() { reset(); return 0.0; }`.
3. **Tutti i parametri pubblici** devono essere documentati con commenti `///`.
4. **Test unitari obbligatori** per ogni modulo:
   - input zero → output zero.
   - NaN in → 0 out.
   - stabilità su diversi sample rate.
5. **Niente marchi registrati** nei nomi o commenti.

## 6. Qualità Gate (colori)

| Colore | Significato |
|--------|-------------|
| NERO   | Crash, panic, alloc in process, NaN non sanificato |
| ROSSO  | Formule errate, instabilità ZDF, silenzio non rispettato, marchi registrati |
| GIALLO | Manca test, UI scollegata, commenti mancanti |
| BIANCO | Pulito, pronto per test audio |
| VERDE  | 100% clippy, test passati, validatore PASS |

## 7. Esempio di modulo sicuro

```rust
#[derive(Clone, Copy, Debug, Default)]
pub struct SafeGain { gain: f64 }

impl SafeGain {
    pub fn new() -> Self { Self { gain: 1.0 } }
    pub fn set_gain(&mut self, g: f64) { self.gain = g.clamp(0.0, 10.0); }
    #[inline]
    pub fn process(&mut self, sample: f64) -> f64 {
        if !sample.is_finite() {
            return 0.0;
        }
        let out = sample * self.gain;
        if out.is_finite() { out } else { 0.0 }
    }
}
```

---
*Ultimo aggiornamento: $(date +%Y-%m-%d)*