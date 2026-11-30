# TODO — Rust_Dsp_Core (`core-dsp` — Collegato a `ROADMAP.md`)
Copyright (c) 2026 Alberto Gregorio Ferraris. All rights reserved.

- [ ] **v0.9:** Bonifica P0/P1 Parte B (`PitchShifter` COLA zero-alloc, `FdnReverb` Hadamard $1/\sqrt{8}$, `AcousticRoom`, `Spatial3d` ITD, `LoudnessEngine` ITU-1770-4, `WeightingFilter` IEC/ITU-468, `CompiledAudioGraph`, `Oversampler` polifase)
- [ ] **v0.9:** Re-export completo dei 46 moduli in `core-dsp/src/lib.rs` + Wavetable band-limited, YIN/pYIN Pitch Tracker e `AutoPhaseAligner`
- [ ] **v2.0:** Ottimizzazione SIMD (`f64x4`) ed offload GPU opzionale (`wgpu` / Vulkan Compute)

- [ ] **Modulo `feedback_matrix.rs` (`MultiResonatorBank`):** fino a 10 bande aggiungibili `[ResonatorBand; 10]` zero-alloc; per banda: **Pitch per Tonalità / Nota Musicale** (`C2..C6`, agganciabile a scale `music_theory.rs`) + **Shift in Centesimi di Tono (`±100 cents`, ore 12)** o `Tempo (0.05–50 ms)` con `Match/Link` tra bande, `Stereo Pan`, **3 Saturazioni** (`Clean f64` / `Warm Triode` / `Iron-Tape`) ed **EQ a 3 bande** (`HPF` + `Mid Bell [Hz + Gain]` + `LPF`); condivisi: `Feedback Volume` `-100%..+100%`, `Gate con isteresi`, **Banco Comune EQ 3 bande** e **LFO unico** (`Sine/Tri/Saw/Square/S&H/Random`, sync BPM/Hz).

- [ ] **Modulo `resynth_engine.rs` (Analisi & Risintesi Spettrale/Modale — Algoritmico `f64` + Neural/ONNX Worker):**
  - *Motore Algoritmico `f64` (zero-alloc real-time):* Banca additiva sinusoidale/armonica (`AdditiveBank` fino a 128 parziali `f64`), inseguimento inviluppo parziali e risonanze modali (`ModalResonatorBank`), morphing spettrale, formant shift e freeze timbrico senza modelli esterni.
  - *Motore Neurale/AI Offline (`NeuralResynthWorker`):* Interfaccia thread-safe offline per modelli DDSP/timbre-transfer `.onnx` (via `ort`/`candle`, mai nel callback `process()`) con caricamento su buffer pre-allocati per `Creative-Vibe` e `AI-Native DAW`.
- [ ] **Modulo `stem_splitter.rs` (De-Mix & Stem Separation — Algoritmico `f64` + Neural/ONNX Worker):**
  - *Motore Algoritmico `f64`:* (a) Real-Time HPSS (Harmonic-Percussive Source Separation) + coerenza di fase stereo STFT zero-alloc per `greg_mix_rebalance`; (b) Offline NMF (Non-Negative Matrix Factorization) + maschere di Wiener in Rust puro senza reti neurali.
  - *Motore Neurale/AI Offline (`NeuralDemixWorker`):* Esecuzione in background di modelli `.onnx` (es. HTDemucs/MDX-Net via `ort`/`candle`) per estrazione 4/6 stem (`Vocals`, `Drums`, `Bass`, `Guitar`, `Piano`, `Other`).

- [ ] **Estensione `music_theory.rs` (Enciclopedia Scale Europee, Etniche & Microtonali):** Aggiungere catalogo completo di scale Europee/Modali/Jazz, Etniche (Maqam Arabi, Raga Indiani, Pelog/Slendro, Hirajoshi/In-Sen, Flamenco, Gipsy/Ungherese, Bizantina), parser file `.scl` (Scala microtonale), temperamenti storici e `A4` tuning calibrabile.
- [ ] **Estensione `tempo_sync.rs` (Ritmi Euclidei, Poliritmi & Groove Engine):** Aggiungere quintine/settime (`5:4`, `7:4`), generatore di ritmi euclidei (`EuclideanRhythm`), poliritmi/polimetri complessi, Swing/MPC Groove quantizer e humanize deterministico.
- [ ] **Modulo `studio_track.rs` (Architettura Unificata Traccia, Bus & Canali):** Astrazione zero-alloc `StudioTrack` (`Audio`, `Instrument/MIDI`, `Aux/Bus`, `VCA`, `Master`), layout canali `Mono..7.1.2`, catena insert `dsp_graph` con PDC automatico e mandate pre/post-fader.
- [ ] **Modulo `automation_engine.rs` (Automazione Campione-Accurata):** Curve lineari, logaritmiche, Bezier e step campione-accurate prive di zipper noise.
- [ ] **Modulo `midi_processor.rs` (MIDI 2.0, Arpeggiatore & Chord Engine):** Routing eventi MIDI/MPE, arpeggiatore poliritmico e generatore di accordi/voicing collegati a `music_theory.rs` e `tempo_sync.rs`.
- [ ] **Modulo `time_stretch.rs` (Time-Stretch Audio & Loop Warping):** Compressione/espansione temporale indipendente dal pitch (ibrido WSOLA transienti + Phase-Vocoder tonale `f64`).
- [ ] **Modulo `bounce_engine.rs` (Offline Render, Track Freeze & Mastering Export):** Rendering faster-than-realtime con normalizzazione LUFS ITU-R BS.1770-4 e dithering TPDF/Noise-Shaped.

- [ ] **Motore Mastering-Grade `time_stretch.rs` & `polyphonic_pitch.rs` (Architettura Ibrida a 4 Stadi `f64`, zero-alloc real-time):**
  1. *Stadio 1 — Separazione Transienti/Tonale & Transient Relocation:* Isolamento transienti (HPSS + inviluppo) che vengono riposizionati nel tempo senza alcuna deformazione spettrale (zero smearing su batterie e consonanti).
  2. *Stadio 2 — Phase Vocoder con Vertical & Horizontal Phase-Locking (Laroche-Dolson):* Rilevamento picchi armonici, aggancio di fase verticale e orizzontale su finestra Kaiser (overlap 87.5% / 8x) per eliminare completamente l'effetto metallico/acquoso su polifonia e mix completi.
  3. *Stadio 3 — True-Envelope Formant Preservation:* Separazione cepstrale tra pitch e inviluppo formantico con controllo indipendente `Formant Shift (±12 st)` (zero effetto chipmunk).
  4. *Stadio 4 — Modalità Monofonica pYIN + TD-PSOLA:* Tracciamento sub-campione del periodo fondamentale per voce solista, basso e strumenti melodici con preservazione del vibrato naturale.

- [x] **Modulo `feedback_matrix.rs` (`MultiResonatorBank`) — Completo (VERDE):** fino a 10 bande `[ResonatorBand; 10]` zero-alloc; per banda: Pitch/Tonalità (`C2..C6`) + `cents_shift (±100 cents)` o `delay_ms (0.05..50 ms)`, `Match/Link` armonico/proporzionale tra bande; **3 Saturazioni** (`Clean`, `WarmTriode`, `IronTape`) con ADAA1 anti-aliasing; **EQ 3 bande** (`HPF` + `Mid Bell [Hz + Gain]` + `LPF`) per banda e `CommonEQ` condiviso; **Feedback** `-100%..+100%` con limiter morbido `ADAA1`, `DC Blocker`, **Gate** con isteresi (`gate_threshold`, `gate_hysteresis`), **LFO** singolo (`Sine/Tri/Saw/Square/S&H/Random`, sync BPM) su `Volume`, `Feedback`, `Filter Cutoff`, `Stereo Pan`. Implementazione DSP completa, zero-alloc, f64-only, `0.0 in → 0.0 out` a riposo, 0 heap allocazioni in `process()`. Build-core PASS, test-core PASS, clippy 0 warning, clap-signal-host 20/20 PASS.

- [ ] **Estensione `midi_processor.rs` (Smart Auto-Chord, Voice Leading & Strumming Engine):** Generazione accordi (triadi, estensioni 7/9/11/13, sus, drop voicings) agganciata a `music_theory.rs` (scale europee/etniche), voice leading automatico al rivolto più vicino, strumming delay e humanize velocity (riutilizzabile in plugin MIDI, synth `Creative-Vibe` e `AI-Native DAW`).
- [ ] **Modulo `arrangement_advisor.rs` (Telemetria Musicale & AI/LLM Arrangement/Mix Bridge):** Estrattore deterministico zero-alloc (`ArrangementSnapshot`: tonalità, progressione accordi, densità ritmica, mascheramento spettrale tra tracce, dinamica LUFS) + canale asincrono (mai nel thread audio) verso LLM locale/remoto per consigli pratici su arrangiamento, armonia e bilanciamento mix.
---

## Nuovi task prioritari (da integrare in ROADMAP Milestone 3)

- [ ] **Implementare `bitcrusher.rs`** – oversampling + quantizzatore TPDF/noise‑shaping per bit‑crushing e sample‑rate reduction.
- [ ] **Implementare `vocoder.rs`** – phase‑vocoder con pitch tracking e auto‑phase aligner.
- [ ] **Implementare `de_esser.rs`** – de‑esser spettrale basato su filtro ibrido + detector RMS/Peak.
- [ ] **Implementare `granular_synth.rs`** – banca granuli con jitter, windowing, overlap‑add zero‑alloc.
- [ ] **Implementare `ambisonics_bank.rs`** – encode/decode ambisonic 1° ordine (B‑format) per spatializzazione.
- [ ] **Implementare `u_net_demix.rs`** – worker ONNX (ort/candle) per U‑Net stem separation (4/6 stem) offline; interfaccia thread‑safe `NeuralDemixWorker`.
- [ ] **Completare re‑export dei 49 moduli in `lib.rs`** + wavetable band‑limited, YIN/pYIN pitch tracker, `AutoPhaseAligner`.
- [ ] **Ottimizzazione SIMD (`f64x4`)** ed offload GPU opzionale (`wgpu` / Vulkan Compute).
- [ ] **Estendere `feedback_matrix.rs` (`MultiResonatorBank`)** fino a 10 bande zero‑alloc con pitch per nota, shift ±100 cent, tempo‑sync, stereo pan, 3 saturazioni (Clean/Warm Triode/Iron‑Tape), EQ 3 bande per banda + CommonEQ, LFO singolo sync BPM/Hz.
- [ ] **Modulo `resynth_engine.rs`** – motore algoritmico additivo/modale + worker neurale ONNX (DDSP/timbre‑transfer) offline.
- [ ] **Modulo `stem_splitter.rs`** – HPSS real‑time + NMF offline + `NeuralDemixWorker` per HTDemucs/MDX‑Net.
- [ ] **Estensione `music_theory.rs`** – catalogo scale europee/etniche/microtonali, parser `.scl`, temperamenti storici, A4 calibrabile.
- [ ] **Estensione `tempo_sync.rs`** – ritmi euclidei, poliritmi/polimetri complessi, swing/MPC groove quantizer, humanize deterministico.
- [ ] **Estensione `midi_processor.rs`** – smart auto‑chord, voice leading, strumming engine agganciato a `music_theory.rs`.
- [ ] **Modulo `arrangement_advisor.rs`** – telemetria musicale zero‑alloc + canale async verso LLM per consigli arrangiamento/mix.

---

> **Nota**: questi task vanno inseriti nella `ROADMAP.md` sotto **Milestone 3 — Integrazione Suite** e monitorati nel `STATE.md`.- [ ] **Modulo `multiband_crossover.rs` (Motore Crossover Dinamico Analog & Digital/Linear-Phase):** Supporta sia topologie analogiche (6/12/18/24 dB/oct + saturazione per banda) sia digitali da mastering (LR fino a 96 dB/oct + Linear-Phase FIR a somma piatta), con modulazione dinamica dei tagli e compensazione PDC per banda.
- [ ] **Modulo `acoustic_room_modeler.rs` (`UniversalAcousticEngine` per Audio Pro, Sound Design & Videogiochi):** Motore acustico fisico 3D completo in puro Rust `f64` (`#![forbid(unsafe_code)]`):
  - *Geometria Arbitraria:* Mesh poligonali 3D complesse (cupole, grotte, chiese, boschi, canyon, corridoi curvi, colonne e ostacoli mobili).
  - *Materiali Fisici & Fantascientifici Programmabili:* Profili a 10 bande d'ottava per assorbimento, scattering/diffusione, trasmissione/occlusione dietro pareti, oltre a materiali creativi programmabili (riflessione risonante `> 1.0`, dispersione, pitch-shift al rimbalzo).
  - *Atmosfera & Game Audio Real-Time:* Aria configurabile (temperatura, umidità, velocità del suono per ambienti terrestri, subacquei o alieni), sorgenti/listener mobili con Doppler, diffrazione sugli spigoli e uscita Stereo / Binaurale / Surround / Ambisonics.
  - *Dual-Stage Zero-Alloc:* Ray-tracing stocastico + Image-Source off-process che sintetizza IR `f64` + parametri FDN eseguiti in real-time senza allocazioni in `process()`.
