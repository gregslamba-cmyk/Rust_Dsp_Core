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
