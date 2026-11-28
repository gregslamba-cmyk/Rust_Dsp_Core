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
