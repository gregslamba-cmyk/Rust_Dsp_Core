# Core‑DSP — CATALOGO

Elenco dei moduli implementati in `src/core_dsp_modules/` con funzioni principali e parametri chiave.

| File | Funzione principale | Strutture / Funzioni esportate | Parametri chiave |
|------|---------------------|------------------------------|------------------|
| `filters.rs` | Biquad IIR (RBJ) & State‑Variable Filter (SVF) TPT | `Biquad<T>`, `SvfFilter<T>`, `FilterType` | `frequency`, `q`, `gain_db`, `filter_type` |
| `zdf_filters.rs` | Zero‑Delay Feedback SVF con saturazione `tanh`, CombFilter, NaturalPhaseEq | `ZdfSvf`, `CombFilter<DELAY>`, `NaturalPhaseEq` | `sample_rate`, `frequency`, `q`, `gain_db`, `non_linearity`, `delay_ms`, `feedback`, `feedforward`, `damping` |
| `nonlinear_stages.rs` | Saturazione valvolare/trasformatore, Miller roll‑off, AC‑coupling | `flush_denormal`, `drive_with_unity_compensation`, `MillerRollOff`, `AcCoupling`, `NonlinearMode` | `drive`, `mode`, `sample_rate`, `cutoff_hz` |
| `dynamics.rs` | Rilevatori RMS/Peak/True‑Peak, compressore, limiter, sidechain | `RmsDetector`, `PeakDetector`, `Compressor`, `Limiter`, `Sidechain` | `threshold`, `ratio`, `attack`, `release`, `knee`, `sidechain_hpf` |
| `tape_physics.rs` | Simulazione nastro magnetico (bias, head bump, EQ NAB/CCIR) | `TapePhysics`, `TapeSpeed`, `BiasCurve` | `speed_ips`, `bias_level`, `eq_curve`, `wow`, `flutter` |
| `fdn_reverb.rs` | Feedback Delay Network 8/16 linee, matrice Hadamard | `FdnReverb` | `decay`, `diffusion`, `damping`, `size`, `modulation` |
| `acoustic_room.rs` | Prime riflessioni geometriche, ITD/ILD biaurali | `AcousticRoom` | `room_size`, `absorption`, `source_pos`, `listener_pos` |
| `spatial_3d.rs` | Posizionamento 3D, crossfeed | `Spatial3d` | `azimuth`, `elevation`, `distance`, `crossfeed_level` |
| `loudness_metering.rs` | LUFS Momentary/Short‑Term/Integrated, True‑Peak 4× | `LoudnessMeter` | `integration_time`, `gate` |
| `psychoacoustics.rs` | Curve isofoniche Fletcher‑Munson, mascheramento | `IsoPhone` | `spl`, `weighting` |
| `resampler_bitdepth.rs` | Oversampling 2×/4×/8×, dither TPDF/noise‑shaping | `Oversampler`, `Dither` | `factor`, `bit_depth` |
| `dsp_graph.rs` | Motore di routing modulare zero‑alloc | `DspGraph`, `Node`, `Edge` | `nodes`, `edges` |
| `reference_profiles.rs` | Profili target hardware (THD H2‑H5, attack/release, crosstalk) | `ReferenceProfile` | `profile_name`, `params` |
| `transformer_hysteresis.rs` | Isteresi nucleo ferromagnetico (Jiles‑Atherton) | `TransformerHysteresis` | `core_material`, `flux_density` |
| `psu_sag.rs` | Caduta tensione alimentazione (power‑supply sag) | `PsuSag` | `voltage_drop`, `recovery_time` |
| `console_mixer.rs` | Sommatore console multi‑canale con crosstalk | `ConsoleMixer` | `num_channels`, `crosstalk_db`, `headroom` |
| `analog_variance.rs` | Variazioni casuali analogiche (drift, noise) | `AnalogVariance` | `drift_rate`, `noise_floor` |
| `component_models.rs` | Modelli componenti discreti (resistori, condensatori) | `ResistorModel`, `CapacitorModel` | `tolerance`, `temperature_coeff` |
| `delay_lines.rs` | Linee di ritardo a precisione frazionaria | `FractionalDelay` | `delay_samples`, `interpolation` |
| `linear_phase_fir.rs` | FIR lineari a fase costante per EQ chirurgici | `LinearPhaseFir` | `taps`, `window_type` |
| `loudness_rider.rs` | Rider automatico per LUFS target | `LoudnessRider` | `target_lufs`, `attack`, `release` |
| `metering.rs` | Meter VU, PPM, True‑Peak, spettro | `VuMeter`, `PpmMeter`, `SpectrumMeter` | `ballistics`, `range_db` |
| `mix_mastering_fx.rs` | FX mastering (stereo width, harmonic exciter) | `StereoWidth`, `HarmonicExciter` | `width`, `drive`, `frequency` |
| `modulation_engine.rs` | LFO, envelope, random, sequencer | `Lfo`, `Envelope`, `RandomMod`, `Sequencer` | `rate`, `depth`, `shape` |
| `mpc_sampler_engine.rs` | Motore campionatore stile MPC | `MpcSampler` | `samples`, `pads`, `slice_mode` |
| `music_theory.rs` | Scale, accordi, quantizzazione pitch | `Scale`, `Chord`, `Quantizer` | `root`, `scale_type`, `chord_type` |
| `neural_capture.rs` | Capture neurale di hardware (placeholder) | `NeuralCapture` | `model`, `latency` |
| `onnx_inference.rs` | Interprete ONNX minimale pure‑Rust, zero‑alloc in `process` | `Model`, `Graph`, `Node`, `Tensor`, `OpType`, `ModelConfig` | `input_shape`, `output_shape`, `model` |
| `pitch_shifter.rs` | Pitch shifter granulare / phase‑vocoder | `PitchShifter` | `semitones`, `formant_preserve` |
| `spectral_analyzer.rs` | Analizzatore spettrale FFT | `SpectralAnalyzer` | `fft_size`, `overlap`, `window` |
| `spectral_restoration.rs` | De‑noise, de‑reverb spettrale | `SpectralRestoration` | `threshold`, `reduction` |
| `sub_harmonic_synth.rs` | Generatore sub‑armonico | `SubHarmonicSynth` | `fundamental`, `harmonics` |
| `surgical_eq.rs` | EQ chirurgico multi‑banda, M/S, Dynamic EQ | `SurgicalEq` | `bands`, `dynamic_threshold`, `ms_mode` |
| `tempo_sync.rs` | Sincronizzazione tempo host, delay sync | `TempoSync` | `bpm`, `division`, `swing` |
| `vari_mu.rs` | Compressore valvolare a transconduttanza variabile | `VariMuComp` | `threshold`, `ratio`, `attack`, `release`, `tube_bias` |
| `transient_splitter.rs` | Splitter transitori / sustain | `TransientSplitter` | `threshold`, `attack`, `release` |
| `transport_timeline.rs` | Timeline trasporto per host DAW | `TransportTimeline` | `position`, `loop`, `markers` |
| `disk_streamer.rs` | Streaming da disco per campioni lunghi | `DiskStreamer` | `buffer_size`, `preload` |
| `synth_engine/` | Sottomoduli synth (oscillatori, filtri, envelope) | vedi cartella | – |
## Moduli mancanti da implementare

| File | Funzione principale | Strutture / Funzioni esportate | Parametri chiave |
|------|---------------------|------------------------------|------------------|
| `bitcrusher.rs` | Anti‑aliasing Oversampling + Quantizer TPDF/noise‑shaping | `BitCrusher`, `QuantizeTPDF` | `factor`, `bit_depth`, `oversample_factor` |
| `vocoder.rs` | Phase vocoder / Vocal processing | `Vocoder`, `PitchTracker`, `AutoPhaseAligner` | `sample_rate`, `formant`, `pitch_range` |
| `de_esser.rs` | De‑essering spettrale | `DeEsser`, `SibilanceCutoff` | `cutoff_hz`, `threshold_db` |
| `granular_synth.rs` | Granular synthesis (grains, jitter) | `GranularBank`, `JitterRate` | `rate`, `window_size`, `overlap` |
| `ambisonics_bank.rs` | Encoding/decoding ambisonic 1° ordine | `AmbisonicEncode`, `AmbisonicDecode` | `radius`, `format` |
| `u_net_demix.rs` | Neural U‑Net demixing (offline ONNX) | `UnetDemix`, `InputStems`, `OutputStems` | `input_channels`, `batch_size` |
| `onnx_inference.rs` | Interprete ONNX minimale pure‑Rust, zero‑alloc in `process` | `Model`, `Graph`, `Node`, `Tensor`, `OpType`, `ModelConfig` | `input_shape`, `output_shape`, `model` |

---

### Roadmap aggiornata (Milestone 3)

- **Implementare demistoria con U‑Net (separazione vocali, battere, bassa, ecc.) e worker ONNX via ort/candle.**

---

*Il core è pronto per costruire qualsiasi plugin audio.*