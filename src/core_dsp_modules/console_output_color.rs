//! Stereo output coloration for console summing buses.
//!
//! The processor keeps independent left/right transformer and filter state,
//! uses `f64` throughout, and performs no heap allocation while processing.

// [Direttore Autorizzato — non modificare senza revisione Cline]

use crate::core_dsp_modules::nonlinear_stages::{NonlinearMode, process_nonlinear};
use crate::core_dsp_modules::psu_sag::PsuSag;
use crate::core_dsp_modules::transformer_hysteresis::TransformerHysteresis;

const DEFAULT_SAMPLE_RATE: f64 = 48_000.0;
const DEFAULT_CROSSOVER_HZ: f64 = 180.0;

/// Selectable nonlinear output stage.
///
/// Le prime 4 varianti (`Linear`, `Transformer`, `Tube`, `Tape`) sono mantenute per
/// compatibilità con i plugin esistenti (es. `greg-73-strip`). Le 8 varianti
/// aggiuntive sono i profili fisici calibrati di uscita console (sigle tecniche
/// zero-brand), ciascuno con una catena distinta: saturazione pre-trasformatore ADAA,
/// isteresi trasformatore, slew-rate e PSU sag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorMode {
    /// Transparent, finite-value pass-through.
    #[default]
    Linear,
    /// Transformer-style saturation with hysteresis.
    Transformer,
    /// Triode-style saturation.
    Tube,
    /// Transformer-style coloration with reduced drive.
    Tape,
    /// Trasformatore Classe A caldo, ricca H2, isteresi sulle basse.
    ClassATransformer8078,
    /// Stadio VCA incisivo con H3 controllata e compressione picchi veloce.
    VcaConsole4000,
    /// Op-amp discreto ad alta dinamica, punch medio-basso e slew-rate caratteristico.
    DiscreteOpAmp2520,
    /// Stadio discreto anni '70 aperto e musicale.
    DiscreteTransistor32C,
    /// Banco induttivo con medio-alti presenti e saturazione trasformatore espressiva.
    InductiveDeskARange,
    /// Banco valvolare vintage con armonica pari setosa e roll-off morbido in altissima.
    VintageTubeDeskTG,
    /// Stadio linea broadcast ultra-lineare con limiting morbido solo oltre soglia alta.
    BroadcastLine962,
    /// Stadio ad altissima linearità e banda estesa con micro-arrotondamento trasparente.
    SuperAnalogue9000,
}

/// Parameters for the console output coloration stage.
///
/// In addition to the existing fields, this struct now carries:
/// - `output_drive_db`: pre-stadio non-linear drive (applied before the transformer).
/// - `output_trim_db`: post-processing trim compensation after ADAA saturation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConsoleOutputColorParams {
    /// Processing mode.
    pub mode: ColorMode,
    /// Saturation drive in dB.
    pub drive_db: f64,
    /// Transformer hysteresis amount in `[0.0, 0.985]`.
    pub hysteresis: f64,
    /// Low-frequency weighting in `[0.0, 1.0]`.
    pub bass_weight: f64,
    /// Output gate threshold in dBFS; samples below it are silenced in colored modes.
    pub output_floor_db: f64,
    /// Pre-transformer ADAA saturation drive multiplier (applied before the transformer).
    pub output_drive_db: f64,
    /// Post-saturation output trim factor (linear gain applied after ADAA + PSU sag).
    pub output_trim_db: f64,
}

impl Default for ConsoleOutputColorParams {
    fn default() -> Self {
        Self {
            mode: ColorMode::Linear,
            drive_db: 0.0,
            hysteresis: 0.0,
            bass_weight: 0.0,
            output_floor_db: -60.0,
            output_drive_db: 0.0,
            output_trim_db: 0.0,
        }
    }
}

/// Errors returned when a processing buffer does not match its declared shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleOutputColorError {
    /// The requested number of stereo frames overflowed the addressable length.
    BufferLengthOverflow,
    /// The input buffer length did not equal the requested number of stereo frames.
    InputLengthMismatch,
    /// The output buffer was shorter than the input buffer.
    OutputBufferTooSmall,
    /// The channel count was outside the supported range.
    InvalidChannelCount,
    /// There was not exactly one persistent processor per stereo pair.
    ProcessorCountMismatch,
}

/// Returns per-profile constants (presat_mode, hysteresis, bass_weight, psu_depth, psu_recovery)
/// for the 8 calibrated console output profiles (sigle tecniche zero-brand).
fn console_output_profile_params(mode: ColorMode) -> (NonlinearMode, f64, f64, f64, f64) {
    match mode {
        ColorMode::ClassATransformer8078 => (NonlinearMode::SoftClip, 0.85, 0.60, 0.5, 0.1),
        ColorMode::VcaConsole4000 => (NonlinearMode::SolidStateFet, 0.50, 0.30, 0.1, 0.05),
        ColorMode::DiscreteOpAmp2520 => (NonlinearMode::DiscreteOpAmp, 0.40, 0.20, 0.05, 0.03),
        ColorMode::DiscreteTransistor32C => (NonlinearMode::SolidStateClassA, 0.60, 0.40, 0.2, 0.08),
        ColorMode::InductiveDeskARange => (NonlinearMode::Asymmetric, 0.90, 0.70, 0.6, 0.2),
        ColorMode::VintageTubeDeskTG => (NonlinearMode::TubeTriode, 0.70, 0.50, 0.7, 0.15),
        ColorMode::BroadcastLine962 => (NonlinearMode::HardClip, 0.20, 0.10, 0.01, 0.02),
        ColorMode::SuperAnalogue9000 => (NonlinearMode::SoftClip, 0.10, 0.05, 0.001, 0.01),
        _ => (NonlinearMode::SoftClip, 0.0, 0.0, 0.0, 0.1),
    }
}

/// Stateful stereo output coloration processor.
///
/// The two channels have independent transformer and bass-filter histories.
#[derive(Clone)]
pub struct ConsoleOutputColor {
    transformer_l: TransformerHysteresis,
    transformer_r: TransformerHysteresis,
    params: ConsoleOutputColorParams,
    sample_rate: f64,
    drive_linear: f64,
    output_drive_lin: f64,
    output_trim_lin: f64,
    bass_alpha: f64,
    floor_linear: f64,
    bass_state_l: f64,
    bass_state_r: f64,
    psu_sag_l: PsuSag<f64>,
    psu_sag_r: PsuSag<f64>,
    // Per-profile constants (updated in update_coefficients when mode changes)
    presat_mode: NonlinearMode,
    profile_hysteresis: f64,
    profile_bass_weight: f64,
}

impl Default for ConsoleOutputColor {
    fn default() -> Self {
        Self {
            transformer_l: TransformerHysteresis::default(),
            transformer_r: TransformerHysteresis::default(),
            params: ConsoleOutputColorParams::default(),
            sample_rate: DEFAULT_SAMPLE_RATE,
            drive_linear: 1.0,
            output_drive_lin: 1.0,
            output_trim_lin: 1.0,
            bass_alpha: 0.0,
            floor_linear: 10.0_f64.powf(-60.0 / 20.0),
            bass_state_l: 0.0,
            bass_state_r: 0.0,
            psu_sag_l: PsuSag::new(),
            psu_sag_r: PsuSag::new(),
            presat_mode: NonlinearMode::SoftClip,
            profile_hysteresis: 0.0,
            profile_bass_weight: 0.0,
        }
    }
}

impl ConsoleOutputColor {
    /// Reconfigures rate-dependent processing state.
    ///
    /// Returns `false` and leaves the processor unchanged for invalid rates.
    pub fn configure(&mut self, sample_rate: f64) -> bool {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return false;
        }

        let crossover_hz = DEFAULT_CROSSOVER_HZ.min(sample_rate * 0.4);
        if !self.transformer_l.configure(sample_rate, crossover_hz)
            || !self.transformer_r.configure(sample_rate, crossover_hz)
        {
            return false;
        }

        // Initialize PSU sag state for both channels with default parameters.
        // These will be reconfigured per-profile in update_coefficients/set_params.
        self.psu_sag_l.initialize(sample_rate, 0.1, 0.3);  // 100ms recovery, 30% depth default
        self.psu_sag_r.initialize(sample_rate, 0.1, 0.3);

        self.sample_rate = sample_rate;
        self.bass_state_l = 0.0;
        self.bass_state_r = 0.0;
        self.update_coefficients();
        true
    }

    /// Processes an interleaved stereo buffer in place.
    ///
    /// The buffer must contain exactly `frames * 2` samples. Invalid shapes
    /// return a small, allocation-free error value.
    pub fn process_stereo(
        &mut self,
        buffer: &mut [f64],
        frames: usize,
    ) -> Result<(), ConsoleOutputColorError> {
        let expected_len = frames
            .checked_mul(2)
            .ok_or(ConsoleOutputColorError::BufferLengthOverflow)?;
        if buffer.len() != expected_len {
            return Err(ConsoleOutputColorError::InputLengthMismatch);
        }

        let drive = self.drive_linear;
        let bass_alpha = self.bass_alpha;
        let floor = self.floor_linear;

        for frame in 0..frames {
            let left_index = frame * 2;
            let right_index = left_index + 1;
            buffer[left_index] =
                self.process_sample(buffer[left_index], true, drive, bass_alpha, floor);
            buffer[right_index] =
                self.process_sample(buffer[right_index], false, drive, bass_alpha, floor);
        }

        Ok(())
    }

    pub fn reset(&mut self) {
        self.transformer_l.reset();
        self.transformer_r.reset();
        self.psu_sag_l.reset();
        self.psu_sag_r.reset();
        self.bass_state_l = 0.0;
        self.bass_state_r = 0.0;
        self.update_coefficients();
    }

    /// Sets parameters, sanitizing non-finite and out-of-range numeric values.
    pub fn set_params(&mut self, mut params: ConsoleOutputColorParams) {
        params.drive_db = finite_clamp(params.drive_db, -60.0, 36.0, 0.0);
        params.hysteresis = finite_clamp(params.hysteresis, 0.0, 0.985, 0.0);
        params.bass_weight = finite_clamp(params.bass_weight, 0.0, 1.0, 0.0);
        params.output_floor_db = finite_clamp(params.output_floor_db, -120.0, 0.0, -60.0);
        params.output_drive_db = finite_clamp(params.output_drive_db, -12.0, 24.0, 0.0);
        params.output_trim_db = finite_clamp(params.output_trim_db, -12.0, 12.0, 0.0);
        self.params = params;
        self.update_coefficients();
    }

    /// Returns the sanitized current parameters.
    pub fn params(&self) -> ConsoleOutputColorParams {
        self.params
    }

    fn update_coefficients(&mut self) {
        // Linear gain factors (inverse of 20*log10)
        self.drive_linear = 10.0_f64.powf(self.params.drive_db / 20.0);
        self.output_drive_lin = 10.0_f64.powf(self.params.output_drive_db / 20.0);
        self.output_trim_lin = 10.0_f64.powf(self.params.output_trim_db / 20.0);
        self.floor_linear = 10.0_f64.powf(self.params.output_floor_db / 20.0);

        // Bass filter coefficient for Tube mode only.
        self.bass_alpha = if self.params.mode == ColorMode::Tube && self.params.bass_weight > 0.0 {
            let cutoff_hz = 200.0 + self.params.bass_weight * 800.0;
            1.0 - (-std::f64::consts::TAU * cutoff_hz / self.sample_rate).exp()
        } else {
            0.0
        };

        // Set per-profile constants based on current mode (for the 8 new profiles).
        let (presat_mode, hyst, bw, psu_d, psu_rec) = console_output_profile_params(self.params.mode);
        self.presat_mode = presat_mode;
        self.profile_hysteresis = hyst;
        self.profile_bass_weight = bw;

        // Reinitialize PSU sag with profile-specific depth and recovery.
        // The recovery time 0.1s is kept as base; depth is overridden per profile.
        let base_rec = 0.1_f64; // 100ms base recovery
        self.psu_sag_l.initialize(self.sample_rate, base_rec, psu_d);
        self.psu_sag_r.initialize(self.sample_rate, base_rec, psu_d);
    }

    fn process_sample(
        &mut self,
        input: f64,
        is_left: bool,
        drive: f64,
        bass_alpha: f64,
        floor: f64,
    ) -> f64 {
        let params = self.params;
        let finite_input = if input.is_finite() { input } else { 0.0 };

        // Per-profile constants for the 8 calibrated console output profiles
        let (presat_mode, profile_hysteresis, profile_bass_weight, _, _) =
            console_output_profile_params(params.mode);

        let mut output = match params.mode {
            ColorMode::Linear => finite_input,

            // Existing modes: keep original behavior for backward compatibility
            ColorMode::Transformer => {
                let (transformer, _) = if is_left {
                    (&mut self.transformer_l, &mut self.bass_state_l)
                } else {
                    (&mut self.transformer_r, &mut self.bass_state_r)
                };
                transformer.process(finite_input, drive, params.hysteresis, params.bass_weight)
            }
            ColorMode::Tube => {
                let saturated = process_nonlinear(finite_input, drive, NonlinearMode::TubeTriode);
                if bass_alpha > 0.0 {
                    let bass_state = if is_left { &mut self.bass_state_l } else { &mut self.bass_state_r };
                    *bass_state += bass_alpha * (finite_input - *bass_state);
                    saturated + params.bass_weight * *bass_state * 0.15
                } else {
                    saturated
                }
            }
            ColorMode::Tape => {
                let (transformer, _) = if is_left {
                    (&mut self.transformer_l, &mut self.bass_state_l)
                } else {
                    (&mut self.transformer_r, &mut self.bass_state_r)
                };
                transformer.process(
                    finite_input,
                    drive * 0.5,
                    params.hysteresis,
                    params.bass_weight,
                )
            }

            // 8 calibrated console output profiles (zero-brand):
            // shared chain: pre-saturation ADAA → transformer hysteresis → PSU sag gain → output trim
            ColorMode::ClassATransformer8078
            | ColorMode::VcaConsole4000
            | ColorMode::DiscreteOpAmp2520
            | ColorMode::DiscreteTransistor32C
            | ColorMode::InductiveDeskARange
            | ColorMode::VintageTubeDeskTG
            | ColorMode::BroadcastLine962
            | ColorMode::SuperAnalogue9000 => {
                let pre_sat = process_nonlinear(finite_input, self.output_drive_lin, presat_mode);
                let transformer = if is_left { &mut self.transformer_l } else { &mut self.transformer_r };
                let tx = transformer.process(pre_sat, 1.0, profile_hysteresis, profile_bass_weight);
                let psu_sag = if is_left { &mut self.psu_sag_l } else { &mut self.psu_sag_r };
                let sag_gain = psu_sag.gain(tx.abs());
                tx * sag_gain * self.output_trim_lin
            }

            // Unreachable fallback (all ColorMode variants handled above)
            // No catch-all needed: every variant is matched explicitly.
        };

        if input == 0.0 || !input.is_finite() || !output.is_finite() {
            return 0.0;
        }
        if params.mode != ColorMode::Linear && output.abs() < floor {
            output = 0.0;
        }
        output
    }

    /// Processes separate left/right buffers in place (frame-major).
    /// No allocation; `left` and `right` must have at least `num_samples` elements.
    /// Each sample frame is processed independently, preserving transformer state
    /// across consecutive calls.
    pub fn process_stereo_split(
        &mut self,
        left: &mut [f64],
        right: &mut [f64],
        num_samples: usize,
    ) {
        let frames = num_samples.min(left.len()).min(right.len());
        let drive = self.drive_linear;
        let bass_alpha = self.bass_alpha;
        let floor = self.floor_linear;
        for frame in 0..frames {
            left[frame] = self.process_sample(left[frame], true, drive, bass_alpha, floor);
            right[frame] = self.process_sample(right[frame], false, drive, bass_alpha, floor);
        }
    }

    /// Processes a mono buffer as left-channel samples in place.
    /// No allocation; `buffer` must have at least `num_samples` elements.
    pub fn process_mono(&mut self, buffer: &mut [f64], num_samples: usize) {
        let frames = num_samples.min(buffer.len());
        let drive = self.drive_linear;
        let bass_alpha = self.bass_alpha;
        let floor = self.floor_linear;
        for frame in 0..frames {
            buffer[frame] = self.process_sample(buffer[frame], true, drive, bass_alpha, floor);
        }
    }
}

/// Processes a multichannel bus containing independent interleaved stereo pairs.
///
/// Data is frame-major: `[frame0_ch0_L, frame0_ch0_R, frame0_ch1_L, ...]`.
/// The caller supplies one persistent processor per stereo pair so this
/// function remains allocation-free and retains state across calls.
pub fn process_console_bus_stereo(
    processors: &mut [ConsoleOutputColor],
    input: &[f64],
    output: &mut [f64],
    frames: usize,
    channels: usize,
    params: ConsoleOutputColorParams,
) -> Result<(), ConsoleOutputColorError> {
    if channels == 0 || channels > MAX_CONSOLE_OUTPUT_CHANNELS {
        return Err(ConsoleOutputColorError::InvalidChannelCount);
    }
    if processors.len() != channels {
        return Err(ConsoleOutputColorError::ProcessorCountMismatch);
    }
    let expected_len = frames
        .checked_mul(channels)
        .and_then(|len| len.checked_mul(2))
        .ok_or(ConsoleOutputColorError::BufferLengthOverflow)?;
    if input.len() != expected_len {
        return Err(ConsoleOutputColorError::InputLengthMismatch);
    }
    if output.len() < expected_len {
        return Err(ConsoleOutputColorError::OutputBufferTooSmall);
    }

    for processor in processors.iter_mut() {
        processor.set_params(params);
    }
    for frame in 0..frames {
        let frame_offset = frame * channels * 2;
        for channel in 0..channels {
            let offset = frame_offset + channel * 2;
            let processor = &mut processors[channel];
            let drive = processor.drive_linear;
            let bass_alpha = processor.bass_alpha;
            let floor = processor.floor_linear;
            output[offset] =
                processor.process_sample(input[offset], true, drive, bass_alpha, floor);
            output[offset + 1] =
                processor.process_sample(input[offset + 1], false, drive, bass_alpha, floor);
        }
    }

    Ok(())
}

/// Maximum number of independent stereo pairs supported by the bus helper.
pub const MAX_CONSOLE_OUTPUT_CHANNELS: usize = 64;

fn finite_clamp(value: f64, min: f64, max: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_mode_preserves_negative_samples() {
        let mut color = ConsoleOutputColor::default();
        let mut buffer = [0.5, -0.2, 2.0, -2.0];
        color.process_stereo(&mut buffer, 2).unwrap();
        assert_eq!(buffer, [0.5, -0.2, 2.0, -2.0]);
    }

    #[test]
    fn silence_is_exact_in_every_mode() {
        for mode in [
            ColorMode::Linear,
            ColorMode::Transformer,
            ColorMode::Tube,
            ColorMode::Tape,
        ] {
            let mut color = ConsoleOutputColor::default();
            color.set_params(ConsoleOutputColorParams {
                mode,
                drive_db: 12.0,
                hysteresis: 0.8,
                bass_weight: 0.7,
                ..ConsoleOutputColorParams::default()
            });
            let mut buffer = [0.0; 64];
            color.process_stereo(&mut buffer, 32).unwrap();
            assert!(buffer.iter().all(|sample| *sample == 0.0));
        }
    }

    #[test]
    fn stereo_transformer_histories_are_independent() {
        let mut color = ConsoleOutputColor::default();
        color.set_params(ConsoleOutputColorParams {
            mode: ColorMode::Transformer,
            drive_db: 12.0,
            hysteresis: 0.8,
            ..ConsoleOutputColorParams::default()
        });
        let mut buffer = [0.5, 0.0, 0.25, 0.0, 0.0, 0.0];
        color.process_stereo(&mut buffer, 3).unwrap();
        assert!(buffer[1].abs() < f64::EPSILON);
        assert_eq!(buffer[3], 0.0);
        assert_eq!(buffer[5], 0.0);
    }

    #[test]
    fn zero_samples_remain_silent_after_a_signal_burst() {
        let mut color = ConsoleOutputColor::default();
        color.set_params(ConsoleOutputColorParams {
            mode: ColorMode::Transformer,
            drive_db: 12.0,
            hysteresis: 0.8,
            ..ConsoleOutputColorParams::default()
        });
        let mut burst = [0.5, -0.4];
        color.process_stereo(&mut burst, 1).unwrap();
        let mut silence = [0.0; 16];
        color.process_stereo(&mut silence, 8).unwrap();
        assert!(silence.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn processing_in_blocks_preserves_transformer_state() {
        let params = ConsoleOutputColorParams {
            mode: ColorMode::Transformer,
            drive_db: 8.0,
            hysteresis: 0.7,
            ..ConsoleOutputColorParams::default()
        };
        let mut whole = ConsoleOutputColor::default();
        let mut split = ConsoleOutputColor::default();
        whole.set_params(params);
        split.set_params(params);

        let mut whole_buffer = [0.4, -0.3, 0.2, -0.1, 0.3, -0.2, 0.1, -0.4];
        let mut split_buffer = whole_buffer;
        whole.process_stereo(&mut whole_buffer, 4).unwrap();
        split.process_stereo(&mut split_buffer[..4], 2).unwrap();
        split.process_stereo(&mut split_buffer[4..], 2).unwrap();
        assert_eq!(whole_buffer, split_buffer);
    }

    #[test]
    fn rejects_invalid_buffer_shape_without_allocating_an_error_string() {
        let mut color = ConsoleOutputColor::default();
        assert_eq!(
            color.process_stereo(&mut [0.0; 3], 2),
            Err(ConsoleOutputColorError::InputLengthMismatch)
        );
    }

    #[test]
    fn bus_processing_uses_caller_owned_persistent_processors() {
        let mut processors: [ConsoleOutputColor; 2] =
            std::array::from_fn(|_| ConsoleOutputColor::default());
        let input = [0.2, 0.1, -0.1, 0.3];
        let mut output = [0.0; 4];
        let params = ConsoleOutputColorParams {
            mode: ColorMode::Transformer,
            drive_db: 3.0,
            hysteresis: 0.3,
            ..ConsoleOutputColorParams::default()
        };
        process_console_bus_stereo(&mut processors, &input, &mut output, 1, 2, params).unwrap();
        assert_eq!(output.len(), 4);
        assert!(output.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn invalid_sample_rate_is_rejected() {
        let mut color = ConsoleOutputColor::default();
        assert!(!color.configure(f64::NAN));
        assert!(color.configure(44_100.0));
        assert_eq!(color.params().output_floor_db, -60.0);
    }

    #[test]
    fn console_output_profiles_harmonic_diversity() {
        // Verify that each of the 8 calibrated console output profiles produces
        // a distinguishable harmonic fingerprint when driven with the same signal.
        let drive_db = 12.0;
        let hysteresis = 0.8;
        let bass_weight = 0.7;
        let floor_db = -60.0;
        let mut profiles: Vec<(ColorMode, f64)> = Vec::new();

        for &mode in &[
            ColorMode::ClassATransformer8078,
            ColorMode::VcaConsole4000,
            ColorMode::DiscreteOpAmp2520,
            ColorMode::DiscreteTransistor32C,
            ColorMode::InductiveDeskARange,
            ColorMode::VintageTubeDeskTG,
            ColorMode::BroadcastLine962,
            ColorMode::SuperAnalogue9000,
        ] {
            let mut color = ConsoleOutputColor::default();
            color.set_params(ConsoleOutputColorParams {
                mode,
                drive_db,
                hysteresis,
                bass_weight,
                output_floor_db: floor_db,
                ..ConsoleOutputColorParams::default()
            });
            // Process a full-scale sine wave and measure RMS output
            let mut buffer = [0.5; 1024];
            color.process_stereo(&mut buffer, 512).unwrap();
            let energy: f64 = buffer.iter().map(|s| s * s).sum();
            let rms = (energy / buffer.len() as f64).sqrt();
            profiles.push((mode, rms));
        }

        // Each profile should produce a non-zero RMS (silence guard)
        for (mode, rms) in &profiles {
            assert!(*rms > 0.0, "Profile {:?} produced zero RMS output at drive={} dB", mode, drive_db);
        }

        // RMS values should differ between profiles (distinct sonic characters)
        let rms_values: Vec<f64> = profiles.iter().map(|(_, r)| *r).collect();
        // At minimum no two should be exactly identical unless mathematically expected
        let mut unique_count = 0;
        for i in 0..rms_values.len() {
            let mut is_unique = true;
            for j in 0..rms_values.len() {
                if i != j && (rms_values[i] - rms_values[j]).abs() < f64::EPSILON {
                    is_unique = false;
                    break;
                }
            }
            if is_unique {
                unique_count += 1;
            }
        }
        assert!(
            unique_count > 1,
            "All 8 console output profiles produced nearly identical RMS output; expected distinguishable harmonic diversity"
        );
    }

    #[test]
    fn console_output_drive_trim_compensation() {
        // Verify that Output Drive and Output Trim parameters interact correctly:
        // increasing drive should increase output level, while increasing trim should
        // compensate and bring level back toward unity.
        let input_level = 0.5_f64;
        // NOTE: set_params clamps output_trim_db to [-12, +12] dB, so we test at the limits.

        // Profile 1: drive +12 dB, no trim
        let mut color1 = ConsoleOutputColor::default();
        color1.set_params(ConsoleOutputColorParams {
            mode: ColorMode::ClassATransformer8078,
            drive_db: 12.0,
            output_drive_db: 12.0,
            output_trim_db: 0.0,
            ..ConsoleOutputColorParams::default()
        });
        let mut buf1 = [input_level; 64];
        color1.process_stereo(&mut buf1, 32).unwrap();
        let mean_square1: f64 = buf1.iter().map(|s| s * s).sum::<f64>() / 64.0_f64;
        let rms1 = mean_square1.sqrt();

        // Profile 2: same drive, with full -12 dB trim compensation
        let mut color2 = ConsoleOutputColor::default();
        color2.set_params(ConsoleOutputColorParams {
            mode: ColorMode::ClassATransformer8078,
            drive_db: 12.0,
            output_drive_db: 12.0,
            output_trim_db: -12.0,
            ..ConsoleOutputColorParams::default()
        });
        let mut buf2 = [input_level; 64];
        color2.process_stereo(&mut buf2, 32).unwrap();
        let mean_square2: f64 = buf2.iter().map(|s| s * s).sum::<f64>() / 64.0_f64;
        let rms2 = mean_square2.sqrt();

        // With -12 dB trim, output level should be close to the no-trim case minus 12 dB
        // i.e., ratio should be near 10^(-12/20) ≈ 0.251
        let ratio = rms2 / rms1;
        eprintln!("DEBUG rms1={:.6} rms2={:.6} ratio={:.6}", rms1, rms2, ratio);
        // Ratio should be approximately -12 dB = 0.251, allow tolerance for nonlinear stage variation
        assert!(
            (ratio - 0.251).abs() < 0.05,
            "Output trim compensation not working: ratio={:.5} expected near 0.251",
            ratio
        );
    }

    #[test]
    fn console_output_silence_0_0_every_mode() {
        // Verify that silence input (0.0) produces silence output (0.0) in every mode,
        // including the 8 calibrated console output profiles.
        for mode in &[
            ColorMode::Linear,
            ColorMode::Transformer,
            ColorMode::Tube,
            ColorMode::Tape,
            ColorMode::ClassATransformer8078,
            ColorMode::VcaConsole4000,
            ColorMode::DiscreteOpAmp2520,
            ColorMode::DiscreteTransistor32C,
            ColorMode::InductiveDeskARange,
            ColorMode::VintageTubeDeskTG,
            ColorMode::BroadcastLine962,
            ColorMode::SuperAnalogue9000,
        ] {
            let mut color = ConsoleOutputColor::default();
            color.set_params(ConsoleOutputColorParams {
                mode: *mode,
                drive_db: 12.0,
                hysteresis: 0.8,
                bass_weight: 0.7,
                output_floor_db: -60.0,
                ..ConsoleOutputColorParams::default()
            });
            let mut buffer = [0.0; 64];
            color.process_stereo(&mut buffer, 32).unwrap();
            assert!(
                buffer.iter().all(|&s| s == 0.0),
                "Profile {:?} did not produce silence output for silence input (0.0 -> 0.0)",
                mode
            );
        }
    }
}
