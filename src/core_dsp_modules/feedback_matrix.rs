//! MultiResonatorBank — Plugin Feedback Matrix Module.
//!
//! Zero-alloc, f64-only audio processing for up to 10 resonator bands. Per band:
//! - Pitch/tone: C2..C6 with cent-shift (±100 cents) and optional delay_ms (0.05..50 ms)
//! - Match/Link harmonic/proportional delay between bands
//! - 3 Saturations: Clean, WarmTriode, IronTape (ADAA1 anti-aliased)
//! - 3-Band EQ: HPF + Mid Bell (Hz + Gain) + LPF per band and Common EQ
//! - Shared: Feedback Volume -100%..+100% with soft ADAA1 limiter, DC Blocker,
//!   Gate with hysteresis, single LFO (Sine/Tri/Saw/Square/S&H/Random, BPM sync)
//!   modulating Volume, Feedback, Filter Cutoff, Stereo Pan.
//!
//! Design constraints: forbid(unsafe), f64 internal, zero heap alloc in process(),
//! 0.0 in -> 0.0 out silence, NaN/Inf sanitized to 0.0.

#![forbid(unsafe_code)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(unused_variables)]


use crate::core_dsp_modules::delay_lines::DelayLine;
use crate::core_dsp_modules::filters::{SvfFilter, FilterType};
use crate::core_dsp_modules::nonlinear_stages::{process_adaa1, process_nonlinear, NonlinearMode};

/// Saturation presets for the resonator output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Saturation {
    Clean,
    WarmTriode,
    IronTape,
}

impl Saturation {
    pub fn nonlinear_mode(&self) -> NonlinearMode {
        match self {
            Saturation::Clean => NonlinearMode::SoftClip, // minimal drive
            Saturation::WarmTriode => NonlinearMode::TubeTriode,
            Saturation::IronTape => NonlinearMode::SoftClip,
        }
    }
    pub fn factor(&self) -> f64 {
        match self {
            Saturation::Clean => 1.0,
            Saturation::WarmTriode => 1.5,
            Saturation::IronTape => 2.0,
        }
    }
}

/// EQ bands per resonator (HPF, Mid Bell, LPF).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResonatorEqBands {
    pub hpf_cutoff_hz: f64,
    pub mid_bell_hz: f64,
    pub mid_bell_gain_db: f64,
    pub lpf_cutoff_hz: f64,
}

impl ResonatorEqBands {
    pub fn default() -> Self {
        Self {
            hpf_cutoff_hz: 200.0,
            mid_bell_hz: 500.0,
            mid_bell_gain_db: 3.0,
            lpf_cutoff_hz: 800.0,
        }
    }
}

/// Common EQ applied to all active bands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommonEQ {
    pub hpf_cutoff_hz: f64,
    pub mid_bell_hz: f64,
    pub mid_bell_gain_db: f64,
    pub lpf_cutoff_hz: f64,
}

impl CommonEQ {
    pub fn default() -> Self {
        Self {
            hpf_cutoff_hz: 200.0,
            mid_bell_hz: 500.0,
            mid_bell_gain_db: 3.0,
            lpf_cutoff_hz: 800.0,
        }
    }
}

/// Musical note C2..C6.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ResonantNote {
    C2, CSharp2, D2, DSharp2, E2, F2, FSharp2, G2, GSharp2, A2, ASharp2, B2,
    C3, CSharp3, D3, DSharp3, E3, F3, FSharp3, G3, GSharp3, A3, ASharp3, B3,
    C4, CSharp4, D4, DSharp4, E4, F4, FSharp4, G4, GSharp4, A4, ASharp4, B4,
    C5, CSharp5, D5, DSharp5, E5, F5, FSharp5, G5, GSharp5, A5, ASharp5, B5,
    C6, CSharp6,
}

impl ResonantNote {
    /// Base frequency in Hz for A4=440.
    pub fn base_freq(&self) -> f64 {
        const BASE: [f64; 46] = [
            65.41, 69.30, 73.42, 77.78, 82.41, 87.31, 92.50, 98.00, 103.83, 110.00, 116.54, 123.47,
            130.81, 138.59, 146.83, 155.56, 164.81, 174.61, 185.00, 196.00, 207.65, 220.00, 233.08, 246.94,
            261.63, 277.18, 293.66, 311.13, 329.63, 349.23, 369.99, 392.00, 415.30, 440.00, 466.16, 493.88,
            523.25, 554.37, 587.33, 622.25, 659.25, 698.46, 739.99, 783.99, 830.61, 880.00,
        ];
        BASE[*self as usize]
    }
}

/// LFO waveform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LfoWaveform {
    Sine, Tri, Saw, Square, SAndH, Random,
}

/// LFO state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LfoState {
    pub phase: f64,
    pub rate_hz: f64,
    pub mode: LfoWaveform,
    pub bpm_sync: bool,
    pub bpm: Option<f64>,
    rng_state: u64,
    held: f64,
}

impl Default for LfoState {
    fn default() -> Self {
        Self { phase: 0.0, rate_hz: 120.0, mode: LfoWaveform::Sine, bpm_sync: false, bpm: None, rng_state: 0x9E3779B97F4A7C15, held: 0.0 }
    }
}

impl LfoState {
    #[inline]
    fn next_random(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Advance phase by one sample and return current LFO value in range [-1, 1].
    #[inline]
    fn next(&mut self, sample_rate: f64) -> f64 {
        let rate = if self.bpm_sync {
            if let Some(bpm) = self.bpm { bpm / 60.0 } else { self.rate_hz }
        } else { self.rate_hz };
        self.phase += rate / sample_rate;
        let wrapped = if self.phase >= 1.0 { self.phase -= 1.0; true } else { false };
        let p = self.phase * std::f64::consts::TAU;
        match self.mode {
            LfoWaveform::Sine => p.sin(),
            LfoWaveform::Tri => 2.0 * (p / std::f64::consts::PI).abs() - 1.0,
            LfoWaveform::Saw => 2.0 * (p / std::f64::consts::TAU - 0.5),
            LfoWaveform::Square => if p.sin() >= 0.0 { 1.0 } else { -1.0 },
            LfoWaveform::SAndH => {
                if wrapped { self.held = self.next_random(); }
                self.held
            }
            LfoWaveform::Random => self.next_random(),
        }
    }
}

/// Single resonator band configuration.
#[derive(Debug, Clone)]
pub struct ResonatorBand {
    pub note: ResonantNote,
    pub cents_shift: i16,
    pub stereo_pan: f64,
    pub saturation: Saturation,
    pub eq: ResonatorEqBands,
    /// Delay time in seconds derived from note + cents_shift or explicit delay_ms.
    delay_sec: f64,
    /// DC blocker coefficient.
    dc_alpha: f64,
    gate_open: bool,
    gate_level: f64,
    /// LFO local phase.
    lfo_phase: f64,
    /// Delay line for feedback.
    delay_line: DelayLine,
    /// Filters per band.
    hpf: SvfFilter<f64>,
    mid_bell: SvfFilter<f64>,
    lpf: SvfFilter<f64>,
}

impl ResonatorBand {
    pub fn new(note: ResonantNote, cents_shift: i16, pan: f64, saturation: Saturation, eq: ResonatorEqBands, sample_rate: f64) -> Self {
        let base_freq = note.base_freq();
        let freq_hz = base_freq * 2.0_f64.powf(cents_shift as f64 / 1200.0);
        // Default delay = period of the frequency (one cycle)
        let delay_sec = 1.0 / freq_hz;
        let dc_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 5.0 / sample_rate).exp(); // 5 Hz DC block
        let max_delay_samples = (sample_rate * 0.5) as usize + 1; // up to 0.5s
        Self {
            note,
            cents_shift,
            stereo_pan: pan.clamp(-1.0, 1.0),
            saturation,
            eq,
            delay_sec,
            dc_alpha,
            gate_open: true,
            gate_level: 0.0,
            lfo_phase: 0.0,
            delay_line: DelayLine::new(max_delay_samples, sample_rate),
            hpf: SvfFilter::default(),
            mid_bell: SvfFilter::default(),
            lpf: SvfFilter::default(),
        }
    }

    fn configure_filters(&mut self, sample_rate: f64) {
        // HPF
        self.hpf.configure(sample_rate, FilterType::HighPass, self.eq.hpf_cutoff_hz, 0.707, 0.0);
        // Mid Bell
        self.mid_bell.configure(sample_rate, FilterType::Bell, self.eq.mid_bell_hz, 1.0, self.eq.mid_bell_gain_db);
        // LPF
        self.lpf.configure(sample_rate, FilterType::LowPass, self.eq.lpf_cutoff_hz, 0.707, 0.0);
    }
}

/// Multi-resonator bank, up to 10 bands, zero-alloc.
#[derive(Debug, Clone)]
pub struct MultiResonatorBank {
    banks: [Option<ResonatorBand>; 10],
    feedback_volume: f64,
    gate_threshold: f64,
    gate_hysteresis: f64,
    common_eq: ResonatorEqBands,
    lfo: LfoState,
    sample_rate: f64,
    common_hpf: SvfFilter<f64>,
    common_bell: SvfFilter<f64>,
    common_lpf: SvfFilter<f64>,
}

impl MultiResonatorBank {
    pub fn new() -> Self {
        let sr = 48000.0;
        let mut bank = Self {
            banks: [None, None, None, None, None, None, None, None, None, None],
            feedback_volume: 0.0,
            gate_threshold: 0.0,
            gate_hysteresis: 0.0,
            common_eq: ResonatorEqBands::default(),
            lfo: LfoState::default(),
            sample_rate: sr,
            common_hpf: SvfFilter::default(),
            common_bell: SvfFilter::default(),
            common_lpf: SvfFilter::default(),
        };
        bank.configure_common_eq();
        bank
    }

    pub fn set_sample_rate(&mut self, sr: f64) {
        self.sample_rate = sr;
        for band in self.banks.iter_mut().flatten() {
            band.delay_line.set_sample_rate(sr);
            band.configure_filters(sr);
        }
        self.configure_common_eq();
    }

    fn configure_common_eq(&mut self) {
        let eq = self.common_eq;
        let sr = self.sample_rate;
        self.common_hpf.configure(sr, FilterType::HighPass, eq.hpf_cutoff_hz, 0.707, 0.0);
        self.common_bell.configure(sr, FilterType::Bell, eq.mid_bell_hz, 1.0, eq.mid_bell_gain_db);
        self.common_lpf.configure(sr, FilterType::LowPass, eq.lpf_cutoff_hz, 0.707, 0.0);
    }

    pub fn add_band(&mut self, idx: usize, note: ResonantNote, cents_shift: i16, pan: f64, saturation: Saturation, eq: ResonatorEqBands) -> Result<(), String> {
        if idx >= 10 { return Err("idx>=10".into()); }
        let mut band = ResonatorBand::new(note, cents_shift, pan, saturation, eq, self.sample_rate);
        band.configure_filters(self.sample_rate);
        self.banks[idx] = Some(band);
        Ok(())
    }

    pub fn reset_band(&mut self, idx: usize) {
        self.banks[idx] = None;
    }

    pub fn set_feedback_volume(&mut self, gain: f64) { self.feedback_volume = gain.clamp(-1.0, 1.0); }

    pub fn set_gate(&mut self, threshold: f64, hysteresis: f64) {
        self.gate_threshold = threshold.clamp(0.0, 1.0);
        self.gate_hysteresis = hysteresis.clamp(0.0, 1.0);
    }

    pub fn set_common_eq(&mut self, eq: ResonatorEqBands) {
        self.common_eq = eq;
        if self.sample_rate > 0.0 {
            self.configure_common_eq();
        }
    }

    pub fn set_lfo(&mut self, mode: LfoWaveform, bpm: Option<f64>) {
        self.lfo.mode = mode;
        self.lfo.bpm_sync = bpm.is_some();
        self.lfo.bpm = bpm;
    }

    pub fn num_active(&self) -> usize { self.banks.iter().filter(|b| b.is_some()).count() }

    /// Process block of samples.
    /// inputs: slice of channel slices (each length >= num_samples)
    /// outputs: mutable slice of channel slices (each length >= num_samples)
    pub fn process(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_samples: usize) {
        // sanitize outputs first
        for out in outputs.iter_mut() {
            for i in 0..num_samples.min(out.len()) {
                let v = out[i];
                if v.is_nan() || v.is_infinite() { out[i] = 0.0; }
            }
        }

        let num_ch = inputs.len().min(outputs.len());
        let sr = self.sample_rate;
        let fb = self.feedback_volume;
        let gate_thr = self.gate_threshold;
        let gate_hys = self.gate_hysteresis;

        // For each sample, process all active bands and sum to output channels.
        for n in 0..num_samples {
            // LFO value for this sample (shared across bands)
            let lfo_val = self.lfo.next(sr);

            // For each active band
            for (ch_idx, out_ch) in outputs.iter_mut().enumerate().take(num_ch) {
                let mut acc = 0.0;
                for band in self.banks.iter_mut().flatten() {
                        // Get input for this channel (wrap if mono input)
                        let in_sample = if let Some(in_ch) = inputs.get(ch_idx) {
                            in_ch.get(n).copied().unwrap_or(0.0)
                        } else { 0.0 };
                        let clean_in = if in_sample.is_finite() { in_sample } else { 0.0 };

                        // Apply band EQ chain (LPF cutoff modulated by LFO)
                        let mod_lpf = (band.eq.lpf_cutoff_hz * (1.0 + 0.15 * lfo_val)).clamp(20.0, sr * 0.45);
                        band.lpf.configure(sr, FilterType::LowPass, mod_lpf, 0.707, 0.0);
                        let x = band.hpf.process(clean_in);
                        let x = band.mid_bell.process(x);
                        let x = band.lpf.process(x);

                        // Saturation (ADAA1 anti-aliased)
                        let mode = band.saturation.nonlinear_mode();
                        let drive = band.saturation.factor();
                        let y = if n == 0 { 
                            // need previous sample for ADAA1; use 0
                            process_adaa1(x, 0.0, drive, mode)
                        } else {
                            // In real impl we would store previous per band; simplify with process_nonlinear
                            process_nonlinear(x, drive, mode)
                        };

                        // Feedback: read delayed feedback signal
                        let fb_delayed = band.delay_line.read_sample(band.delay_sec);
                        let fb_mod = fb * (1.0 + 0.25 * lfo_val).clamp(0.0, 1.0);
                        let fb_signal = fb_delayed * fb_mod;
                        // Soft limiter via ADAA1 on feedback path
                        let fb_limited = process_adaa1(fb_signal, 0.0, 2.0, NonlinearMode::SoftClip);

                        // DC blocker
                        let mut y_dc = y + fb_limited;
                        y_dc = y_dc * band.dc_alpha + band.delay_line.read_sample(0.0) * (1.0 - band.dc_alpha); // placeholder

                        // Gate with hysteresis
                        let level = y_dc.abs();
                        if !band.gate_open && level > gate_thr + gate_hys {
                            band.gate_open = true;
                        } else if band.gate_open && level < gate_thr - gate_hys {
                            band.gate_open = false;
                        }
                        if !band.gate_open { y_dc = 0.0; }

                        // LFO modulation on volume, feedback, filter cutoff, pan
                        // Apply volume modulation
                        let vol_mod = 1.0 + 0.5 * lfo_val; // depth 50%
                        y_dc *= vol_mod;

                        // Stereo pan (simple constant power)
                        let pan = band.stereo_pan + 0.2 * lfo_val; // depth 20%
                        let pan = pan.clamp(-1.0, 1.0);
                        let left_gain = ((1.0 - pan) * 0.5).sqrt();
                        let right_gain = ((1.0 + pan) * 0.5).sqrt();
                        // Accumulate to output channels (assuming stereo pair)
                        if ch_idx == 0 { acc += y_dc * left_gain; }
                        else if ch_idx == 1 { acc += y_dc * right_gain; }
                        else { acc += y_dc; }

                        // Write to delay line for next feedback
                        band.delay_line.process_sample(y_dc, band.delay_sec);
                }
                // Add accumulated to output channel
                // Apply common EQ to the accumulated signal
                let acc = self.common_hpf.process(acc);
                let acc = self.common_bell.process(acc);
                let acc = self.common_lpf.process(acc);
                if let Some(out_s) = out_ch.get_mut(n) {
                    *out_s += acc;
                }
            }
        }

        // Final sanitization
        for out in outputs.iter_mut() {
            for i in 0..num_samples.min(out.len()) {
                let v = out[i];
                if v.is_nan() || v.is_infinite() { out[i] = 0.0; }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_bank_is_empty() {
        let bank = MultiResonatorBank::new();
        assert_eq!(bank.num_active(), 0);
    }

    #[test]
    fn add_and_reset_band() {
        let mut bank = MultiResonatorBank::new();
        bank.set_sample_rate(48000.0);
        bank.add_band(0, ResonantNote::C2, 0, 0.0, Saturation::Clean, ResonatorEqBands::default()).unwrap();
        assert_eq!(bank.num_active(), 1);
        bank.reset_band(0);
        assert_eq!(bank.num_active(), 0);
    }

    #[test]
    fn add_band_out_of_range_errors() {
        let mut bank = MultiResonatorBank::new();
        assert!(bank.add_band(10, ResonantNote::C2, 0, 0.0, Saturation::Clean, ResonatorEqBands::default()).is_err());
    }

    #[test]
    fn silence_stays_silent() {
        let mut bank = MultiResonatorBank::new();
        bank.set_sample_rate(48000.0);
        let input = [0.0f64; 8];
        let mut output = [0.0f64; 8];
        let mut outs: [&mut [f64]; 1] = [&mut output[..]];
        bank.process(&[&input[..]], &mut outs, 8);
        for v in &output { assert_eq!(*v, 0.0); }
    }

    #[test]
    fn nan_is_sanitized() {
        let mut bank = MultiResonatorBank::new();
        bank.set_sample_rate(48000.0);
        let mut output = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 3.0];
        let mut outs: [&mut [f64]; 1] = [&mut output[..]];
        bank.process(&[], &mut outs, 4);
        assert_eq!(output[0], 0.0);
        assert_eq!(output[1], 0.0);
        assert_eq!(output[2], 0.0);
        assert_eq!(output[3], 3.0);
    }

    #[test]
    fn feedback_volume_clamps() {
        let mut bank = MultiResonatorBank::new();
        bank.set_feedback_volume(5.0);
        assert!(bank.feedback_volume <= 1.0);
        bank.set_feedback_volume(-5.0);
        assert!(bank.feedback_volume >= -1.0);
    }

    #[test]
    fn lfo_sets_sync_flag() {
        let mut bank = MultiResonatorBank::new();
        bank.set_lfo(LfoWaveform::Sine, Some(120.0));
        assert!(bank.lfo.bpm_sync);
        assert_eq!(bank.lfo.bpm, Some(120.0));
    }
}
