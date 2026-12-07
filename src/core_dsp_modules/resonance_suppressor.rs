//! # Dynamic Resonance Suppressor
//! Adaptive spectral resonance detection with surgical narrow-band attenuation.
//! Real-time analysis via a pre-allocated STFT (`StftAnalyzer`). A per-bin
//! magnitude envelope is tracked with exponential smoothing; narrow peaks
//! rising significantly above the local envelope are attenuated smoothly.
//!
//! All memory is pre-allocated in `configure()`; zero heap allocations in
//! `process()`; full `NaN`/`Inf` sanitization; silence at rest `0.0 -> 0.0`.

#![allow(clippy::too_many_arguments)]

use crate::core_dsp_modules::fft_convolution::StftAnalyzer;
use rustfft::num_complex::Complex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Parameters for `DynamicResonanceSuppressor`.
#[derive(Clone, Copy, Debug)]
pub struct DynamicResonanceSuppressorParams {
    /// Attenuation depth: 0.0 (off) ..= 1.0 (full cut).
    pub depth: f64,
    /// Sharpness exponent shaping the reduction curve: 0.1 ..= 1.0.
    pub sharpness: f64,
    /// Selectivity: threshold margin above the local envelope: 0.0 ..= 1.0.
    pub selectivity: f64,
    /// Minimum frequency (Hz): 20.0 ..= 20000.0.
    pub min_freq_hz: f64,
    /// Maximum frequency (Hz): 20.0 ..= 20000.0.
    pub max_freq_hz: f64,
    /// Envelope attack time (ms).
    pub attack_ms: f64,
    /// Envelope release time (ms).
    pub release_ms: f64,
}

impl Default for DynamicResonanceSuppressorParams {
    fn default() -> Self {
        Self {
            depth: 0.5,
            sharpness: 0.8,
            selectivity: 0.9,
            min_freq_hz: 20.0,
            max_freq_hz: 20_000.0,
            attack_ms: 2.0,
            release_ms: 100.0,
        }
    }
}

/// Internal reducer state to allow disjoint borrows in STFT callback.
struct ReducerState {
    params: DynamicResonanceSuppressorParams,
    bin_env: Vec<f64>,
    attack_coeff: f64,
    release_coeff: f64,
    min_bin: usize,
    max_bin: usize,
    env_initialized: bool,
    reduction_curve: Vec<AtomicU64>,
}

impl ReducerState {
    fn new(complex_len: usize) -> Self {
        Self {
            params: DynamicResonanceSuppressorParams::default(),
            bin_env: vec![0.0; complex_len],
            attack_coeff: 0.0,
            release_coeff: 0.0,
            min_bin: 0,
            max_bin: complex_len,
            env_initialized: false,
            reduction_curve: (0..complex_len).map(|_| AtomicU64::new(0u64)).collect(),
        }
    }

    fn apply_reduction(&mut self, spec: &mut [Complex<f64>]) {
        let n = spec.len().min(self.bin_env.len());
        let depth = self.params.depth;
        let sharpness = self.params.sharpness;
        let _selectivity = self.params.selectivity;
        let lo = self.min_bin;
        let hi = self.max_bin.min(n);
        if hi <= lo {
            return;
        }

        // Costante: distanza minima dal bin centrale per l'estimazione del pavimento
        // spettrale locale (esclude il lobo principale ±2 bin della finestra).
        const FLOOR_INNER: usize = 2;
        const FLOOR_OUTER_MIN: usize = 3;
        const FLOOR_OUTER_MAX: usize = 12;

        for k in lo..hi {
            let mag = spec[k].norm();
            if !mag.is_finite() || mag < 1e-12 {
                self.bin_env[k] = 0.0;
                self.reduction_curve[k].store(0u64, Ordering::Relaxed);
                continue;
            }
            // Pavimento spettrale LOCALE: media e deviazione standard sui bin
            // esterni [-12..-3] e [+3..+12] rispetto al bin centrale k. I bin
            // ±2 adiacenti (lobo principale Hann) sono esclusi.
            let mut local_sum = 0.0;
            let mut local_sumsq = 0.0;
            let mut local_count = 0usize;
            // Bin esterni sinistro [-12..-3]
            let lo_start = k.saturating_sub(FLOOR_OUTER_MAX).max(lo);
            let lo_end = k.saturating_sub(FLOOR_OUTER_MIN).min(hi);
            // Bin esterni destro [+3..+12]
            let hi_start = (k + FLOOR_OUTER_MIN).min(hi);
            let hi_end = (k + FLOOR_OUTER_MAX + 1).min(hi);
            let mut visit = |mj: f64| {
                if mj.is_finite() && mj >= 1e-12 {
                    local_sum += mj;
                    local_sumsq += mj * mj;
                    local_count += 1;
                }
            };
            for j in lo_start..lo_end {
                if let Some(cj) = spec.get(j) { visit(cj.norm()); }
            }
            for j in hi_start..hi_end {
                if let Some(cj) = spec.get(j) { visit(cj.norm()); }
            }
            let local_mean = if local_count > 0 { local_sum / local_count as f64 } else { 0.0 };
            let local_var = if local_count > 0 { (local_sumsq / local_count as f64) - local_mean * local_mean } else { 0.0 };
            let local_std = local_var.max(0.0).sqrt();
            let local_threshold = local_mean + 2.0 * local_std;
            let prominence_ratio = mag / (local_threshold + 1e-12);

            // Tracking dell'inviluppo temporale per-bin (telemetria) con smoothing esponenziale.
            const SMOOTHING_ALPHA: f64 = 0.85;
            let env = self.bin_env[k];
            let coeff = if mag > env { self.attack_coeff } else { self.release_coeff };
            let new_env = if self.env_initialized {
                env + coeff * (mag - env)
            } else {
                mag
            };
            // Applica smoothing esponenziale: new_env_smoothed = new_env * (1 - alpha) + env * alpha
            let smoothed_env = new_env * (1.0 - SMOOTHING_ALPHA) + env * SMOOTHING_ALPHA;
            self.bin_env[k] = smoothed_env;
            self.env_initialized = true;

            let c = &mut spec[k];

            if prominence_ratio > 2.0 {
                let excess = (mag - local_threshold) / (mag + 1e-12);
                let floor_excess: f64 = 0.05;
                if excess > floor_excess {
                    let e = ((excess - floor_excess) / (1.0 - floor_excess)).clamp(0.0, 1.0);
                    let reduction = depth * e.powf(sharpness).clamp(0.0, 1.0);
                    let new_mag = mag * (1.0 - reduction);
                    if new_mag.is_finite() {
                        *c = Complex::from_polar(new_mag, c.arg());
                        self.reduction_curve[k].store(reduction.to_bits(), Ordering::Relaxed);
                    } else {
                        self.reduction_curve[k].store(0u64, Ordering::Relaxed);
                    }
                } else {
                    self.reduction_curve[k].store(0u64, Ordering::Relaxed);
                }
            } else {
                self.reduction_curve[k].store(0u64, Ordering::Relaxed);
            }
        }
    }

    fn reset(&mut self) {
        self.bin_env.fill(0.0);
        for a in &self.reduction_curve {
            a.store(0u64, Ordering::Relaxed);
        }
        self.env_initialized = false;
    }
}

/// Dynamic Resonance Suppressor engine.
pub struct DynamicResonanceSuppressor {
    stft: StftAnalyzer,
    reducer: ReducerState,
    sample_rate: f64,
    window_size: usize,
    complex_len: usize,
}

impl DynamicResonanceSuppressor {
    /// Creates a new `DynamicResonanceSuppressor` with default parameters.
    pub fn new() -> Self {
        let window_size = 512;
        let stft = StftAnalyzer::new(window_size, window_size / 2);
        let complex_len = stft.complex_len();
        Self {
            stft,
            reducer: ReducerState::new(complex_len),
            sample_rate: 48_000.0,
            window_size,
            complex_len,
        }
    }

    /// Configures the suppressor. Returns `false` on invalid parameters.
    pub fn configure(
        &mut self,
        sample_rate: f64,
        depth: f64,
        sharpness: f64,
        selectivity: f64,
        min_freq_hz: f64,
        max_freq_hz: f64,
        attack_ms: f64,
        release_ms: f64,
    ) -> bool {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return false;
        }
        if !depth.is_finite() || !(0.0..=1.0).contains(&depth) {
            return false;
        }
        if !sharpness.is_finite() || !(0.1..=1.0).contains(&sharpness) {
            return false;
        }
        if !selectivity.is_finite() || !(0.0..=1.0).contains(&selectivity) {
            return false;
        }
        if !min_freq_hz.is_finite() || !(20.0..=20_000.0).contains(&min_freq_hz) {
            return false;
        }
        if !max_freq_hz.is_finite() || !(20.0..=20_000.0).contains(&max_freq_hz) {
            return false;
        }
        if min_freq_hz >= max_freq_hz {
            return false;
        }
        if !attack_ms.is_finite() || attack_ms <= 0.0 {
            return false;
        }
        if !release_ms.is_finite() || release_ms <= 0.0 {
            return false;
        }
        self.sample_rate = sample_rate;
        self.reducer.params = DynamicResonanceSuppressorParams {
            depth,
            sharpness,
            selectivity,
            min_freq_hz,
            max_freq_hz,
            attack_ms,
            release_ms,
        };
        self.stft = StftAnalyzer::new(self.window_size, self.window_size / 2);
        self.complex_len = self.stft.complex_len();
        self.reducer.bin_env = vec![0.0; self.complex_len];
        self.reducer.reduction_curve =
            (0..self.complex_len).map(|_| AtomicU64::new(0u64)).collect();
        let bin_freq = sample_rate / self.window_size as f64;
        self.reducer.min_bin =
            ((self.reducer.params.min_freq_hz / bin_freq).floor() as usize)
                .min(self.complex_len - 1);
        self.reducer.max_bin =
            ((self.reducer.params.max_freq_hz / bin_freq).ceil() as usize)
                .min(self.complex_len);
        let attack_samples = (attack_ms / 1000.0) * sample_rate;
        let release_samples = (release_ms / 1000.0) * sample_rate;
        let alpha_a = 1.0 - (-1.0 / attack_samples).exp();
        let alpha_r = 1.0 - (-1.0 / release_samples).exp();
        let hop = (self.window_size / 2) as f64;
        self.reducer.attack_coeff = 1.0 - (1.0 - alpha_a).powf(hop);
        self.reducer.release_coeff = 1.0 - (1.0 - alpha_r).powf(hop);
        self.reducer.env_initialized = false;
        true
    }

    /// Initializes (resets) the internal state.
    pub fn initialize(&mut self) -> bool {
        if self.sample_rate <= 0.0 {
            return false;
        }
        self.stft.reset();
        self.reducer.bin_env.fill(0.0);
        for a in &self.reducer.reduction_curve {
            a.store(0u64, Ordering::Relaxed);
        }
        self.reducer.env_initialized = false;
        true
    }

    /// Single-sample processing.
    #[inline]
    pub fn process(&mut self, input: f64) -> f64 {
        let clean = if input.is_finite() { input } else { 0.0 };
        let stft = &mut self.stft;
        let reducer = &mut self.reducer;
        stft.process_sample(clean, |spec| reducer.apply_reduction(spec))
    }

    /// Processes a block of samples.
    pub fn process_block(&mut self, input: &[f64], output: &mut [f64]) {
        let len = input.len().min(output.len());
        for i in 0..len {
            if let (Some(&in_s), Some(out_s)) = (input.get(i), output.get_mut(i)) {
                *out_s = self.process(in_s);
            }
        }
    }

    /// Lock-free reduction curve snapshot (per bin, 0.0..1.0).
    pub fn reduction_curve(&self, out: &mut [f64]) {
        let n = out.len().min(self.reducer.reduction_curve.len());
        for i in 0..n {
            let bits = self.reducer.reduction_curve[i].load(Ordering::Relaxed);
            out[i] = f64::from_bits(bits);
        }
    }

    /// Resets the internal state.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.reducer.bin_env.fill(0.0);
        for a in &self.reducer.reduction_curve {
            a.store(0u64, Ordering::Relaxed);
        }
        self.reducer.env_initialized = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resonance_suppressor_silence_at_rest() {
        let mut rs = DynamicResonanceSuppressor::new();
        assert!(rs.configure(48_000.0, 0.5, 0.8, 0.9, 20.0, 20_000.0, 2.0, 100.0));
        assert!(rs.initialize());
        for _ in 0..512 {
            assert_eq!(rs.process(0.0), 0.0);
        }
    }

    #[test]
    fn resonance_suppressor_narrow_peak_attenuation() {
        let mut rs = DynamicResonanceSuppressor::new();
        assert!(rs.configure(48_000.0, 0.8, 0.9, 0.5, 20.0, 20_000.0, 2.0, 100.0));
        assert!(rs.initialize());
        let sr = 48_000.0;
        let freq = 1000.0;
        let mut input = vec![0.0; 4096];
        let mut output = vec![0.0; 4096];
        for i in 0..4096 {
            let t = i as f64 / sr;
            let resonance = (2.0 * std::f64::consts::PI * freq * t).sin() * 0.8;
            let noise = (t * 12345.67).sin() * 0.02;
            input[i] = resonance + noise;
        }
        rs.process_block(&input, &mut output);
        let n = 4096;
        let k = ((freq / sr) * n as f64).round() as usize;
        let mut real = 0.0;
        let mut imag = 0.0;
        for i in 0..n {
            let angle = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
            real += output[i] * angle.cos();
            imag += output[i] * angle.sin();
        }
        let mag_out = (real * real + imag * imag).sqrt();
        let mut real_in = 0.0;
        let mut imag_in = 0.0;
        for i in 0..n {
            let angle = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
            real_in += input[i] * angle.cos();
            imag_in += input[i] * angle.sin();
        }
        let mag_in = (real_in * real_in + imag_in * imag_in).sqrt();
        assert!(mag_out < mag_in * 0.8, "resonance not attenuated: in={:.4}, out={:.4}", mag_in, mag_out);
    }

    #[test]
    fn resonance_suppressor_flat_noise_unchanged() {
        let mut rs = DynamicResonanceSuppressor::new();
        assert!(rs.configure(48_000.0, 0.5, 0.8, 0.9, 20.0, 20_000.0, 2.0, 100.0));
        assert!(rs.initialize());
        // Genera rumore bianco LCG: x_{n+1} = (1103515245 * x_n + 12345) mod 2^31,
        // mappato su [-0.25, +0.25].
        let mut state: u64 = 1;
        let mut input = vec![0.0; 2048];
        for i in 0..2048 {
            state = (state.wrapping_mul(1103515245).wrapping_add(12345)) & 0x7fffffff; // mod 2^31
            let val = (state as f64 / 1_073_741_824.0 - 0.5) * 0.5; // -> [-0.5,0.5) * 0.5 = [-0.25,0.25)
            input[i] = val;
        }
        let mut output = vec![0.0; 2048];
        rs.process_block(&input, &mut output);
        let rms_in: f64 = input.iter().map(|v| v * v).sum::<f64>().sqrt() / (input.len() as f64).sqrt();
        let rms_out: f64 = output.iter().map(|v| v * v).sum::<f64>().sqrt() / (output.len() as f64).sqrt();
        let ratio = (rms_out / rms_in.max(1e-12)).clamp(0.5, 2.0);
        // Con rumore bianco mediato nel tempo, la prominenza per each bin converge a ~1.0
        // e il rapporto RMS deve rimanere vicino a 1.0 (nessuna alterazione globale).
        assert!((ratio - 1.0).abs() < 0.2, "flat noise altered: in_rms={:.4}, out_rms={:.4}, ratio={:.4}", rms_in, rms_out, ratio);
    }

    #[test]
    fn resonance_suppressor_irregular_block_sizes() {
        let mut rs = DynamicResonanceSuppressor::new();
        assert!(rs.configure(48_000.0, 0.5, 0.8, 0.9, 20.0, 20_000.0, 2.0, 100.0));
        assert!(rs.initialize());
        for size in [1usize, 7, 64, 513, 2048] {
            let input: Vec<f64> = (0..size).map(|i| (i as f64 * 0.01).sin() * 0.5).collect();
            let mut output = vec![f64::NAN; size];
            rs.process_block(&input, &mut output);
            for s in output {
                assert!(s.is_finite(), "non-finite output at size {}", size);
            }
        }
    }
}
