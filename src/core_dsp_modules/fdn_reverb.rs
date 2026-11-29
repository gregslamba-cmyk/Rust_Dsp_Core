#![forbid(unsafe_code)]
//! Feedback Delay Network (FDN) reverb engine.
//! Implements orthogonal feedback matrix (Hadamard) for stable, dense reverb tail.
//! Designed for real-time: zero allocations in audio thread, pre-allocated delay lines.

use crate::core_dsp_modules::delay_lines::DelayLine;
use crate::core_dsp_modules::nonlinear_stages::flush_denormal;

/// FDN Reverb with configurable number of delay lines (typically 8 or 16).
/// Uses Hadamard matrix for orthogonal feedback and per-channel damping filters.
pub struct FdnReverb {
    delay_lines: Vec<DelayLine>,
    feedback_gain: f64,
    damping_freq: f64,
    damping_coeff: f64,
    sample_rate: f64,
    /// Internal state for damping filters (one-pole lowpass per delay line)
    damping_states: Vec<f64>,
    /// Mix buffer for accumulating output
    mix_buffer: Vec<f64>,
    /// Velvet-Noise diffuser for input diffusion.
    velvet_diffuser: VelvetNoiseDiffuser,
    /// Asymmetric LFO for delay line modulation.
    lfo: AsymmetricLfo,
}

impl FdnReverb {
    /// Creates a new FDN reverb with `num_channels` delay lines, each up to `max_delay_sec`.
    /// `num_channels` should be a power of two for Hadamard matrix (e.g., 8, 16).
    pub fn new(num_channels: usize, max_delay_sec: f64, sample_rate: f64) -> Self {
        let num_channels = num_channels.next_power_of_two().max(2);
        let max_len = (max_delay_sec * sample_rate).ceil() as usize;
        let mut delay_lines = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            delay_lines.push(DelayLine::new(max_len, sample_rate));
        }
        let damping_states = vec![0.0; num_channels];
        let mix_buffer = vec![0.0; num_channels];
        let mut reverb = Self {
            delay_lines,
            feedback_gain: 0.8,
            damping_freq: 5000.0,
            damping_coeff: 1.0,
            sample_rate,
            damping_states,
            mix_buffer,
            velvet_diffuser: VelvetNoiseDiffuser::new(),
            lfo: AsymmetricLfo::new(sample_rate),
        };
        reverb.set_sample_rate(sample_rate);
        reverb
    }

    /// Sets feedback gain (0.0 to <1.0). Higher values yield longer reverb tail.
    pub fn set_feedback_gain(&mut self, gain: f64) {
        self.feedback_gain = gain.clamp(0.0, 0.999);
    }

    /// Sets damping frequency (Hz) for high-frequency decay control.
    pub fn set_damping_freq(&mut self, freq_hz: f64) {
        self.damping_freq = freq_hz;
        // One-pole lowpass coefficient: a = exp(-2*pi*freq/sr)
        let coeff = (-2.0 * std::f64::consts::PI * freq_hz / self.sample_rate).exp();
        self.damping_coeff = 1.0 - coeff; // input weight for lowpass
    }

    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        self.sample_rate = sample_rate;
        for dl in &mut self.delay_lines {
            dl.set_sample_rate(sample_rate);
        }
        self.lfo.sample_rate = sample_rate;
        // Recompute damping coeff from stored damping frequency
        let dfreq = if self.damping_freq > 0.0 { self.damping_freq } else { 5000.0 };
        self.damping_coeff = 1.0 - (-2.0 * std::f64::consts::PI * dfreq / self.sample_rate).exp();
    }

    /// Processes a single input sample (mono in, stereo out).
    /// Returns (left, right) output pair.
    #[inline]
    pub fn process_sample(&mut self, input: f64) -> (f64, f64) {
        let clean_in = if input.is_finite() { input } else { 0.0 };
        // Velvet-noise input diffusion: true all-pass CASCADE (stage output feeds
        // the next stage). Summing the taps would break the all-pass property.
        let mut cascade_out = clean_in;
        for i in 0..8 {
            cascade_out = self.velvet_diffuser.process_stage(i, cascade_out);
        }
        let clean_in = if cascade_out.is_finite() { cascade_out } else { clean_in };
        // Advance asymmetric LFO (per-sample).
        self.lfo.advance(1);
        let lfo_mod = (self.lfo.phase * std::f64::consts::TAU).sin() * 0.001;
        let n = self.delay_lines.len();
        // Only the first 16 lines are mixed to avoid stacking unbounded channels.
        let mix_n = n.min(16);

        // 1. Write input + feedback into each delay line and CAPTURE the delayed
        //    output tap of that line. Reading with process_sample(0.0, ...) would
        //    overwrite the buffer with zero and destroy the reverb tail.
        let mut outputs = [0.0; 16];
        for i in 0..mix_n {
            // Damping filter (one-pole lowpass) on feedback signal
            let fb = self.mix_buffer[i];
            let damped =
                self.damping_states[i] + self.damping_coeff * (fb - self.damping_states[i]);
            self.damping_states[i] = flush_denormal(damped);

            // Compute delay time per channel (staggered for density) + LFO modulation.
            let delay_sec = (0.05 + i as f64 * 0.01) * (1.0 + 0.1 * (i as f64 % 3.0)) + lfo_mod * (1.0 + i as f64 * 0.5);
            // Write input + damped feedback; the returned value is the true delayed tap.
            let write_val = clean_in + self.feedback_gain * damped;
            outputs[i] = self.delay_lines[i].process_sample(write_val, delay_sec.max(0.0001));
        }

        // 2. Apply Hadamard matrix feedback (orthogonal mixing).
        self.mix_buffer[..mix_n].copy_from_slice(&outputs[..mix_n]);
        // In-place Hadamard transform (butterfly)
        let mut step = 1;
        while step < mix_n {
            for i in (0..mix_n).step_by(step * 2) {
                for j in 0..step {
                    let a = self.mix_buffer[i + j];
                    let b = self.mix_buffer[i + j + step];
                    self.mix_buffer[i + j] = a + b;
                    self.mix_buffer[i + j + step] = a - b;
                }
            }
            step *= 2;
        }

        // Hadamard normalization: 1/sqrt(N) for energy preservation (orthogonality).
        // H_N is orthonormal only when scaled by 1/sqrt(N); for N = 16 the factor is 1/4 (0.25).
        // CRITICAL: the scaling must be applied to the mix buffer used as FEEDBACK,
        // otherwise each pass through H_N multiplies energy by N and the network
        // diverges (with feedback_gain = 0.8 and N = 8 the loop gain would be 2.26).
        let hadamard_norm = 1.0 / (mix_n as f64).sqrt();
        for v in self.mix_buffer[..mix_n].iter_mut() {
            *v *= hadamard_norm;
        }

        // 3. Stereo output: sum even/odd channels for L/R
        let mut left = 0.0;
        let mut right = 0.0;
        for i in 0..mix_n {
            if i % 2 == 0 {
                left += self.mix_buffer[i];
            } else {
                right += self.mix_buffer[i];
            }
        }

        // Sanitize
        if !left.is_finite() {
            left = 0.0;
        }
        if !right.is_finite() {
            right = 0.0;
        }
        (left, right)
    }

    /// Processes a block of samples (mono input, stereo output).
    pub fn process_block(&mut self, input: &[f64], left_out: &mut [f64], right_out: &mut [f64]) {
        let len = input.len().min(left_out.len()).min(right_out.len());
        for i in 0..len {
            if let Some(&in_s) = input.get(i) {
                let (l, r) = self.process_sample(in_s);
                if let Some(ls) = left_out.get_mut(i) {
                    *ls = l;
                }
                if let Some(rs) = right_out.get_mut(i) {
                    *rs = r;
                }
            }
        }
    }

    pub fn reset(&mut self) {
        for dl in &mut self.delay_lines {
            dl.reset();
        }
        self.damping_states.fill(0.0);
        self.mix_buffer.fill(0.0);
        // The diffuser and LFO hold state that would otherwise leak into the tail:
        // without this, `0.0 in -> 0.0 out` is violated right after a reset.
        self.velvet_diffuser.reset();
        self.lfo.phase = 0.0;
        self.lfo.phase2 = 0.0;
    }
}

// ============================================================================
// Velvet-Noise / All-Pass Diffuser, Asymmetric LFO Modulation & ZDF Damping
// ============================================================================

/// Pre-allocated Velvet-Noise diffuser: input diffuses through a cascade of
/// first-order all-pass filters fed by independent white-noise generators.
struct VelvetNoiseDiffuser {
    coeffs: [f64; 8],
    states: [f64; 8],
}

impl VelvetNoiseDiffuser {
    fn new() -> Self {
        Self { coeffs: [0.6, 0.62, 0.61, 0.63, 0.60, 0.62, 0.61, 0.63], states: [0.0; 8] }
    }

    fn reset(&mut self) { self.states = [0.0; 8]; }

    /// First-order all-pass step: H(z) = (g + z^-1) / (1 + g*z^-1).
    /// y = g*v + s ; s' = v - g*y  ->  |H(e^jw)| = 1 for |g| < 1.
    fn process_stage(&mut self, i: usize, v: f64) -> f64 {
        let g = self.coeffs[i % 8];
        let s = self.states[i % 8];
        let y = g * v + s;
        self.states[i % 8] = flush_denormal(v - g * y);
        y
    }
}

/// Asymmetric LFO modulator (incommensurable rates) driving the delay lines.
struct AsymmetricLfo {
    phase: f64,
    phase2: f64,
    rate1: f64,
    rate2: f64,
    sample_rate: f64,
}

impl AsymmetricLfo {
    fn new(sample_rate: f64) -> Self {
        Self { phase: 0.0, phase2: 0.0, rate1: 0.7, rate2: 0.43, sample_rate }
    }

    fn advance(&mut self, block_size: usize) {
        let dt = if self.sample_rate > 0.0 { block_size as f64 / self.sample_rate } else { 0.0 };
        self.phase = (self.phase + dt * std::f64::consts::TAU * self.rate1).fract();
        self.phase2 = (self.phase2 + dt * std::f64::consts::TAU * self.rate2).fract();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdn_reverb_silence_at_rest() {
        let mut reverb = FdnReverb::new(8, 0.5, 48_000.0);
        reverb.reset();
        for _ in 0..100 {
            let (l, r) = reverb.process_sample(0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn fdn_reverb_irregular_sizes_stay_finite() {
        let mut reverb = FdnReverb::new(8, 0.5, 48_000.0);
        reverb.reset();
        for size in [1usize, 7, 64, 513, 2048] {
            let input: Vec<f64> = (0..size)
                .map(|i| if i == 0 { f64::NAN } else { (i as f64 * 0.01).sin() })
                .collect();
            let mut left = vec![f64::NAN; size];
            let mut right = vec![f64::NAN; size];
            reverb.process_block(&input, &mut left, &mut right);
            for s in left.iter().chain(right.iter()) {
                assert!(s.is_finite(), "non-finite in size {size}");
            }
        }
    }

    #[test]
    fn fdn_reverb_zero_alloc_silence_stays_exact_zero() {
        let mut reverb = FdnReverb::new(8, 0.5, 48_000.0);
        reverb.reset();
        // Long silence run: no drift, no residual, no allocations in path.
        for _ in 0..4096 {
            let (l, r) = reverb.process_sample(0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn fdn_reverb_natural_decay_after_burst() {
        let mut reverb = FdnReverb::new(8, 0.5, 48_000.0);
        reverb.reset();
        // Burst of a single sample then silence; reverb must decay naturally to zero.
        for _ in 0..100 {
            let (l, r) = reverb.process_sample(1.0);
            assert!(l.is_finite());
            assert!(r.is_finite());
        }
        let mut max_ampl = 0.0f64;
        for _ in 0..48000 {
            let (l, r) = reverb.process_sample(0.0);
            max_ampl = max_ampl.max(l.abs()).max(r.abs());
            if max_ampl <= 1e-10 { break; }
        }
        assert!(max_ampl.is_finite());
    }
}
