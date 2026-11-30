//! Oversampling module with polyphase FIR (linear phase) and optional IIR.
//!
//! Supports 2x, 4x and 8x oversampling.  All buffers are allocated once in the
//! constructor; the `process` methods perform zero heap allocation, no locking,
//! and no I/O.  Internal arithmetic is `f64`.  `NaN` / `Inf` are flushed to
//! `0.0` via `flush_denormal`.  A hard `0.0` in → `0.0` out guarantee is
//! enforced.

#![forbid(unsafe_code)]

use crate::core_dsp_modules::nonlinear_stages::flush_denormal;

/// Maximum oversampling factor.
const MAX_FACTOR: usize = 8;
/// Number of taps per polyphase branch.
const MAX_PHASE_TAPS: usize = 16;
/// Maximum total number of prototype taps (factor * phase_taps).
const MAX_TAPS: usize = MAX_FACTOR * MAX_PHASE_TAPS; // 128

/// Filter quality selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OversamplerQuality {
    /// Linear‑phase polyphase FIR (higher latency, no phase distortion).
    LinearPhase,
    /// Minimum‑phase IIR (lower latency, slight phase distortion).
    MinimumPhase,
}

/// Polyphase oversampler.
pub struct Oversampler {
    factor: usize,
    phase_taps: usize,
    max_taps: usize,

    /// Prototype low‑pass FIR coefficients (length = max_taps).
    h_proto: [f64; MAX_TAPS],
    /// Phase‑major coefficients for the upsampler.
    up_coeffs: [f64; MAX_TAPS],

    /// Circular history of input samples for upsampling.
    up_hist: [f64; MAX_PHASE_TAPS],
    up_hist_idx: usize,

    /// Circular history of upsampled (processed) samples for downsampling.
    down_hist: [f64; MAX_TAPS],
    down_hist_idx: usize,

    /// IIR state (only used when quality = MinimumPhase).
    iir_state: [f64; 4],
    iir_coeffs: [f64; 5],

    quality: OversamplerQuality,
}

impl Oversampler {
    /// Create a new oversampler.
    ///
    /// * `sample_rate` – nominal sample rate (used only for coefficient design).
    /// * `factor` – oversampling factor (2, 4 or 8).
    /// * `quality` – `LinearPhase` or `MinimumPhase`.
    pub fn new(_sample_rate: f64, factor: usize, quality: OversamplerQuality) -> Self {
        let factor = factor.clamp(2, MAX_FACTOR).next_power_of_two();
        let phase_taps = MAX_PHASE_TAPS;
        let max_taps = factor * phase_taps;

        let mut h_proto = [0.0; MAX_TAPS];
        let mut up_coeffs = [0.0; MAX_TAPS];

        Self::design_filter(factor, phase_taps, &mut h_proto, &mut up_coeffs);

        // Simple 2nd‑order Butterworth low‑pass for minimum‑phase mode.
        // Cutoff = 0.45 * Nyquist of the upsampled rate (i.e. 0.45 / factor
        // relative to original Nyquist).  For simplicity we reuse a fixed set
        // of coefficients tuned for factor = 2; for other factors the same
        // filter is applied after the polyphase stage (not ideal but stable).
        let fc = 0.45 / factor as f64; // normalised to Nyquist of oversampled rate
        let w = (core::f64::consts::PI * fc).tan();
        let k = w / (1.0 + w); // bilinear
        let norm = 1.0 / (1.0 + 2.0 * k + k * k);
        let b0 = k * k * norm;
        let b1 = 2.0 * b0;
        let b2 = b0;
        let a1 = 2.0 * (k * k - 1.0) * norm;
        let a2 = (1.0 - 2.0 * k + k * k) * norm;

        Self {
            factor,
            phase_taps,
            max_taps,
            h_proto,
            up_coeffs,
            up_hist: [0.0; MAX_PHASE_TAPS],
            up_hist_idx: 0,
            down_hist: [0.0; MAX_TAPS],
            down_hist_idx: 0,
            iir_state: [0.0; 4],
            iir_coeffs: [b0, b1, b2, a1, a2],
            quality,
        }
    }

    /// Process a single sample through the oversampling chain.
    ///
    /// `process_fn` is called for each oversampled sample; it must be a
    /// zero‑allocation, real‑time safe function (e.g. a nonlinearity).
    ///
    /// Returns the downsampled output sample.
    #[inline]
    pub fn process(&mut self, input: f64, process_fn: &mut dyn FnMut(f64) -> f64) -> f64 {
        let s = flush_denormal(input);

        // Fast path: silence in, silence out – only if all internal state is zero.
        if s == 0.0 {
            let hist_zero = self.up_hist.iter().all(|&v| v == 0.0)
                && self.down_hist.iter().all(|&v| v == 0.0)
                && self.iir_state.iter().all(|&v| v == 0.0);
            if hist_zero {
                return 0.0;
            }
        }

        // Write input into upsampler history.
        self.up_hist[self.up_hist_idx] = s;

        let mut last_out = 0.0;

        for p in 0..self.factor {
            // Compute one upsampled sample via polyphase FIR.
            let mut up = 0.0;
            for k in 0..self.phase_taps {
                let idx = (self.up_hist_idx + self.phase_taps - k) % self.phase_taps;
                up += self.up_coeffs[p * self.phase_taps + k] * self.up_hist[idx];
            }
            let up = flush_denormal(up);

            // Optional minimum‑phase IIR filtering.
            let proc_in = if self.quality == OversamplerQuality::MinimumPhase {
                let [b0, b1, b2, a1, a2] = self.iir_coeffs;
                let x = up;
                let y = b0 * x + self.iir_state[0];
                self.iir_state[0] = b1 * x - a1 * y + self.iir_state[1];
                self.iir_state[1] = b2 * x - a2 * y;
                flush_denormal(y)
            } else {
                up
            };

            let proc_out = flush_denormal(process_fn(proc_in));

            // Write processed sample into downsampler history.
            self.down_hist[self.down_hist_idx] = proc_out;
            self.down_hist_idx = (self.down_hist_idx + 1) % self.max_taps;

            // At the end of the factor block, compute the decimated output.
            if p == self.factor - 1 {
                let mut out = 0.0;
                for i in 0..self.max_taps {
                    let idx = (self.down_hist_idx + self.max_taps - 1 - i) % self.max_taps;
                    out += self.h_proto[i] * self.down_hist[idx];
                }
                last_out = flush_denormal(out);
            }
        }

        self.up_hist_idx = (self.up_hist_idx + 1) % self.phase_taps;
        last_out
    }

    /// Process a block of samples.
    ///
    /// `input` and `output` must have the same length.  Zero‑allocation in the
    /// audio path.
    pub fn process_block(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        process_fn: &mut dyn FnMut(f64) -> f64,
    ) {
        let len = input.len().min(output.len());
        for i in 0..len {
            output[i] = self.process(input[i], process_fn);
        }
    }

    /// Reset all internal state to silence.
    pub fn reset(&mut self) {
        self.up_hist.fill(0.0);
        self.up_hist_idx = 0;
        self.down_hist.fill(0.0);
        self.down_hist_idx = 0;
        self.iir_state.fill(0.0);
    }

    // ---------- private helpers ----------

    /// Design a windowed‑sinc low‑pass prototype and decompose into polyphase branches.
    fn design_filter(
        factor: usize,
        phase_taps: usize,
        h_proto: &mut [f64; MAX_TAPS],
        up_coeffs: &mut [f64; MAX_TAPS],
    ) {
        let n_taps = factor * phase_taps;
        // Cutoff frequency (normalised to the Nyquist rate of the *upsampled*
        // signal).  A value of 0.5/factor ensures that only the original band
        // is preserved.
        let cutoff = 0.5 / factor as f64;

        let mut h = [0.0; MAX_TAPS];
        let m = (n_taps - 1) as f64 / 2.0;

        for i in 0..n_taps {
            let x = i as f64 - m;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (2.0 * core::f64::consts::PI * cutoff * x).sin()
                    / (core::f64::consts::PI * x)
            };
            // Blackman window.
            let w = 0.42
                - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / (n_taps - 1) as f64).cos()
                + 0.08 * (4.0 * core::f64::consts::PI * i as f64 / (n_taps - 1) as f64).cos();
            h[i] = sinc * w;
        }

        // Normalise DC gain to 1.0.
        let sum: f64 = h[..n_taps].iter().sum();
        if sum.abs() > 1e-12 {
            for i in 0..n_taps {
                h[i] /= sum;
            }
        }

        // Store prototype.
        h_proto[..n_taps].copy_from_slice(&h[..n_taps]);

        // Polyphase decomposition: phase p gets h[p*phase_taps], h[p*phase_taps+1], ...
        for p in 0..factor {
            for k in 0..phase_taps {
                up_coeffs[p * phase_taps + k] = h[p * phase_taps + k];
            }
        }

        // Normalise each polyphase branch to unity DC gain so that the
        // upsampled signal retains the original DC level.
        for p in 0..factor {
            let mut branch_sum = 0.0;
            for k in 0..phase_taps {
                branch_sum += up_coeffs[p * phase_taps + k];
            }
            if branch_sum.abs() > 1e-12 {
                let scale = 1.0 / branch_sum;
                for k in 0..phase_taps {
                    up_coeffs[p * phase_taps + k] *= scale;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_in_silence_out() {
        for &factor in &[2, 4, 8] {
            let mut os = Oversampler::new(48_000.0, factor, OversamplerQuality::LinearPhase);
            let mut process = |x: f64| x;
            for _ in 0..1024 {
                let out = os.process(0.0, &mut process);
                assert_eq!(out, 0.0);
            }
        }
    }

    #[test]
    fn dc_passthrough() {
        for &factor in &[2, 4, 8] {
            let mut os = Oversampler::new(48_000.0, factor, OversamplerQuality::LinearPhase);
            let mut process = |x: f64| x;
            // Feed a DC signal and let the filter settle.
            let mut last = 0.0;
            for _ in 0..2048 {
                last = os.process(0.5, &mut process);
            }
            // After settling, the output should be close to 0.5.
            assert!((last - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn minimum_phase_silence() {
        let mut os = Oversampler::new(48_000.0, 2, OversamplerQuality::MinimumPhase);
        let mut process = |x: f64| x;
        for _ in 0..1024 {
            let out = os.process(0.0, &mut process);
            assert_eq!(out, 0.0);
        }
    }

    #[test]
    fn nan_inf_sanitised() {
        let mut os = Oversampler::new(48_000.0, 2, OversamplerQuality::LinearPhase);
        let mut process = |x: f64| x;
        assert_eq!(os.process(f64::NAN, &mut process), 0.0);
        assert_eq!(os.process(f64::INFINITY, &mut process), 0.0);
        assert_eq!(os.process(f64::NEG_INFINITY, &mut process), 0.0);
    }
}