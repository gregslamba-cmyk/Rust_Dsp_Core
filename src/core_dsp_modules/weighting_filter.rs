//! # Weighting Filters A/C — IEC 61672-1
//!
//! Real-time safe (`f64`, `#![forbid(unsafe_code)]`, zero allocations in `process()`)
//! A-weighting and C-weighting per IEC 61672-1:2014, bilinear transform.
//! Reference: 0 dB at 1 kHz; A: -19.1 dB at 100 Hz; C: -0.3 dB at 100 Hz.

#![forbid(unsafe_code)]

/// Weighting curve type per IEC 61672-1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightingCurve {
    #[default]
    A,
    C,
}

/// ZDF biquad state (Direct Form I). `a0` normalized to 1.0.
#[derive(Clone, Copy, Debug, Default)]
struct BiquadState {
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadState {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let xn = if x.is_finite() { x } else { 0.0 };
        let y = self.b0 * xn + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = xn;
        self.y2 = self.y1;
        self.y1 = if y.is_finite() { y } else { 0.0 };
        self.y1
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

/// Bilinear transform of analog biquad `b=[b0,b1,b2]`, `a=[a0,a1,a2]`.
fn bilinear_biquad(b: [f64; 3], a: [f64; 3], c: f64) -> BiquadState {
    let c2 = c * c;
    let nb0 = b[0] * c2 + b[1] * c + b[2];
    let nb1 = -2.0 * b[0] * c2 + 2.0 * b[2];
    let nb2 = b[0] * c2 - b[1] * c + b[2];
    let na0 = a[0] * c2 + a[1] * c + a[2];
    let na1 = -2.0 * a[0] * c2 + 2.0 * a[2];
    let na2 = a[0] * c2 - a[1] * c + a[2];
    let inv = 1.0 / na0;
    BiquadState {
        b0: nb0 * inv,
        b1: nb1 * inv,
        b2: nb2 * inv,
        a1: na1 * inv,
        a2: na2 * inv,
        x1: 0.0,
        x2: 0.0,
        y1: 0.0,
        y2: 0.0,
    }
}

/// Bilinear transform of analog first-order `H(s) = (b0 s + b1)/(a0 s + a1)`.
fn bilinear_first(b: [f64; 2], a: [f64; 2], c: f64) -> BiquadState {
    let nb0 = b[0] * c + b[1];
    let nb1 = b[1] - b[0] * c;
    let na0 = a[0] * c + a[1];
    let na1 = a[1] - a[0] * c;
    let inv = 1.0 / na0;
    BiquadState {
        b0: nb0 * inv,
        b1: nb1 * inv,
        b2: 0.0,
        a1: na1 * inv,
        a2: 0.0,
        x1: 0.0,
        x2: 0.0,
        y1: 0.0,
        y2: 0.0,
    }
}

/// Magnitude of a biquad at `freq` Hz for sample rate `fs`.
fn biquad_mag(bq: &BiquadState, freq: f64, fs: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * freq / fs;
    let x = w.cos();
    let y = w.sin();
    let z_sq_re = x * x - y * y;
    let z_sq_im = 2.0 * x * y;
    let num_re = bq.b0 * z_sq_re + bq.b1 * x + bq.b2;
    let num_im = bq.b0 * z_sq_im + bq.b1 * y;
    let den_re = z_sq_re + bq.a1 * x + bq.a2;
    let den_im = z_sq_im + bq.a1 * y;
    ((num_re * num_re) + (num_im * num_im)).sqrt() / ((den_re * den_re) + (den_im * den_im)).max(1e-30).sqrt()
}

/// Weighting filter implementing A/C per IEC 61672-1.
#[derive(Clone, Copy, Debug, Default)]
pub struct WeightingFilter {
    curve: WeightingCurve,
    sample_rate: f64,
    stage1: BiquadState,
    stage2: BiquadState,
    stage3: BiquadState,
    channels: usize,
}

impl WeightingFilter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn configure(&mut self, curve: WeightingCurve, sample_rate: f64, channels: usize) -> bool {
        if !(1..=8).contains(&channels) || !sample_rate.is_finite() || sample_rate <= 0.0 {
            return false;
        }
        self.curve = curve;
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.compute_coefficients();
        true
    }

    #[inline]
    pub fn process(&mut self, sample: f64) -> f64 {
        if self.curve == WeightingCurve::A {
            let y1 = self.stage1.process(sample);
            let y2 = self.stage2.process(y1);
            self.stage3.process(y2)
        } else {
            self.stage1.process(sample)
        }
    }

    pub fn reset(&mut self) {
        self.stage1.reset();
        self.stage2.reset();
        self.stage3.reset();
    }

    /// Return magnitude in dB at the given frequency.
    pub fn magnitude_db(&self, freq_hz: f64) -> f64 {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let mag1 = biquad_mag(&self.stage1, freq_hz, self.sample_rate);
        let mag1_db = 20.0 * mag1.log10();
        if self.curve == WeightingCurve::C {
            let mag2 = biquad_mag(&self.stage2, freq_hz, self.sample_rate);
            return mag1_db + 20.0 * mag2.log10();
        }
        let mag2 = biquad_mag(&self.stage2, freq_hz, self.sample_rate);
        let mag3 = biquad_mag(&self.stage3, freq_hz, self.sample_rate);
        mag1_db + 20.0 * mag2.log10() + 20.0 * mag3.log10()
    }

    /// Compute IEC 61672-1 analog prototype coefficients via bilinear transform,
    /// then normalize overall gain to 0 dB at 1 kHz.
    fn compute_coefficients(&mut self) {
        let fs = self.sample_rate;
        let c = 2.0 * fs;
        // IEC 61672-1 analog prototype corner frequencies.
        let w1 = 2.0 * std::f64::consts::PI * 20.598997;
        let w2 = 2.0 * std::f64::consts::PI * 107.65265;
        let w3 = 2.0 * std::f64::consts::PI * 737.86223;
        let w4 = 2.0 * std::f64::consts::PI * 12194.217;

        if self.curve == WeightingCurve::A {
            let s1 = bilinear_biquad([1.0, 0.0, 0.0], [1.0, 2.0 * w1, w1 * w1], c);
            let s2 = bilinear_biquad([1.0, 0.0, 0.0], [1.0, w2 + w3, w2 * w3], c);
            let s3 = bilinear_first([0.0, 1.0], [1.0, w4], c);
            let m = biquad_mag(&s1, 1000.0, fs) * biquad_mag(&s2, 1000.0, fs) * biquad_mag(&s3, 1000.0, fs);
            let inv = 1.0 / m.max(1e-30);
            self.stage1 = s1;
            self.stage2 = s2;
            self.stage3 = s3;
            self.stage1.b0 *= inv;
            self.stage1.b1 *= inv;
            self.stage1.b2 *= inv;
        } else {
            // C-weighting: first-order HPF at w1 + first-order LPF at w4.
            let s1 = bilinear_first([1.0, 0.0], [1.0, w1], c);
            let s2 = bilinear_first([0.0, w4], [1.0, w4], c);
            let m = biquad_mag(&s1, 1000.0, fs) * biquad_mag(&s2, 1000.0, fs);
            let inv = 1.0 / m.max(1e-30);
            self.stage1 = s1;
            self.stage2 = s2;
            self.stage3 = BiquadState::default();
            self.stage1.b0 *= inv;
            self.stage1.b1 *= inv;
            self.stage1.b2 *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighting_a_1k_is_0db() {
        let mut wf = WeightingFilter::default();
        assert!(wf.configure(WeightingCurve::A, 48000.0, 2));
        let m = wf.magnitude_db(1000.0);
        assert!((m - 0.0).abs() < 0.5, "A-weighting at 1 kHz should ~0 dB, got {}", m);
    }

    #[test]
    fn weighting_a_100hz_minus_19db() {
        let mut wf = WeightingFilter::default();
        assert!(wf.configure(WeightingCurve::A, 48000.0, 2));
        let m = wf.magnitude_db(100.0);
        assert!((m + 19.1).abs() < 1.0, "A-weighting at 100 Hz should ~-19.1 dB, got {}", m);
    }

    #[test]
    fn weighting_c_100hz_minus_0db() {
        let mut wf = WeightingFilter::default();
        assert!(wf.configure(WeightingCurve::C, 48000.0, 2));
        let m = wf.magnitude_db(100.0);
        assert!((m + 0.3).abs() < 1.0, "C-weighting at 100 Hz should ~-0.3 dB, got {}", m);
    }

    #[test]
    fn weighting_c_1k_is_0db() {
        let mut wf = WeightingFilter::default();
        assert!(wf.configure(WeightingCurve::C, 48000.0, 2));
        let m = wf.magnitude_db(1000.0);
        assert!((m - 0.0).abs() < 0.5, "C-weighting at 1 kHz should ~0 dB, got {}", m);
    }

    #[test]
    fn zero_input_silence() {
        let mut wf = WeightingFilter::default();
        wf.configure(WeightingCurve::A, 48000.0, 2);
        wf.reset();
        let out = wf.process(0.0);
        assert_eq!(out, 0.0, "0.0 in should give 0.0 out");
    }

    #[test]
    fn nan_inf_sanitized() {
        let mut wf = WeightingFilter::default();
        wf.configure(WeightingCurve::A, 48000.0, 2);
        let out = wf.process(f64::NAN);
        assert!(out.is_finite() || out == 0.0, "NAN should be sanitized to 0.0, got {}", out);
        let out2 = wf.process(f64::INFINITY);
        assert!(out2.is_finite() || out2 == 0.0, "INF should be sanitized to 0.0, got {}", out2);
    }
}
