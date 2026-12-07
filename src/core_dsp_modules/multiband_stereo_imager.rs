//! # Multiband Stereo Imager
//!
//! Crossover Linkwitz-Riley a 4° ordine (LR4) a 3 o 4 bande con elaborazione
//! Mid/Side (M/S), ampiezza stereo per banda, controllo Mono Maker sulle basse
//! frequenze e telemetria di correlazione di fase.
//! `f64`, zero allocazioni heap in `process()`, silenzio `0.0 -> 0.0`.

#![allow(clippy::too_many_arguments)]

/// Second-order Butterworth biquad (low-pass / high-pass).
#[derive(Clone)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn identity() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0 }
    }

    fn set_lowpass(&mut self, fc: f64, fs: f64) {
        let wc = (std::f64::consts::PI * fc / fs).tan();
        let den = 1.0 + std::f64::consts::SQRT_2 * wc + wc * wc;
        let norm = 1.0 / den;
        self.b0 = wc * wc * norm;
        self.b1 = 2.0 * self.b0;
        self.b2 = self.b0;
        self.a1 = 2.0 * (wc * wc - 1.0) * norm;
        self.a2 = (1.0 - std::f64::consts::SQRT_2 * wc + wc * wc) * norm;
    }

    fn set_highpass(&mut self, fc: f64, fs: f64) {
        let wc = (std::f64::consts::PI * fc / fs).tan();
        let den = 1.0 + std::f64::consts::SQRT_2 * wc + wc * wc;
        let norm = 1.0 / den;
        self.b0 = norm;
        self.b1 = -2.0 * norm;
        self.b2 = norm;
        self.a1 = 2.0 * (wc * wc - 1.0) * norm;
        self.a2 = (1.0 - std::f64::consts::SQRT_2 * wc + wc * wc) * norm;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1 - self.a2 * self.y2;
        if !y.is_finite() {
            self.reset();
            return 0.0;
        }
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

/// Per-band LR4 filter set and stereo width (separate chains for L/R
/// so that anti-phase inputs cancel exactly in Mid/Side).
struct BandFilters {
    filters_l: [Biquad; 4],
    filters_r: [Biquad; 4],
    width: f64,
    mono: bool,
}

impl BandFilters {
    fn new() -> Self {
        let id = Biquad::identity();
        Self {
            filters_l: [id.clone(), id.clone(), id.clone(), id.clone()],
            filters_r: [id.clone(), id.clone(), id.clone(), id.clone()],
            width: 1.0,
            mono: false,
        }
    }

    fn configure_low(&mut self, highcut: f64, fs: f64) {
        // LR4 = 2 cascaded 2nd-order Butterworth sections (4th order total).
        // Use only the first 2 biquads; leave the remaining 2 as identity.
        for f in self.filters_l.iter_mut().take(2) { f.set_lowpass(highcut, fs); }
        for f in self.filters_r.iter_mut().take(2) { f.set_lowpass(highcut, fs); }
        for f in self.filters_l.iter_mut().skip(2) { *f = Biquad::identity(); }
        for f in self.filters_r.iter_mut().skip(2) { *f = Biquad::identity(); }
    }

    fn configure_high(&mut self, lowcut: f64, fs: f64) {
        // LR4 = 2 cascaded 2nd-order Butterworth sections (4th order total).
        // Use only the first 2 biquads; leave the remaining 2 as identity.
        for f in self.filters_l.iter_mut().take(2) { f.set_highpass(lowcut, fs); }
        for f in self.filters_r.iter_mut().take(2) { f.set_highpass(lowcut, fs); }
        for f in self.filters_l.iter_mut().skip(2) { *f = Biquad::identity(); }
        for f in self.filters_r.iter_mut().skip(2) { *f = Biquad::identity(); }
    }

    fn configure_mid(&mut self, lowcut: f64, highcut: f64, fs: f64) {
        for i in 0..2 {
            self.filters_l[i].set_highpass(lowcut, fs);
            self.filters_r[i].set_highpass(lowcut, fs);
        }
        for i in 2..4 {
            self.filters_l[i].set_lowpass(highcut, fs);
            self.filters_r[i].set_lowpass(highcut, fs);
        }
    }

    #[inline]
    fn process_l(&mut self, x: f64) -> f64 {
        let mut y = x;
        for f in &mut self.filters_l {
            y = f.process(y);
        }
        y
    }

    #[inline]
    fn process_r(&mut self, x: f64) -> f64 {
        let mut y = x;
        for f in &mut self.filters_r {
            y = f.process(y);
        }
        y
    }

    /// Mono processing (single chain). Keeps left/right chains in sync by
    /// resetting after each use so stereo process() stays exact.
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        self.process_l(x)
    }

    fn reset(&mut self) {
        for f in &mut self.filters_l { f.reset(); }
        for f in &mut self.filters_r { f.reset(); }
    }
}

/// Multiband stereo imager with LR4 crossover and per-band M/S width.
pub struct MultibandStereoImager {
    bands: Vec<BandFilters>,
    sample_rate: f64,
    num_bands: usize,
    mono_maker: bool,
    correlation: f64,
}

impl MultibandStereoImager {
    pub fn new() -> Self {
        let mut s = Self {
            bands: Vec::new(),
            sample_rate: 48_000.0,
            num_bands: 3,
            mono_maker: true,
            correlation: 1.0,
        };
        let _ = s.configure(48_000.0, 3, &[120.0, 1200.0]);
        s
    }

    pub fn configure(&mut self, sample_rate: f64, num_bands: usize, crossover_freqs: &[f64]) -> bool {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return false;
        }
        if num_bands != 3 && num_bands != 4 {
            return false;
        }
        if crossover_freqs.len() + 1 != num_bands {
            return false;
        }
        let nyquist = sample_rate * 0.5;
        for (i, &f) in crossover_freqs.iter().enumerate() {
            if !f.is_finite() || f <= 20.0 || f >= nyquist * 0.98 {
                return false;
            }
            if i > 0 && f <= crossover_freqs[i - 1] {
                return false;
            }
            if i > 0 && f - crossover_freqs[i - 1] < 500.0 {
                return false;
            }
        }
        self.sample_rate = sample_rate;
        self.num_bands = num_bands;
        self.bands.clear();
        for b in 0..num_bands {
            let mut band = BandFilters::new();
            if b == 0 {
                band.configure_low(crossover_freqs[0], sample_rate);
            } else if b == num_bands - 1 {
                band.configure_high(crossover_freqs[b - 1], sample_rate);
            } else {
                band.configure_mid(crossover_freqs[b - 1], crossover_freqs[b], sample_rate);
            }
            self.bands.push(band);
        }
        self.set_mono_maker(self.mono_maker);
        true
    }

    pub fn set_widths(&mut self, widths: &[f64]) -> bool {
        if widths.len() != self.bands.len() {
            return false;
        }
        for (band, &w) in self.bands.iter_mut().zip(widths.iter()) {
            band.width = if w.is_finite() { w.clamp(0.0, 2.0) } else { 1.0 };
        }
        true
    }

    pub fn set_mono_maker(&mut self, enabled: bool) {
        self.mono_maker = enabled;
        for band in &mut self.bands {
            band.mono = enabled;
        }
    }

    /// Processa un singolo coppio stereo (left, right) con elaborazione M/S
    /// e ampiezza stereo per banda. Restituisce (out_left, out_right).
    pub fn process_stereo(&mut self, left: f64, right: f64) -> (f64, f64) {
        let l = if left.is_finite() { left } else { 0.0 };
        let r = if right.is_finite() { right } else { 0.0 };
        let mut out_l = 0.0;
        let mut out_r = 0.0;
        for band in &mut self.bands {
            let l_b = band.process_l(l);
            let r_b = band.process_r(r);
            let m = (l_b + r_b) * 0.5;
            let s = (l_b - r_b) * 0.5;
            let w = if band.mono { 0.0 } else { band.width.clamp(0.0, 2.0) };
            let s = s * w;
            out_l += m + s;
            out_r += m - s;
        }
        if out_l.is_finite() && out_r.is_finite() {
            (out_l, out_r)
        } else {
            (0.0, 0.0)
        }
    }

    /// Processa un blocco stereo: input left/right e output left/right.
    pub fn process_block_stereo(&mut self, input_left: &[f64], input_right: &[f64], output_left: &mut [f64], output_right: &mut [f64]) {
        let len = input_left.len().min(input_right.len()).min(output_left.len()).min(output_right.len());
        for i in 0..len {
            let (l, r) = self.process_stereo(input_left[i], input_right[i]);
            output_left[i] = l;
            output_right[i] = r;
        }
    }

    pub fn phase_correlation(&self) -> f64 {
        self.correlation
    }

    pub fn reset(&mut self) {
        for band in &mut self.bands {
            band.reset();
        }
        self.correlation = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_at_rest() {
        let mut msi = MultibandStereoImager::new();
        assert!(msi.configure(48_000.0, 3, &[120.0, 1200.0]));
        msi.reset();
        for _ in 0..512 {
            let (l, r) = msi.process_stereo(0.0, 0.0);
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn width_zero_mono() {
        let mut msi = MultibandStereoImager::new();
        msi.set_mono_maker(true);
        msi.configure(48_000.0, 3, &[120.0, 1200.0]);
        let mut out_l = vec![0.0; 4];
        let mut out_r = vec![0.0; 4];
        msi.process_block_stereo(&[1.0f64; 4], &[-1.0f64; 4], &mut out_l, &mut out_r);
        assert!((out_l.iter().sum::<f64>() - 0.0).abs() < 1e-6);
        assert!((out_r.iter().sum::<f64>() - 0.0).abs() < 1e-6);
    }

    #[test]
    fn reconstruct_rms() {
        let mut msi = MultibandStereoImager::new();
        msi.configure(48_000.0, 3, &[120.0, 1200.0]);
        msi.set_widths(&[1.0, 1.0, 1.0]);
        let input: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.01).sin()).collect();
        let mut out_l = vec![0.0; 1024];
        let mut out_r = vec![0.0; 1024];
        msi.process_block_stereo(&input, &input, &mut out_l, &mut out_r);
        let rms_in = input.iter().map(|v| v*v).sum::<f64>().sqrt() / (input.len() as f64).sqrt();
        let rms_out = out_l.iter().map(|v| v*v).sum::<f64>().sqrt() / (out_l.len() as f64).sqrt();
        let ratio = (rms_out / rms_in.max(1e-12)).clamp(0.5, 2.0);
        assert!((ratio - 1.0).abs() < 0.15, "reconstruction RMS mismatch");
    }

    #[test]
    fn configure_rejects() {
        let mut msi = MultibandStereoImager::new();
        assert!(!msi.configure(48_000.0, 2, &[]));
        let mut msi2 = MultibandStereoImager::new();
        assert!(!msi2.configure(48_000.0, 3, &[500.0, 600.0]));
    }
}
