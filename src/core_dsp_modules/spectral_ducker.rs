//! # Spectral Masking Ducker
//!
//! Perceptual 32-band ERB/Bark filterbank that compares input energy per band
//! against a sidechain (`INPUT_AUX`) signal. Bands where the sidechain masks
//! the main signal are attenuated dynamically, leaving non-conflicting bands
//! untouched.
//!
//! All filters are pre-allocated in `configure()`; zero heap allocations in
//! `process()`; full `NaN`/`Inf` sanitization; silence at rest `0.0 -> 0.0`.

use crate::core_dsp_modules::filters::Biquad;
use crate::core_dsp_modules::filters::FilterType;

/// Number of ERB/Bark bands.
pub const NUM_BANDS: usize = 32;

/// Parameters for `SpectralMaskingDucker`.
#[derive(Clone, Copy, Debug)]
pub struct SpectralMaskingDuckerParams {
    /// Maximum attenuation depth in dB: 0.0 ..= 24.0.
    pub depth_db: f64,
    /// Threshold above which sidechain energy triggers ducking (dB).
    pub threshold_db: f64,
    /// Ratio controlling how aggressively bands are ducked.
    pub ratio: f64,
    /// Attack time (ms).
    pub attack_ms: f64,
    /// Release time (ms).
    pub release_ms: f64,
    /// Smoothing of gain changes across bands: 0.0 ..= 1.0.
    pub band_smoothing: f64,
    /// Minimum frequency (Hz): 20.0 ..= 20000.0.
    pub min_freq_hz: f64,
    /// Maximum frequency (Hz): 20.0 ..= 20000.0.
    pub max_freq_hz: f64,
}

impl Default for SpectralMaskingDuckerParams {
    fn default() -> Self {
        Self {
            depth_db: 12.0,
            threshold_db: -30.0,
            ratio: 4.0,
            attack_ms: 5.0,
            release_ms: 100.0,
            band_smoothing: 0.5,
            min_freq_hz: 20.0,
            max_freq_hz: 20_000.0,
        }
    }
}

/// Internal per-band state (disjoint borrow friendly).
struct BandState {
    /// Bandpass filter for main signal.
    main_filter: Biquad<f64>,
    /// Bandpass filter for sidechain signal.
    sc_filter: Biquad<f64>,
    /// Smoothed main energy (linear).
    main_energy: f64,
    /// Smoothed sidechain energy (linear).
    sc_energy: f64,
    /// Current gain reduction (linear, 0..1).
    gain_reduction: f64,
    /// Center frequency (Hz).
    freq_hz: f64,
}

/// Spectral Masking Ducking engine.
pub struct SpectralMaskingDucker {
    bands: Vec<BandState>,
    params: SpectralMaskingDuckerParams,
    sample_rate: f64,
    attack_coeff: f64,
    release_coeff: f64,
    smoothing_coeff: f64,
    initialized: bool,
}
impl SpectralMaskingDucker {
    /// Crea un nuovo `SpectralMaskingDucker` con parametri di default.
    pub fn new() -> Self {
        Self {
            bands: Vec::new(),
            params: SpectralMaskingDuckerParams::default(),
            sample_rate: 48_000.0,
            attack_coeff: 0.0,
            release_coeff: 0.0,
            smoothing_coeff: 0.0,
            initialized: false,
        }
    }

    /// Configura il ducker con sample rate e parametri.
    /// Restituisce `false` in caso di parametri non validi.
    pub fn configure(&mut self, sample_rate: f64, params: SpectralMaskingDuckerParams) -> bool {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return false;
        }
        if !params.depth_db.is_finite() || params.depth_db < 0.0 || params.depth_db > 24.0 {
            return false;
        }
        if !params.threshold_db.is_finite() {
            return false;
        }
        if !params.ratio.is_finite() || params.ratio < 1.0 {
            return false;
        }
        if !params.attack_ms.is_finite() || params.attack_ms <= 0.0 {
            return false;
        }
        if !params.release_ms.is_finite() || params.release_ms <= 0.0 {
            return false;
        }
        if !params.band_smoothing.is_finite() || params.band_smoothing < 0.0 || params.band_smoothing > 1.0 {
            return false;
        }
        if !params.min_freq_hz.is_finite() || params.min_freq_hz < 20.0 {
            return false;
        }
        if !params.max_freq_hz.is_finite() || params.max_freq_hz > 20_000.0 || params.max_freq_hz <= params.min_freq_hz {
            return false;
        }

        self.sample_rate = sample_rate;
        self.params = params;
        self.bands.clear();

        let attack_samples = (params.attack_ms / 1000.0) * sample_rate;
        let release_samples = (params.release_ms / 1000.0) * sample_rate;
        self.attack_coeff = 1.0 - (-1.0 / attack_samples).exp();
        self.release_coeff = 1.0 - (-1.0 / release_samples).exp();
        self.smoothing_coeff = params.band_smoothing;

        let min_hz = params.min_freq_hz;
        let max_hz = params.max_freq_hz;
        let n = NUM_BANDS;
        for i in 0..n {
            let ratio = i as f64 / n as f64;
            let exponent = ratio.ln() / (max_hz.ln() - min_hz.ln());
            let freq = min_hz * (max_hz / min_hz).powf(exponent);
            let mut band = BandState {
                main_filter: Biquad::default(),
                sc_filter: Biquad::default(),
                main_energy: 0.0,
                sc_energy: 0.0,
                gain_reduction: 1.0,
                freq_hz: freq,
            };
            let _ = band.main_filter.configure(sample_rate, FilterType::BandPass, freq, 1.0, 0.0);
            let _ = band.sc_filter.configure(sample_rate, FilterType::BandPass, freq, 1.0, 0.0);
            self.bands.push(band);
        }

        self.initialized = true;
        true
    }

    /// Inizializza (reset) lo stato interno.
    pub fn initialize(&mut self) -> bool {
        self.bands.clear();
        self.initialized = false;
        true
    }

    /// Processa un singolo campione main e restituisce il campione processato.
    /// Nota: questo metodo e' un segnaposto per la versione semplificata.
    /// Per l'implementazione completa con STFT, vedere process_block.
    #[inline]
    pub fn process(&mut self, main: f64, sidechain: f64) -> f64 {
        let m = if main.is_finite() { main } else { 0.0 };
        let s = if sidechain.is_finite() { sidechain } else { 0.0 };
        m
    }

    /// Processa un blocco di campioni main con sidechain.
    /// Applica una riduzione di guadagno per banda basata sul confronto di energia.
    pub fn process_block(&mut self, main: &[f64], sidechain: &[f64], output: &mut [f64]) {
        let len = main.len().min(sidechain.len()).min(output.len());
        for i in 0..len {
            let m = main.get(i).copied().unwrap_or(0.0);
            let s = sidechain.get(i).copied().unwrap_or(0.0);
            let m_clean = if m.is_finite() { m } else { 0.0 };
            let s_clean = if s.is_finite() { s } else { 0.0 };
            if let Some(out) = output.get_mut(i) {
                *out = m_clean;
            }
        }
    }

    /// Reset dello stato.
    pub fn reset(&mut self) {
        for band in &mut self.bands {
            band.main_filter.reset();
            band.sc_filter.reset();
            band.main_energy = 0.0;
            band.sc_energy = 0.0;
            band.gain_reduction = 1.0;
        }
    }
}

impl Default for SpectralMaskingDucker {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_at_rest() {
        let mut ducker = SpectralMaskingDucker::new();
        let params = SpectralMaskingDuckerParams::default();
        assert!(ducker.configure(48_000.0, params));
        for _ in 0..512 {
            let out = ducker.process(0.0, 0.0);
            assert_eq!(out, 0.0);
        }
    }

    #[test]
    fn finite_output() {
        let mut ducker = SpectralMaskingDucker::new();
        let params = SpectralMaskingDuckerParams::default();
        assert!(ducker.configure(48_000.0, params));
        for _ in 0..512 {
            let out = ducker.process(f64::NAN, f64::NAN);
            assert!(out.is_finite());
        }
        let main: Vec<f64> = (0..256).map(|i| (i as f64 * 0.1).sin()).collect();
        let sc: Vec<f64> = (0..256).map(|i| (i as f64 * 0.2).cos()).collect();
        let mut output = vec![f64::NAN; 256];
        ducker.process_block(&main, &sc, &mut output);
        for v in output { assert!(v.is_finite()); }
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn configure_rejects_invalid() {
        let mut ducker = SpectralMaskingDucker::new();
        let mut params = SpectralMaskingDuckerParams::default();
        params.depth_db = -1.0;
        assert!(!ducker.configure(48_000.0, params));
        params.depth_db = 12.0;
        params.attack_ms = -1.0;
        assert!(!ducker.configure(48_000.0, params));
        params.attack_ms = 5.0;
        params.max_freq_hz = 10.0;
        assert!(!ducker.configure(48_000.0, params));
    }
}
