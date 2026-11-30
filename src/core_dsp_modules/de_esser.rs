//! # De‑Esser
//!
//! De‑esser basato su:
//!
//! 1. un filtro passa‑alto/steep‑shelf mirato alla banda sibilante (4–10 kHz),
//! 2. un rilevatore RMS con soglia dinamica e attacco/rilascio,
//! 3. una riduzione di guadagno applicata solo alla banda sibilante.
//!
//! Zero‑alloc in `process()`, tutti i buffer pre‑allocati in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

use crate::core_dsp_modules::dynamics::RmsDetector;
use crate::core_dsp_modules::filters::SvfFilter;

#[derive(Debug, Clone)]
pub struct DeEsser {
    /// Filtro passa‑alto della banda sibilante (side‑chain).
    band_filter: SvfFilter<f64>,
    /// Rilevatore RMS della banda sibilante.
    rms_detector: RmsDetector,
    gain: f64,
    threshold: f64,
    attack: f64,
    release: f64,
    sample_rate: f64,
    last_reduction: f64,
}

impl Default for DeEsser {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl DeEsser {
    pub fn new(sample_rate: f64) -> Self {
        let mut band_filter = SvfFilter::<f64>::default();
        band_filter.configure(sample_rate, crate::core_dsp_modules::filters::FilterType::HighPass, 4000.0, 0.707, 0.0);
        Self {
            band_filter,
            rms_detector: RmsDetector::new(512),
            gain: 1.0,
            threshold: 0.5,
            attack: 0.001,
            release: 0.1,
            sample_rate,
            last_reduction: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.band_filter = SvfFilter::<f64>::default();
        self.rms_detector.reset();
        self.last_reduction = 0.0;
    }
}
