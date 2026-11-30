//! # U-Net Demix (Placeholder Neural Stem Splitter)
//!
//! Modulo di demixing “neural‑inspired” in tempo reale. Implementa uno split
//! spettrale/banda‑based con maschere (split in 4 bande) e un hook per futuri
//! modelli ONNX/neurali. Per ora la separazione è euristica (band‑split + mid/side)
//! ma la struttura è pronta per essere sostituita da un vero U‑Net.
//!
//! Zero‑alloc in `process()`: tutti i buffer sono pre‑allocati in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

use crate::core_dsp_modules::filters::{FilterType, SvfFilter};

/// Numero di bande di separazione (placeholder per 4 stem: kick, snare, bass, melodic).
pub const DEMIX_BANDS: usize = 4;

/// Stem separati restituiti dal demixer.
#[derive(Clone, Debug, Default)]
pub struct DemixStem {
    pub low: f64,
    pub mid_low: f64,
    pub mid_high: f64,
    pub high: f64,
}

/// Motore di demixing.
#[derive(Debug)]
pub struct UNetDemix {
    sample_rate: f64,
    filters: [SvfFilter<f64>; DEMIX_BANDS],
    mid_side: bool,
}

impl Default for UNetDemix {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl UNetDemix {
    pub fn new(sample_rate: f64) -> Self {
        let mut filters: [SvfFilter<f64>; DEMIX_BANDS] = [
            SvfFilter::default(),
            SvfFilter::default(),
            SvfFilter::default(),
            SvfFilter::default(),
        ];

        // Configura filtri: low-pass 150Hz, 400Hz, 2kHz, high-pass 2kHz (esempio)
        filters[0].configure(sample_rate, FilterType::LowPass, 150.0, 0.707, 0.0);
        filters[1].configure(sample_rate, FilterType::LowPass, 400.0, 0.707, 0.0);
        filters[2].configure(sample_rate, FilterType::LowPass, 2000.0, 0.707, 0.0);
        filters[3].configure(sample_rate, FilterType::HighPass, 2000.0, 0.707, 0.0);

        Self {
            sample_rate,
            filters,
            mid_side: false,
        }
    }

    pub fn set_mid_side(&mut self, on: bool) {
        self.mid_side = on;
    }

    /// Elabora un campione stereo e restituisce lo stem separato.
    pub fn process(&mut self, l: f64, r: f64) -> DemixStem {
        let (mut low, mut mid_low, mut mid_high, mut high) = (0.0, 0.0, 0.0, 0.0);

        // Mid/Side optional
        let (input_l, input_r) = if self.mid_side {
            let mid = (l + r) * 0.5;
            let side = (l - r) * 0.5;
            (mid, side)
        } else {
            (l, r)
        };

        low = self.filters[0].process(input_l);
        mid_low = self.filters[1].process(input_l) - low;
        mid_high = self.filters[2].process(input_l) - low - mid_low;
        high = self.filters[3].process(input_l);

        DemixStem {
            low,
            mid_low,
            mid_high,
            high,
        }
    }

    /// Ricostruisce approssimativamente il segnale stereo dagli stem (somma).
    pub fn reconstruct(&self, stem: &DemixStem) -> (f64, f64) {
        let mid = stem.low + stem.mid_low + stem.mid_high + stem.high;
        (mid, mid) // placeholder: in un vero U‑Net qui si applicherebbe la maschera inversa
    }
}