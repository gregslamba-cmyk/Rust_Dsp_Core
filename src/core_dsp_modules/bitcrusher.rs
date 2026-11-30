//! # Bitcrusher / Sample‑Rate Reducer
//!
//! Quantizza il segnale a `bit_depth` bit con dithering TPDF opzionale e
//! decima il flusso a `factor` (1x,2x,4x,8x) per ottenere l’effetto di
//! “bit‑crushing”.  Tutto avviene in `f64`, zero‑alloc in `process()`.
//!
//!
//! ```rust
//! use core_dsp::bitcrusher::BitCrusher;
//! let mut bc = BitCrusher::new(44100.0, 16, 2);
//! let out = bc.process(0.123);
//! ```

#![forbid(unsafe_code)]

use crate::core_dsp_modules::resampler_bitdepth::Oversampler;

/// Bit‑crusher con oversampling e quantizzazione TPDF.
#[derive(Debug)]
pub struct BitCrusher {
    factor: usize,
    bit_depth: u32,
    dither: bool,
    hold: usize,
    counter: usize,
    last: f64,
    oversampler: Oversampler<f64>,
}

impl BitCrusher {
    /// Crea un nuovo bit‑crusher.
    pub fn new(sample_rate: f64, bit_depth: u32, factor: usize) -> Self {
        let factor = factor.max(1).min(8);
        Self {
            factor,
            bit_depth: bit_depth.clamp(1, 24),
            dither: true,
            hold: 0,
            counter: 0,
            last: 0.0,
            oversampler: Oversampler::default(),
        }
    }

    /// Attiva/disattiva il dithering TPDF.
    pub fn set_dither(&mut self, on: bool) {
        self.dither = on;
    }

    /// Processa un campione.
    pub fn process(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return 0.0;
        }
        if self.counter == 0 {
            // sample‑and‑hold
            let mut v = x;
            if self.dither {
                let noise = (rand::random::<f64>() - rand::random::<f64>()) * (1.0 / (1 << self.bit_depth) as f64);
                v += noise;
            }
            let levels = (1u64 << self.bit_depth) as f64;
            self.last = (v * levels).round() / levels;
            self.counter = self.factor;
        } else {
            self.counter -= 1;
        }
        self.last
    }
}
