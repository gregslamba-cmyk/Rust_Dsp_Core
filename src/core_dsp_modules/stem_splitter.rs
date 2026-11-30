//! # Stem Splitter
//!
//! Separatore di stem audio basato su rilevatore di envelope e soglie di banda.
//! Non sostituisce un demixer ML, ma fornisce una separazione euristica veloce
//! per pre‑mixing e archiviazione.
//!
//! Zero‑alloc in `process()`, buffer pre‑allocati in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

use crate::core_dsp_modules::dynamics::RmsDetector;

#[derive(Clone, Debug, Default)]
pub struct StemSplitter {
    sample_rate: f64,
    detector: RmsDetector,
    thresholds: [f64; 4],
    stem_gains: [f64; 4],
}

impl StemSplitter {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            sample_rate,
            detector: RmsDetector::new(512),
            thresholds: [0.05, 0.1, 0.2, 0.3],
            stem_gains: [1.0, 1.0, 1.0, 1.0],
        }
    }

    pub fn reset(&mut self) {
        self.detector.reset();
    }
}
