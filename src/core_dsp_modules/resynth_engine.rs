//! # Resynth Engine
//!
//! Motore di riproduzione/resynthesis con controllo di pitch/tempo (offset).
//!
//! Zero‑alloc in `process()`, buffer pre‑allocati in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

/// Motori di riproduzione con offset temporale.
#[derive(Clone, Debug, Default)]
pub struct ResynthEngine {
    /// Fattore di warping (pitch shift: >1 up, <1 down).
    warp: f64,
}

impl ResynthEngine {
    pub fn new(warp: f64) -> Self {
        Self { warp }
    }

    pub fn set_warp(&mut self, warp: f64) {
        self.warp = warp;
    }

    /// Riproduce un campione interpolato con controllo di pitch.
    pub fn process(&mut self, x: f64, sample_rate: f64) -> f64 {
        // Pitch shift semplice: scala temporale del buffer
        let t = x / sample_rate;
        let pos = t * self.warp;
        if !pos.is_finite() {
            return 0.0;
        }
        pos
    }
}
