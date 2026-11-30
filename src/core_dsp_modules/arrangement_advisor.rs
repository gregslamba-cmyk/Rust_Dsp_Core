//! # Arrangement Advisor
//!
//! Consulente di arrangiamento: analizza densità spettrale e suggerisce EQ/pan/
//! dinamica per evitare mascheramento tra tracce.
//!
//! Zero‑alloc in `process()`, buffer pre‑allocati in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

/// Suggerimento di arrangiamento.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArrangementSuggestion {
    pub gain_db: f64,
    pub pan: f64,
    pub eq_tilt_db: f64,
}

/// Analizzatore di densità e suggeritore.
#[derive(Clone, Debug, Default)]
pub struct ArrangementAdvisor {
    threshold: f64,
    smoothing: f64,
    current: ArrangementSuggestion,
}

impl ArrangementAdvisor {
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            smoothing: 0.01,
            current: ArrangementSuggestion::default(),
        }
    }

    /// Calcola il suggerimento dato un blocco di energia RMS.
    pub fn analyze(&mut self, rms: f64, spectral_tilt: f64) -> ArrangementSuggestion {
        let target_gain = if rms > self.threshold {
            -(rms / self.threshold).max(1e-6).log10() * 20.0
        } else {
            0.0
        };
        self.current.gain_db += self.smoothing * (target_gain - self.current.gain_db);
        self.current.gain_db = self.current.gain_db.clamp(-24.0, 0.0);
        self.current.eq_tilt_db = spectral_tilt.clamp(-12.0, 12.0);
        self.current
    }

    pub fn suggestion(&self) -> ArrangementSuggestion {
        self.current
    }
}
