//! # Phase‑Vocoder / Basic Vocoder Engine (stub)
//!
//! Versione minimale per mantenere API senza dipendenze FFT pesanti.
//! Da sostituire con implementazione completa quando necessario.

#![forbid(unsafe_code)]

/// Vocoder elementare a pass-through.
pub struct Vocoder {
    sample_rate: f64,
}

impl Default for Vocoder {
    fn default() -> Self {
        Self::new(44100.0, 0)
    }
}

impl Vocoder {
    /// Crea un nuovo vocoder con il sample rate specificato.
    pub fn new(sample_rate: f64, _fft_size: usize) -> Self {
        Self { sample_rate }
    }

    /// Frequenza della portante in Hz (no-op per stub).
    pub fn set_carr_freq(&mut self, _freq: f64) {}

    /// Processa un blocco: pass-through identity.
    pub fn process(&mut self, input: &[f64], output: &mut [f64]) {
        let len = input.len().min(output.len());
        output[..len].copy_from_slice(&input[..len]);
    }
}
