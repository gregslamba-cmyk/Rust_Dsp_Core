//! # Inductor Equalizer Core
//!
//! Reusable DSP core for a 4-band inductor-style equalizer.
//! Order: HPF -> LF Shelf -> MF Bell -> HF Shelf using TPT/ZDF SVF filters.
//! f64 precision, zero heap allocations in process(), NaN/Inf sanitized.
//!
//! Copyright (c) 2026 Alberto Gregorio Ferraris. All rights reserved.

#![forbid(unsafe_code)]
use crate::core_dsp_modules::filters::FilterType;
use crate::core_dsp_modules::zdf_filters::ZdfSvf;

const HF_FREQ_HZ: f64 = 12_000.0;

pub struct InductorEq {
    hpf: ZdfSvf,
    lf: ZdfSvf,
    mf: ZdfSvf,
    hf: ZdfSvf,
    sample_rate: f64,
    hpf_enabled: bool,
}

impl Default for InductorEq {
    fn default() -> Self { Self::new(48_000.0) }
}

impl InductorEq {
    pub fn new(sr: f64) -> Self {
        let sr = if sr.is_finite() && sr > 0.0 { sr } else { 48_000.0 };
        Self {
            hpf: ZdfSvf::new(),
            lf: ZdfSvf::new(),
            mf: ZdfSvf::new(),
            hf: ZdfSvf::new(),
            sample_rate: sr,
            hpf_enabled: false,
        }
    }

    pub fn configure(&mut self, sr: f64) -> bool {
        if !sr.is_finite() || sr <= 0.0 { return false; }
        self.sample_rate = sr;
        true
    }

    pub fn reset(&mut self) { self.hpf.reset(); self.lf.reset(); self.mf.reset(); self.hf.reset(); }

    pub fn set_hpf(&mut self, freq_hz: f64) {
        let f = if freq_hz.is_finite() && freq_hz > 0.0 { freq_hz } else { 0.0 };
        if f > 0.0 {
            self.hpf_enabled = self
                .hpf
                .configure(self.sample_rate, FilterType::HighPass, f, 0.707, 0.0, 0.0);
        } else {
            self.hpf_enabled = false;
            self.hpf.reset();
        }
    }

    pub fn set_lf_shelf(&mut self, freq_hz: f64, gain_db: f64) {
        let f = if freq_hz.is_finite() && freq_hz > 0.0 { freq_hz } else { 0.0 };
        let g = if gain_db.is_finite() { gain_db.clamp(-16.0, 16.0) } else { 0.0 };
        if f > 0.0 {
            let _ = self.lf.configure(self.sample_rate, FilterType::LowShelf, f, 1.0, g, 0.0);
        }
    }

    pub fn set_mf_bell(&mut self, freq_hz: f64, gain_db: f64, q: f64) {
        let f = if freq_hz.is_finite() && freq_hz > 0.0 { freq_hz } else { 0.0 };
        let g = if gain_db.is_finite() { gain_db.clamp(-18.0, 18.0) } else { 0.0 };
        let q = if q.is_finite() && q > 0.0 { q.clamp(0.2, 4.0) } else { 1.0 };
        if f > 0.0 {
            let _ = self.mf.configure(self.sample_rate, FilterType::Bell, f, q, g, 0.0);
        }
    }

    pub fn set_hf_shelf(&mut self, gain_db: f64) {
        let g = if gain_db.is_finite() { gain_db.clamp(-16.0, 16.0) } else { 0.0 };
        let _ = self.hf.configure(self.sample_rate, FilterType::HighShelf, HF_FREQ_HZ, 1.0, g, 0.0);
    }

    #[inline]
    pub fn process(&mut self, input: f64) -> f64 {
        if !input.is_finite() { return 0.0; }
        let x = if self.hpf_enabled {
            self.hpf.process(input)
        } else {
            input
        };
        let x = self.lf.process(x);
        let x = self.mf.process(x);
        let out = self.hf.process(x);
        if out.is_finite() { out } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::InductorEq;
    #[test] fn silence_in_silence_out() { let mut e = InductorEq::new(48_000.0); assert_eq!(e.process(0.0),0.0); }
    #[test] fn finite_output() { let mut e = InductorEq::new(48_000.0); e.set_lf_shelf(60.0, 6.0); e.set_mf_bell(700.0, 4.0, 1.0); e.set_hf_shelf(3.0); for i in 0..100 { let y=e.process((i as f64*0.01).sin()); assert!(y.is_finite()); } }
}