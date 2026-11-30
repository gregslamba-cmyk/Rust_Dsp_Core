//! # Discrete Class-A Preamp Core
//!
//! Reusable DSP core for a transformer-coupled Class-A preamp.
//! Physical order: Input Transformer -> Gain -> Valve -> Output Transformer.
//! f64 precision, zero heap allocations in process(), NaN/Inf sanitized.
//!
//! Copyright (c) 2026 Alberto Gregorio Ferraris. All rights reserved.

#![forbid(unsafe_code)]
use crate::core_dsp_modules::transformer_hysteresis::TransformerHysteresis;
use crate::core_dsp_modules::nonlinear_stages::{process_nonlinear, AcCoupling, NonlinearMode};

const DEFAULT_XOVER_HZ: f64 = 180.0;

pub struct DiscretePreamp {
    input_transformer: TransformerHysteresis,
    output_transformer: TransformerHysteresis,
    ac_out: AcCoupling,
    sample_rate: f64,
    input_imu: f64,
    output_imu: f64,
}

impl Default for DiscretePreamp {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DiscretePreamp {
    pub fn new(sr: f64) -> Self {
        let sr = if sr.is_finite() && sr > 0.0 { sr } else { 48_000.0 };
        let mut it = TransformerHysteresis::new();
        let mut ot = TransformerHysteresis::new();
        it.configure(sr, DEFAULT_XOVER_HZ);
        ot.configure(sr, DEFAULT_XOVER_HZ);
        it.set_slew_limit(sr);
        ot.set_slew_limit(sr);
        let mut ao = AcCoupling::new();
        ao.configure(sr, Some(7.0));
        Self {
            input_transformer: it,
            output_transformer: ot,
            ac_out: ao,
            sample_rate: sr,
            input_imu: 0.5,
            output_imu: 0.5,
        }
    }

    pub fn configure(&mut self, sr: f64) -> bool {
        if !sr.is_finite() || sr <= 0.0 { return false; }
        self.sample_rate = sr;
        if !self.input_transformer.configure(sr, DEFAULT_XOVER_HZ) { return false; }
        if !self.output_transformer.configure(sr, DEFAULT_XOVER_HZ) { return false; }
        self.input_transformer.set_slew_limit(sr);
        self.output_transformer.set_slew_limit(sr);
        let _ = self.ac_out.configure(sr, Some(7.0));
        true
    }

    pub fn set_input_imu(&mut self, imu: f64) { self.input_imu = if imu.is_finite() { imu.clamp(0.0, 1.0) } else { 0.0 }; }
    pub fn set_output_imu(&mut self, imu: f64) { self.output_imu = if imu.is_finite() { imu.clamp(0.0, 1.0) } else { 0.0 }; }
    pub fn reset(&mut self) {
        self.input_transformer.reset();
        self.output_transformer.reset();
        self.ac_out.reset();
    }

    #[inline]
    pub fn process(&mut self, input: f64, gain_db: f64, valve_drive: f64, output_level_db: f64) -> f64 {
        process_sample(self, input, gain_db, valve_drive, output_level_db)
    }
}

#[inline]
pub fn process_sample(
    amp: &mut DiscretePreamp,
    input: f64,
    gain_db: f64,
    valve_drive: f64,
    output_level_db: f64,
) -> f64 {
    if !input.is_finite() { return 0.0; }
    let x = amp.input_transformer.process(input, 1.0 + amp.input_imu, amp.input_imu * 0.6, 0.5);
    let gain_lin = 10.0_f64.powf(gain_db.clamp(-24.0, 24.0) / 20.0);
    let gained = x * gain_lin;
    let valve = process_nonlinear(gained, valve_drive.max(1.0), NonlinearMode::TubeTriode);
    let out_trafo = amp.output_transformer.process(valve, 1.0 + amp.output_imu, amp.output_imu * 0.6, 0.5);
    let level_lin = 10.0_f64.powf(output_level_db.clamp(-24.0, 24.0) / 20.0);
    let out = amp.ac_out.process(out_trafo * level_lin, 0);
    if out.is_finite() { out } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::DiscretePreamp;
    #[test] fn silence_in_silence_out() { let mut p = DiscretePreamp::new(48_000.0); assert_eq!(p.process(0.0,0.0,1.0,0.0),0.0); }
    #[test] fn finite_output() { let mut p = DiscretePreamp::new(48_000.0); for _ in 0..100 { let y=p.process(0.5,6.0,3.0,3.0); assert!(y.is_finite()); } }
}