//! # Transient Designer
//!
//! Doppio inviluppo Attack/Sustain differenziale con controllo indipendente di
//! Attack e Sustain, più rilevamento adattivo dei transienti.
//! `f64`, zero allocazioni heap in `process()`, silenzio `0.0 -> 0.0`.

#![allow(clippy::too_many_arguments)]

/// Parametri del Transient Designer.
#[derive(Clone, Copy, Debug, Default)]
pub struct TransientDesignerParams {
    /// Forza di potenziamento attacco: 0.0 ..= 1.0 (0 = nessun cambiamento).
    pub attack: f64,
    /// Forza di potenziamento/attenuazione sustain: -1.0 ..= 1.0.
    pub sustain: f64,
    /// Tempo di attacco della rilevazione in ms.
    pub attack_ms: f64,
    /// Tempo di release della rilevazione in ms.
    pub release_ms: f64,
    /// Soglia di rilevazione transiente (0..1).
    pub threshold: f64,
}

/// Inviluppo differenziale Attack/Sustain con rilevamento adattivo dei transienti.
pub struct TransientDesigner {
    sample_rate: f64,
    attack_coeff: f64,
    sustain_coeff: f64,
    attack_env: f64,
    sustain_env: f64,
    prev_envelope: f64,
    attack: f64,
    sustain: f64,
    threshold: f64,
}

impl TransientDesigner {
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            attack_coeff: 0.9,
            sustain_coeff: 0.005,
            attack_env: 0.0,
            sustain_env: 0.0,
            prev_envelope: 0.0,
            attack: 0.0,
            sustain: 0.0,
            threshold: 0.3,
        }
    }

    pub fn configure(&mut self, sample_rate: f64, attack_ms: f64, release_ms: f64) -> bool {
        if !sample_rate.is_finite() || sample_rate <= 0.0
            || !attack_ms.is_finite() || attack_ms <= 0.0
            || !release_ms.is_finite() || release_ms <= 0.0
        {
            return false;
        }
        self.sample_rate = sample_rate;
        let a = (attack_ms / 1000.0) * sample_rate;
        let r = (release_ms / 1000.0) * sample_rate;
        self.attack_coeff = 1.0 - (-1.0 / a).exp();
        self.sustain_coeff = 1.0 - (-1.0 / r).exp();
        self.reset();
        true
    }

    pub fn set_parameters(&mut self, attack: f64, sustain: f64, threshold: f64) {
        self.attack = if attack.is_finite() { attack.clamp(0.0, 1.0) } else { 0.0 };
        self.sustain = if sustain.is_finite() { sustain.clamp(-1.0, 1.0) } else { 0.0 };
        self.threshold = if threshold.is_finite() { threshold.clamp(0.0, 1.0) } else { 0.3 };
    }

    /// Processa un singolo campione restituendo (transient, sustain).
    #[inline]
    pub fn process(&mut self, input: f64) -> (f64, f64) {
        let x = if input.is_finite() { input } else { 0.0 };
        let ax = x.abs();
        let envelope = if ax > self.prev_envelope {
            ax
        } else {
            self.prev_envelope - self.sustain_coeff * (self.prev_envelope - ax).max(0.0)
        };
        self.prev_envelope = envelope;

        let resid = x - self.sustain_env;
        let transient_detected = resid.abs() > self.threshold * envelope.max(1e-6);
        if transient_detected {
            self.attack_env += self.attack_coeff * (ax - self.attack_env);
        }
        self.sustain_env += self.sustain_coeff * (envelope - self.sustain_env);

        let transient = if transient_detected {
            x * (1.0 + self.attack)
        } else {
            x * (1.0 - self.attack * 0.1)
        };
        let sustain = self.sustain_env;
        if transient.is_finite() && sustain.is_finite() {
            (transient, sustain)
        } else {
            (0.0, 0.0)
        }
    }

    pub fn process_block(&mut self, input: &[f64], transient: &mut [f64], sustain: &mut [f64]) {
        let len = input.len().min(transient.len()).min(sustain.len());
        for i in 0..len {
            let (t, s) = self.process(input.get(i).copied().unwrap_or(0.0));
            if let Some(tslot) = transient.get_mut(i) { *tslot = t; }
            if let Some(sslot) = sustain.get_mut(i) { *sslot = s; }
        }
    }

    pub fn reset(&mut self) {
        self.attack_env = 0.0;
        self.sustain_env = 0.0;
        self.prev_envelope = 0.0;
    }

    pub fn initialize(&mut self, sample_rate: f64) -> bool {
        if !sample_rate.is_finite() || sample_rate <= 0.0 { return false; }
        self.sample_rate = sample_rate;
        self.attack_coeff = 0.9;
        self.sustain_coeff = 0.005;
        self.reset();
        true
    }
}

impl Default for TransientDesigner {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_at_rest() {
        let mut td = TransientDesigner::new();
        assert!(td.configure(48_000.0, 5.0, 50.0));
        for _ in 0..512 {
            let (t, s) = td.process(0.0);
            assert_eq!(t, 0.0);
            assert_eq!(s, 0.0);
        }
    }

    #[test]
    fn transient_attack_amplified() {
        let mut td = TransientDesigner::new();
        assert!(td.configure(48_000.0, 5.0, 50.0));
        td.set_parameters(1.0, 0.0, 0.3);
        td.process(0.0);
        td.process(0.0);
        let (t, _) = td.process(0.9);
        assert!(t > 0.9);
    }

    #[test]
    fn finite_output() {
        let mut td = TransientDesigner::new();
        assert!(td.configure(48_000.0, 5.0, 50.0));
        td.set_parameters(1.0, 0.0, 0.3);
        for _ in 0..512 {
            let (t, s) = td.process(f64::NAN);
            assert!(t.is_finite() && s.is_finite());
        }
        let input: Vec<f64> = (0..256).map(|i| (i as f64 * 0.1).sin()).collect();
        let mut tr = vec![f64::NAN; 256];
        let mut su = vec![f64::NAN; 256];
        td.process_block(&input, &mut tr, &mut su);
        for v in tr { assert!(v.is_finite()); }
        for v in su { assert!(v.is_finite()); }
    }
}
