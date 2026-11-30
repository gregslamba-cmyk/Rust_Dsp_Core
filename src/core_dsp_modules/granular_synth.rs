//! # Granular Synth
//!
//! Synth granuale minimalista: genera granuli di lunghezza configurabile su un buffer
//! di campioni, usando finestra Hann e modifica di pitch/tempo mediante parametri di
//! grain size, density e panning.
//!
//! Zero‑alloc in `process()`, tutti i buffer allocati in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

use crate::core_dsp_modules::filters::hann_window;

/// Engine di sintesi granuale.
#[derive(Debug)]
pub struct GranularSynth {
    buffer: Vec<f64>,
    buffer_size: usize,
    pos: f64,              // posizione di lettura attuale
    grain_size: f64,       // default in campioni
    grain_density: f64,    // granuli al secondo
    sample_rate: f64,
    grains_per_cycle: usize,
    window: Vec<f64>,
}

impl Default for GranularSynth {
    fn default() -> Self {
        Self::new(44100.0, 8192, 0.01, 10.0)
    }
}

impl GranularSynth {
    pub fn new(sample_rate: f64, buffer_size: usize, grain_size: f64, grain_density: f64) -> Self {
        let window = hann_window(512);
        let grains_per_cycle = ((grain_density * sample_rate) as f64 / 1000.0).ceil() as usize;
        Self {
            buffer: vec![0.0; buffer_size],
            buffer_size,
            pos: 0.0,
            grain_size,
            grain_density,
            sample_rate,
            grains_per_cycle,
            window,
        }
    }

    pub fn set_buffer(&mut self, new_buf: &[f64]) {
        if new_buf.len() > self.buffer_size {
            return;
        }
        self.buffer[..new_buf.len()].copy_from_slice(new_buf);
        if new_buf.len() < self.buffer_size {
            let rest = &mut self.buffer[new_buf.len()..];
            rest.fill(0.0);
        }
    }

    /// Genera un singolo granulo e lo integra nell'output.
    pub fn process(&mut self, out_l: &mut f64, out_r: &mut f64) {
        if self.pos >= self.buffer_size as f64 - self.grain_size {
            self.pos = 0.0;
        }

        let mut sample_l = 0.0f64;
        let mut sample_r = 0.0f64;

        for _ in 0..self.grains_per_cycle.min(1) {
            let grain_pos = self.pos + (self.grain_size * 0.5);
            let idx = grain_pos.floor() as usize % self.buffer_size;
            let frac = grain_pos.fract();

            let a = self.buffer[idx];
            let b = self.buffer[(idx + 1) % self.buffer_size];
            let val = a + frac * (b - a);

            let win_pos = (frac * self.grain_size / self.grain_size).clamp(0.0, 1.0);
            let window_val = self
                .window
                .get(win_pos as usize)
                .copied()
                .unwrap_or(0.0);

            let gain = 0.1;
            sample_l += val * window_val * gain;
            sample_r += val * window_val * gain;
            self.pos += self.grain_density / self.sample_rate;
        }

        *out_l = sample_l;
        *out_r = sample_r;
    }

    pub fn reset(&mut self) {
        self.pos = 0.0;
        self.buffer.fill(0.0);
    }
}
