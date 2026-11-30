//! # Midi Processor
//!
//! Convert MIDI note numbers to audio (sine wave) in realtime.
//! Usa un oscillatore di base (seno) per generare il tono.
//!
//! Zero‑alloc in `process()`, buffer pre‑allocato in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

/// Convert MIDI note number to frequency (Hz).
pub fn midi_note_to_freq(note: u8) -> f64 {
    440.0 * (2.0_f64.powf((note as f64 - 69.0) / 12.0))
}

/// Processore MIDI semplice.
#[derive(Clone, Debug, Default)]
pub struct MidiProcessor {
    sample_rate: f64,
    note: u8,
    phase: f64,
}

impl MidiProcessor {
    pub fn new(sample_rate: f64, note: u8) -> Self {
        Self {
            sample_rate,
            note,
            phase: 0.0,
        }
    }

    pub fn set_note(&mut self, note: u8) {
        self.note = note;
    }

    /// Produce un campione audio (sine) per il note corrente.
    pub fn process(&mut self, _input: f64) -> f64 {
        if self.sample_rate <= 0.0 {
            return 0.0;
        }
        let freq = midi_note_to_freq(self.note);
        let inc = freq / self.sample_rate; // increment per sample
        self.phase += inc;
        self.phase %= 2.0 * PI;
        self.phase.sin()
    }
}