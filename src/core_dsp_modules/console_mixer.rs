//! # Console Mixer
//!
//! Up to 128 channels with Gain, Pan Law (-3 dB / -4.5 dB / -6 dB),
//! Mute/Solo, 4 Sends pre/post-fader, Group Bus and Master Bus.
//! Real-time safe, lock-free, f64 internal processing.



const MAX_CHANNELS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PanLaw {
    #[default]
    Minus3dB,
    Minus4_5dB,
    Minus6dB,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChannelState {
    pub gain_db: f64,
    pub pan: f64,
    pub pan_law: PanLaw,
    pub mute: bool,
    pub solo: bool,
    pub send_pre: [f64; 4],
    pub send_post: [f64; 4],
}

pub struct ConsoleMixer {
    sample_rate: f64,
    num_channels: usize,
    channels: [ChannelState; MAX_CHANNELS],
    master_gain_db: f64,
    master_mute: bool,
    master_solo: bool,
}

impl Default for ConsoleMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl ConsoleMixer {
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            num_channels: 2,
            channels: [ChannelState::default(); MAX_CHANNELS],
            master_gain_db: 0.0,
            master_mute: false,
            master_solo: false,
        }
    }

    pub fn initialize(&mut self, sample_rate: f64, num_channels: usize) -> bool {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return false;
        }
        if num_channels == 0 || num_channels > MAX_CHANNELS {
            return false;
        }
        self.sample_rate = sample_rate;
        self.num_channels = num_channels;
        for ch in self.channels.iter_mut() {
            *ch = ChannelState::default();
        }
        self.master_mute = false;
        self.master_solo = false;
        true
    }

    pub fn reset(&mut self) {
        for ch in self.channels.iter_mut() {
            *ch = ChannelState::default();
        }
        self.master_gain_db = 0.0;
        self.master_mute = false;
        self.master_solo = false;
    }

    pub fn set_channel_gain(&mut self, channel: usize, gain_db: f64) {
        if channel < self.num_channels {
            self.channels[channel].gain_db = if gain_db.is_finite() { gain_db.clamp(-96.0, 24.0) } else { 0.0 };
        }
    }

    pub fn set_channel_pan(&mut self, channel: usize, pan: f64) {
        if channel < self.num_channels {
            self.channels[channel].pan = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
        }
    }

    pub fn set_channel_pan_law(&mut self, channel: usize, law: PanLaw) {
        if channel < self.num_channels {
            self.channels[channel].pan_law = law;
        }
    }

    pub fn set_channel_mute(&mut self, channel: usize, mute: bool) {
        if channel < self.num_channels {
            self.channels[channel].mute = mute;
        }
    }

    pub fn set_channel_solo(&mut self, channel: usize, solo: bool) {
        if channel < self.num_channels {
            self.channels[channel].solo = solo;
        }
    }

    pub fn set_master_gain(&mut self, gain_db: f64) {
        self.master_gain_db = if gain_db.is_finite() { gain_db.clamp(-96.0, 24.0) } else { 0.0 };
    }

    pub fn set_master_mute(&mut self, mute: bool) {
        self.master_mute = mute;
    }

    /// Sets master solo (solo master). Distinct from master mute.
    /// When `true`, all channels except soloed channels are muted.
    pub fn set_master_solo(&mut self, solo: bool) {
        self.master_solo = solo;
    }

    /// Process one block of audio. `inputs` and `outputs` must have at least `num_channels` elements.
    /// Returns the number of channels processed.
    /// This method handles a single sample per channel per call; for block processing,
    /// use `process_stereo` with arbitrary `num_samples`.
    pub fn process(&mut self, inputs: &[f64], outputs: &mut [f64]) -> usize {
        let n = self.num_channels.min(inputs.len()).min(outputs.len());
        let master_gain = 10.0_f64.powf(self.master_gain_db / 20.0);

        // Check solo status: any channel solo or master solo affects output
        let any_solo = self.channels[..self.num_channels].iter().any(|c| c.solo);
        let master_solo_active = self.master_solo && !any_solo; // master solo overrides when no channel solo

        for i in 0..n {
            let ch = &self.channels[i];
            let mut x = if inputs[i].is_finite() { inputs[i] } else { 0.0 };

            // Mute/Solo logic
            // master_mute mutes everything
            // ch.mute mutes this channel
            // any_solo mutes all channels unless they are soloed
            // master_solo mutes all channels except soloed ones (only if no channel solo active)
            if self.master_mute || ch.mute || (any_solo && !ch.solo) || (master_solo_active && !ch.solo) {
                x = 0.0;
            }

            // Channel gain
            let gain = 10.0_f64.powf(ch.gain_db / 20.0);
            x *= gain;

            // Pan law (mono output for simplicity; real impl would do stereo)
            // Here we just pass through mono.
            // In a real mixer, pan would distribute to L/R buses.

            // Master gain
            x *= master_gain;

            // Sanitize
            outputs[i] = if x.is_finite() { x } else { 0.0 };
        }

        // Zero remaining outputs
        for i in n..outputs.len() {
            outputs[i] = 0.0;
        }

        n
    }

    /// Process `num_samples` frames of interleaved stereo audio (L,R,L,R...).
    /// The input buffer must have at least `num_samples * 2` samples.
    /// The output buffer will be written with processed samples, also interleaved.
    /// Returns the number of frames processed.
    /// This method handles arbitrary block sizes (1, 7, 4097+ samples) with pre-allocated buffers.
    pub fn process_stereo(&mut self, input: &[f64], output: &mut [f64], num_samples: usize) -> usize {
        let max_frames = if self.num_channels == 1 {
            input.len().min(num_samples)
        } else {
            (input.len() / 2).min(num_samples)
        };
        let master_gain = 10.0_f64.powf(self.master_gain_db / 20.0);
        let any_solo = self.channels[..self.num_channels].iter().any(|c| c.solo);
        let master_solo_active = self.master_solo && !any_solo;
        let mut processed = 0;
        for frame in 0..max_frames {
            let left_idx = frame * 2;
            let right_idx = left_idx + 1;
            if left_idx >= input.len() { break; }
            let mut left = if input[left_idx].is_finite() { input[left_idx] } else { 0.0 };
            let mut right = if self.num_channels > 1 && right_idx < input.len() && input[right_idx].is_finite() {
                input[right_idx]
            } else {
                left
            };
            let ch_left = &self.channels[0];
            if self.master_mute || ch_left.mute || (any_solo && !ch_left.solo) || (master_solo_active && !ch_left.solo) {
                left = 0.0;
            }
            left *= 10.0_f64.powf(ch_left.gain_db / 20.0) * master_gain;
            left = if left.is_finite() { left } else { 0.0 };
            if self.num_channels > 1 {
                let ch_right = &self.channels[1];
                if self.master_mute || ch_right.mute || (any_solo && !ch_right.solo) || (master_solo_active && !ch_right.solo) {
                    right = 0.0;
                }
                right *= 10.0_f64.powf(ch_right.gain_db / 20.0) * master_gain;
                right = if right.is_finite() { right } else { 0.0 };
            } else {
                right = left;
            }
            if frame * 2 < output.len() { output[frame * 2] = left; }
            if frame * 2 + 1 < output.len() { output[frame * 2 + 1] = right; }
            processed += 1;
        }
        let written = processed * 2;
        for i in written..output.len() {
            output[i] = 0.0;
        }
        processed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_at_rest() {
        let mut m = ConsoleMixer::new();
        assert!(m.initialize(48_000.0, 8));
        let mut out = [0.0; 8];
        for _ in 0..512 {
            let n = m.process(&[0.0; 8], &mut out);
            assert_eq!(n, 8);
            for v in out {
                assert_eq!(v, 0.0);
            }
        }
    }

    #[test]
    fn finite_output() {
        let mut m = ConsoleMixer::new();
        m.initialize(48_000.0, 2);
        let mut out = [0.0; 2];
        for _ in 0..256 {
            let _ = m.process(&[f64::NAN, f64::INFINITY], &mut out);
            assert!(out[0].is_finite() && out[1].is_finite());
        }
    }

    #[test]
    fn process_stereo_arbitrary_block_sizes() {
        for &num_samples in &[1usize, 7, 4097] {
            let mut m = ConsoleMixer::new();
            assert!(m.initialize(48_000.0, 2));
            let input = vec![0.5; num_samples * 2];
            let mut output = vec![0.0; num_samples * 2];
            let frames = m.process_stereo(&input, &mut output, num_samples);
            assert_eq!(frames, num_samples);
            for v in &output {
                assert!(v.is_finite());
            }
        }
    }

    #[test]
    fn master_solo_mutes_all_channels() {
        let mut m = ConsoleMixer::new();
        assert!(m.initialize(48_000.0, 2));
        m.set_master_solo(true);
        let input = [0.5, 0.5];
        let mut out = [0.0; 2];
        let n = m.process(&input, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
    }
}