//! Audio graph compilation and execution engine (Phase 2 - `doit.txt`).
//!
//! Forbids cycles except through explicit [`FeedbackDelayZ1Node`] edges, runs
//! topological sort off-thread in [`AudioGraphBuilder::compile()`], pre-allocates
//! every intermediate [`AudioEdgeBuffer`] (up to [`MAX_AUDIO_CHANNELS`] channels),
//! and executes deterministically in [`CompiledAudioGraph::process()`].

use crate::core_dsp_modules::panic_protection::PanicProtection;
use std::collections::VecDeque;

/// Maximum number of audio channels supported per node in the graph.
pub const MAX_AUDIO_CHANNELS: usize = 128;

// ============================================================================
// Trait DspGraphNode
// ============================================================================

// [Direttore Autorizzato — non modificare senza revisione Cline]
pub trait DspGraphNode: Send {
    fn initialize(&mut self, _sample_rate: f64, _max_block_size: usize) {}
    fn initialize_with_channels(
        &mut self,
        sample_rate: f64,
        max_block_size: usize,
        _num_channels: usize,
    ) {
        self.initialize(sample_rate, max_block_size);
    }
    fn reset(&mut self) {}
    fn latency_samples(&self) -> usize { 0 }
    /// Reports and clears an error raised during initialization or processing.
    fn take_process_error(&mut self) -> bool { false }
    /// Returns the number of independently addressable audio output ports.
    fn output_port_count(&self) -> usize { 1 }
    fn process_node(
        &mut self,
        inputs: &[&[f64]],
        outputs: &mut [&mut [f64]],
        num_channels: usize,
        num_samples: usize,
    );
    fn process_graph_node(
        &mut self,
        inputs: &GraphInputs<'_>,
        outputs: &mut [&mut [f64]],
        num_channels: usize,
        num_samples: usize,
    ) {
        let empty: &[f64] = &[];
        let mut input_channels = [empty; MAX_AUDIO_CHANNELS];
        for (channel, input) in input_channels
            .iter_mut()
            .enumerate()
            .take(num_channels.min(MAX_AUDIO_CHANNELS))
        {
            *input = inputs.channel(0, channel).unwrap_or(empty);
        }
        self.process_node(
            &input_channels[..num_channels.min(MAX_AUDIO_CHANNELS)],
            outputs,
            num_channels,
            num_samples,
        );
    }
    /// Processes a node with preallocated output buffers, one buffer bank per output port.
    ///
    /// The default implementation preserves the original single-output callback.
    fn process_graph_node_ports(
        &mut self,
        inputs: &GraphInputs<'_>,
        outputs: &mut [AudioEdgeBuffer],
        num_channels: usize,
        num_samples: usize,
    ) {
        let Some(primary_output) = outputs.first_mut() else {
            return;
        };
        let mut channel_outputs: [&mut [f64]; MAX_AUDIO_CHANNELS] =
            std::array::from_fn(|_| &mut [] as &mut [f64]);
        for (destination, channel) in channel_outputs
            .iter_mut()
            .zip(primary_output.channels.iter_mut())
            .take(num_channels.min(MAX_AUDIO_CHANNELS))
        {
            *destination = channel.as_mut_slice();
        }
        self.process_graph_node(
            inputs,
            &mut channel_outputs[..num_channels.min(MAX_AUDIO_CHANNELS)],
            num_channels,
            num_samples,
        );
    }
    fn offload_eligible(&self) -> bool { false }
    fn node_name(&self) -> &'static str { "DspGraphNode" }
}

/// Enum delle modalità di collegamento stereo/surround per il rilevatore chiave sidechain.
/// Off = disabilitato, GangedParams = parametri accoppiati, IndependentSidechainLink = collegamento indipendente
/// con detector condiviso max(|key_L|, |key_R|) sulle coppie L/R, Ls/Rs, Lb/Rb.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StereoLinkMode {
    #[default]
    Off,
    GangedParams,
    IndependentSidechainLink,
}

/// Rilevatore chiave sidechain per coppia stereo/surround: calcola max(|L|, |R|)
/// con isolamento assoluto del canale .1 LFE (indice 3 in 5.1/7.1).
///
/// LFE isolation significa che il canale LFE non partecipa mai al calcolo della gain reduction
/// condivisa; le sue chiave sono escluse anche se presenti nel buffer canali.
#[derive(Clone, Copy, Debug)]
pub struct SidechainAuxDetector {
    sample_rate: f64,
    hpf_enabled: bool,
    hpf_coef: f64,
    hpf_state: f64,
}

/// Matrice di coppie adiacenti per layout surround: mappa le coppie (L/R, Ls/Rs, Lb/Rb)
/// e garantisce l'isolamento assoluto del canale .1 LFE.
#[derive(Clone, Copy, Debug)]
pub struct SurroundAdjacentPairs {
    pub pairs: [(usize, usize); 4],
    pub lfe_isolated: bool,
}

/// Read-only view of a node's connected input ports for one audio block.
pub struct GraphInputs<'a> {
    edge_buffers: &'a [AudioEdgeBuffer],
    edge_ids: &'a [usize],
    edge_ports: &'a [usize],
    external_inputs: &'a [&'a [f64]],
    num_channels: usize,
}

impl GraphInputs<'_> {
    /// Returns the number of connected input ports, or one host input port for a source node.
    pub fn num_ports(&self) -> usize {
        if self.edge_ids.is_empty() {
            usize::from(!self.external_inputs.is_empty())
        } else {
            self.edge_ports
                .iter()
                .copied()
                .max()
                .map_or(0, |port| port.saturating_add(1))
        }
    }

    /// Returns one channel from a connected port, preserving its full block of samples.
    pub fn channel(&self, port: usize, channel: usize) -> Option<&[f64]> {
        if self.edge_ids.is_empty() {
            if port != 0 || channel >= self.num_channels {
                return None;
            }
            return self.external_inputs.get(channel).copied();
        }
        let edge_position = self.edge_ports.iter().position(|&candidate| candidate == port)?;
        let edge_id = *self.edge_ids.get(edge_position)?;
        self.edge_buffers.get(edge_id)?.channel(channel)
    }
}

/// Calcola la gain reduction condivisa per modalità stereo/surround link
/// usando il detector max(|key_L|, |key_R|) sulle coppie adiacenti
/// con isolamento assoluto del canale .1 LFE (indice 3 in 5.1/7.1).
pub fn compute_linked_gain_reduction(
    key_signals: &[&[f64]],
    link_mode: StereoLinkMode,
    adjacent_pairs: &[(usize, usize); 4],
    lfe_index: Option<usize>,
) -> f64 {
    if key_signals.is_empty() {
        return 0.0;
    }
    match link_mode {
        StereoLinkMode::Off => 0.0,
        StereoLinkMode::GangedParams | StereoLinkMode::IndependentSidechainLink => {
            let mut max_gr = 0.0;
            for &(a, b) in adjacent_pairs.iter() {
                if a == usize::MAX || b == usize::MAX {
                    continue;
                }
                if let Some(lfe) = lfe_index {
                    if a == lfe || b == lfe {
                        continue; // isolamento assoluto LFE
                    }
                }
                let key_a = key_signals.get(a).and_then(|ch| ch.first()).copied().unwrap_or(0.0);
                let key_b = key_signals.get(b).and_then(|ch| ch.first()).copied().unwrap_or(0.0);
                let pair_gr = key_a.abs().max(key_b.abs());
                if pair_gr > max_gr {
                    max_gr = pair_gr;
                }
            }
            // Fallback: se nessuna coppia valida, usa max su tutti i canali non-LFE
            if max_gr == 0.0 {
                for (i, ch) in key_signals.iter().enumerate() {
                    if let Some(lfe) = lfe_index {
                        if i == lfe {
                            continue;
                        }
                    }
                    if let Some(&sample) = ch.first() {
                        let gr = sample.abs();
                        if gr > max_gr {
                            max_gr = gr;
                        }
                    }
                }
            }
            max_gr
        }
    }
}

/// Applica la gain reduction condivisa a tutti i canali collegati.
/// LFE viene saltato se lfe_index è Some.
pub fn apply_linked_gain_reduction(
    channels: &mut [&mut [f64]],
    gr: f64,
    lfe_index: Option<usize>,
) {
    if gr <= 0.0 {
        return;
    }
    let gain = 1.0 - gr.clamp(0.0, 1.0);
    for (i, ch) in channels.iter_mut().enumerate() {
        if let Some(lfe) = lfe_index {
            if i == lfe {
                continue;
            }
        }
        for sample in ch.iter_mut() {
            *sample *= gain;
        }
    }
}

/// Costruisce la lista di coppie adiacenti per il layout di canali specificato,
/// con isolamento LFE per 5.1 (indice 3) e 7.1 (indice 3).
/// Restituisce array di 4 coppie (usize::MAX, usize::MAX) per slot vuoti.
pub fn build_surround_adjacent_pairs(channel_count: usize) -> [(usize, usize); 4] {
    match channel_count {
        1 => [(usize::MAX, usize::MAX); 4], // Mono
        2 => [(0, 1), (usize::MAX, usize::MAX), (usize::MAX, usize::MAX), (usize::MAX, usize::MAX)], // Stereo L/R
        3 => [(0, 2), (2, 1), (usize::MAX, usize::MAX), (usize::MAX, usize::MAX)], // LCR: L<->C<->R
        4 => [(0, 1), (2, 3), (usize::MAX, usize::MAX), (usize::MAX, usize::MAX)], // Quad: L<->R, Ls<->Rs
        5 => [(0, 1), (0, 2), (2, 1), (usize::MAX, usize::MAX)], // 5.0: L<->R, L<->C<->R
        6 => [(0, 1), (0, 2), (2, 1), (4, 5)], // 5.1: L<->R, L<->C<->R, Ls<->Rs; LFE(3) isolato
        7 => [(0, 1), (4, 5), (5, 6), (usize::MAX, usize::MAX)], // 7.0: L<->R, Ls<->Rs, Lrs<->Rrs
        8 => [(0, 1), (4, 5), (6, 7), (usize::MAX, usize::MAX)], // 7.1: L<->R, Ls<->Rs, Lrs<->Rrs; LFE(3) isolato
        _ => [(usize::MAX, usize::MAX); 4],
    }
}

/// Restituisce l'indice LFE per il channel count (None se assente).
/// 5.1 (6ch) -> index 3, 7.1 (8ch) -> index 3.
pub fn lfe_index_for_channel_count(channel_count: usize) -> Option<usize> {
    match channel_count {
        6 | 8 => Some(3),
        _ => None,
    }
}

// ============================================================================
// Default built-in service nodes
// ============================================================================

/// Gain + pan (stereo) node.
pub struct GainPanNode {
    gain: f64,
    pan: f64,
    sample_rate: f64,
    smooth_samples: usize,
    smoothed_gain: f64,
}

impl GainPanNode {
    pub fn new(gain: f64, pan: f64) -> Self {
        Self {
            gain: gain.clamp(0.0, 4.0),
            pan: pan.clamp(-1.0, 1.0),
            sample_rate: 48_000.0,
            smooth_samples: 1,
            smoothed_gain: gain,
        }
    }
    pub fn set_gain(&mut self, g: f64) { self.gain = g.clamp(0.0, 4.0); }
    pub fn set_pan(&mut self, p: f64) { self.pan = p.clamp(-1.0, 1.0); }
}

impl Default for GainPanNode { fn default() -> Self { Self::new(1.0, 0.0) } }

impl DspGraphNode for GainPanNode {
    fn initialize(&mut self, sample_rate: f64, _max_block_size: usize) {
        self.sample_rate = if sample_rate > 0.0 { sample_rate } else { 48_000.0 };
        self.smooth_samples = ((self.sample_rate * 0.005).ceil() as usize).max(1);
        self.smoothed_gain = self.gain;
    }
    fn process_node(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize) {
        let step = (self.gain - self.smoothed_gain) / (self.smooth_samples as f64);
        let mut cur_gain = self.smoothed_gain;
        let pan = self.pan;
        let (l_gain, r_gain) = if num_channels >= 2 {
            ((1.0 - pan.clamp(0.0, 1.0)).sqrt(), (1.0 + pan.clamp(-1.0, 0.0)).sqrt())
        } else { (1.0, 1.0) };
        for ch in 0..num_channels {
            let in_ch: &[f64] = inputs.get(ch).copied().unwrap_or(&[]);
            let out_ch = outputs.get_mut(ch).map(|s| s.as_mut()).unwrap_or(&mut []);
            let n = num_samples.min(in_ch.len()).min(out_ch.len());
            for i in 0..n {
                cur_gain += step;
                let ch_gain = if ch == 0 { l_gain } else { r_gain };
                out_ch[i] = in_ch[i] * cur_gain * ch_gain;
            }
        }
        self.smoothed_gain = cur_gain;
    }
    fn node_name(&self) -> &'static str { "GainPanNode" }
}

/// Simple splitter: routes each input channel to an equal-indexed output channel.
pub struct SplitterNode;

impl DspGraphNode for SplitterNode {
    fn process_node(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize) {
        for ch in 0..num_channels {
            let in_ch: &[f64] = inputs.get(ch).copied().unwrap_or(&[]);
            let out_ch = outputs.get_mut(ch).map(|s| s.as_mut()).unwrap_or(&mut []);
            let n = num_samples.min(in_ch.len()).min(out_ch.len());
            if n > 0 { out_ch[..n].copy_from_slice(&in_ch[..n]); }
        }
    }
    fn node_name(&self) -> &'static str { "SplitterNode" }
}

/// Multi-input summer node: sums all inputs into each output channel.
pub struct SummerMixerNode {
    pub input_gains: [f64; MAX_AUDIO_CHANNELS],
}

impl SummerMixerNode {
    pub fn new() -> Self { Self { input_gains: [1.0; MAX_AUDIO_CHANNELS] } }
}

impl Default for SummerMixerNode { fn default() -> Self { Self::new() } }

impl DspGraphNode for SummerMixerNode {
    fn process_graph_node(
        &mut self,
        inputs: &GraphInputs<'_>,
        outputs: &mut [&mut [f64]],
        num_channels: usize,
        num_samples: usize,
    ) {
        for channel in 0..num_channels {
            let Some(output) = outputs.get_mut(channel) else {
                continue;
            };
            let count = num_samples.min(output.len());
            output[..count].fill(0.0);
            for port in 0..inputs.num_ports() {
                let gain = self.input_gains.get(port).copied().unwrap_or(1.0);
                let Some(input) = inputs.channel(port, channel) else {
                    continue;
                };
                for (destination, source) in output[..count]
                    .iter_mut()
                    .zip(input.iter().take(count))
                {
                    *destination += *source * gain;
                }
            }
        }
    }

    fn process_node(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize) {
        let out_ch = outputs.get_mut(0).map(|s| s.as_mut()).unwrap_or(&mut []);
        for i in 0..num_samples.min(out_ch.len()) { out_ch[i] = 0.0; }
        for (ch_idx, in_data) in inputs.iter().enumerate() {
            if ch_idx >= MAX_AUDIO_CHANNELS { break; }
            let g = self.input_gains[ch_idx];
            let in_ch: &[f64] = in_data; // in_data is &&[f64]
            let n = num_samples.min(in_ch.len()).min(out_ch.len());
            for i in 0..n { out_ch[i] += in_ch[i] * g; }
        }
        for ch in 1..num_channels {
            let ch_out = outputs.get_mut(ch).map(|s| s.as_mut()).unwrap_or(&mut []);
            for i in 0..num_samples.min(ch_out.len()) { ch_out[i] = 0.0; }
        }
    }
    fn node_name(&self) -> &'static str { "SummerMixerNode" }
}

/// Parallel dry/wet mixer node with phase-coherent crossfade.
pub struct ParallelDryWetNode {
    pub mix: f64,
    pub sample_rate: f64,
    pub smooth_samples: usize,
    pub smoothed_mix: f64,
}

impl ParallelDryWetNode {
    pub fn new(mix: f64) -> Self { Self { mix: mix.clamp(0.0, 1.0), sample_rate: 48_000.0, smooth_samples: 1, smoothed_mix: mix.clamp(0.0, 1.0) } }
    pub fn set_mix(&mut self, m: f64) { self.mix = m.clamp(0.0, 1.0); }
}

impl Default for ParallelDryWetNode { fn default() -> Self { Self::new(1.0) } }

impl DspGraphNode for ParallelDryWetNode {
    fn initialize(&mut self, sample_rate: f64, _max_block_size: usize) {
        self.sample_rate = if sample_rate > 0.0 { sample_rate } else { 48_000.0 };
        self.smooth_samples = ((self.sample_rate * 0.005).ceil() as usize).max(1);
        self.smoothed_mix = self.mix;
    }
    fn process_node(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize) {
        let dry = inputs.first().copied().unwrap_or(&[]);
        let wet = inputs.get(1).copied().unwrap_or(&[]);
        let step = (self.mix - self.smoothed_mix) / (self.smooth_samples as f64);
        let mut cur_mix = self.smoothed_mix;
        for ch in 0..num_channels {
            let d_ch = dry;
            let w_ch = wet;
            let out_ch = outputs.get_mut(ch).map(|s| s.as_mut()).unwrap_or(&mut []);
            let n = num_samples.min(d_ch.len()).min(out_ch.len());
            for i in 0..n {
                cur_mix += step;
                let m = cur_mix.clamp(0.0, 1.0);
                out_ch[i] = d_ch[i] * (1.0 - m).sqrt() + w_ch[i] * m.sqrt();
            }
        }
        self.smoothed_mix = cur_mix;
    }
    fn node_name(&self) -> &'static str { "ParallelDryWetNode" }
}

/// Single-sample feedback delay used to break cycles in the graph (PDC).
pub struct FeedbackDelayZ1Node {
    pub delay_samples: usize,
    pub buffer: Vec<f64>,
    pub write_idx: usize,
}

impl FeedbackDelayZ1Node {
    pub fn new(delay_samples: usize) -> Self { let d = delay_samples.max(1); Self { delay_samples: d, buffer: vec![0.0; d], write_idx: 0 } }
}

impl Default for FeedbackDelayZ1Node { fn default() -> Self { Self::new(1) } }

impl DspGraphNode for FeedbackDelayZ1Node {
    fn initialize(&mut self, _sample_rate: f64, _max_block_size: usize) { self.reset(); }
    fn reset(&mut self) { self.buffer.fill(0.0); self.write_idx = 0; }
    fn latency_samples(&self) -> usize { self.delay_samples }
    fn process_node(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize) {
        let in_ch: &[f64] = inputs.first().copied().unwrap_or(&[]);
        let out_ch = outputs.get_mut(0).map(|s| s.as_mut()).unwrap_or(&mut []);
        let buf_len = self.buffer.len();
        if buf_len == 0 { return; }
        let n = num_samples.min(in_ch.len()).min(out_ch.len());
        for i in 0..n {
            let read_idx = (self.write_idx + buf_len - self.delay_samples) % buf_len;
            out_ch[i] = self.buffer[read_idx];
            self.buffer[self.write_idx] = in_ch[i];
            self.write_idx = (self.write_idx + 1) % buf_len;
        }
        for ch in 1..num_channels {
            let ch_out = outputs.get_mut(ch).map(|s| s.as_mut()).unwrap_or(&mut []);
            for i in 0..num_samples.min(ch_out.len()) { ch_out[i] = 0.0; }
        }
    }
    fn node_name(&self) -> &'static str { "FeedbackDelayZ1Node" }
}

// ============================================================================
// Audio edge buffer (pre-allocated intermediate buffer)
// ============================================================================

#[derive(Debug)]
pub struct AudioEdgeBuffer {
    channels: Vec<Vec<f64>>,
    pub num_channels: usize,
}

impl AudioEdgeBuffer {
    pub fn new(num_channels: usize, max_block_size: usize) -> Self {
        let n = num_channels.min(MAX_AUDIO_CHANNELS).max(1);
        let channels = vec![vec![0.0_f64; max_block_size]; n];
        Self { channels, num_channels: n }
    }
    #[inline] pub fn channel(&self, ch: usize) -> Option<&[f64]> { self.channels.get(ch).map(|v| v.as_slice()) }
    #[inline] pub fn channel_mut(&mut self, ch: usize) -> Option<&mut [f64]> { self.channels.get_mut(ch).map(|v| v.as_mut_slice()) }
    #[inline] pub fn channels(&self) -> usize { self.num_channels }
    #[inline] pub fn clear(&mut self, num_samples: usize) { for ch in &mut self.channels { for i in 0..num_samples.min(ch.len()) { ch[i] = 0.0; } } }
    #[inline] pub fn copy_channel_from(&mut self, dst_ch: usize, src: &AudioEdgeBuffer, src_ch: usize, num_samples: usize) {
        if let (Some(dst), Some(s)) = (self.channel_mut(dst_ch), src.channel(src_ch)) {
            let n = num_samples.min(dst.len()).min(s.len());
            if n > 0 { dst[..n].copy_from_slice(&s[..n]); }
        }
    }
}

// ============================================================================
// Compensation delay line for PDC
// ============================================================================

#[derive(Debug, Clone)]
pub struct CompensationDelayLine {
    buffer: Vec<Vec<f64>>,
    delay: usize,
    write_indices: Vec<usize>,
}

impl CompensationDelayLine {
    pub fn new(num_channels: usize, delay_samples: usize, max_block_size: usize) -> Self {
        let ch = num_channels.min(MAX_AUDIO_CHANNELS).max(1);
        let d = delay_samples;
        let len = d + 1;
        let buffers = (0..ch).map(|_| vec![0.0; len]).collect();
        let _ = max_block_size;
        let write_indices = vec![0; ch];
        Self { buffer: buffers, delay: d, write_indices }
    }
    #[inline]
    pub fn delay_samples(&self) -> usize { self.delay }
    #[inline]
    pub fn reset(&mut self) {
        for buffer in &mut self.buffer {
            buffer.fill(0.0);
        }
        self.write_indices.fill(0);
    }
    #[inline]
    pub fn process_block(&mut self, ch: usize, data: &mut [f64]) {
        if self.delay == 0 { return; }
        let Some(buffer) = self.buffer.get_mut(ch) else {
            return;
        };
        let Some(write_idx) = self.write_indices.get_mut(ch) else {
            return;
        };
        let len = buffer.len();
        if len == 0 { return; }
        for x in data.iter_mut() {
            let read_idx = (*write_idx + len - self.delay) % len;
            let out = buffer[read_idx];
            buffer[*write_idx] = *x;
            *x = out;
            *write_idx = (*write_idx + 1) % len;
        }
    }
}

impl Default for CompensationDelayLine {
    fn default() -> Self {
        Self {
            buffer: vec![vec![0.0; 2]; MAX_AUDIO_CHANNELS],
            delay: 0,
            write_indices: vec![0; MAX_AUDIO_CHANNELS],
        }
    }
}

// ============================================================================
// Compilation types
// ============================================================================

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct CompiledNode {
    name: &'static str,
    offload_eligible: bool,
    in_edges: Vec<usize>,
    out_edges: Vec<usize>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct ExecutionStep {
    node_idx: usize,
    in_edges: Vec<usize>,
    in_ports: Vec<usize>,
    out_edges: Vec<usize>,
    terminal_slot: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphCompileError {
    CycleDetected,
    EmptyGraph,
    InvalidNode,
    InvalidPort,
    DuplicateInputPort,
    NoOutputPorts,
}

impl std::fmt::Display for GraphCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphCompileError::CycleDetected => write!(f, "graph contains a cycle not broken by FeedbackDelayZ1Node"),
            GraphCompileError::EmptyGraph => write!(f, "graph has no nodes"),
            GraphCompileError::InvalidNode => write!(f, "connection references an unknown node"),
            GraphCompileError::InvalidPort => write!(f, "connection references an unsupported port"),
            GraphCompileError::DuplicateInputPort => write!(f, "input ports must have one connection each"),
            GraphCompileError::NoOutputPorts => write!(f, "every graph node must expose an output port"),
        }
    }
}

impl std::error::Error for GraphCompileError {}

#[derive(Debug, Clone)]
struct EdgeSpec {
    from: usize,
    from_port: usize,
    to: usize,
    to_port: usize,
}

// ============================================================================
// AudioGraphBuilder - off-thread graph construction
// ============================================================================

#[derive(Default)]
pub struct AudioGraphBuilder {
    nodes: Vec<(String, Box<dyn DspGraphNode>)>,
    edges: Vec<EdgeSpec>,
}

impl AudioGraphBuilder {
    pub fn new() -> Self { Self { nodes: Vec::new(), edges: Vec::new() } }
    pub fn add_node(&mut self, name: &str, node: Box<dyn DspGraphNode>) -> usize { let idx = self.nodes.len(); self.nodes.push((name.to_string(), node)); idx }
    /// Connects output port zero to the next free input port of `to`.
    pub fn connect(&mut self, from: usize, to: usize) -> Result<(), GraphCompileError> {
        let to_port = self
            .edges
            .iter()
            .filter(|edge| edge.to == to)
            .count();
        self.connect_ports(from, 0, to, to_port)
    }

    /// Connects an explicit output port to an explicit input port.
    ///
    /// Nodes expose one or more output ports through [`DspGraphNode::output_port_count`].
    /// Fan-out from one port is supported by adding multiple connections.
    pub fn connect_ports(
        &mut self,
        from: usize,
        from_port: usize,
        to: usize,
        to_port: usize,
    ) -> Result<(), GraphCompileError> {
        if from >= self.nodes.len() || to >= self.nodes.len() {
            return Err(GraphCompileError::InvalidNode);
        }
        if from_port >= self.nodes[from].1.output_port_count() {
            return Err(GraphCompileError::InvalidPort);
        }
        if self.edges.iter().any(|edge| edge.to == to && edge.to_port == to_port) {
            return Err(GraphCompileError::DuplicateInputPort);
        }
        self.edges.push(EdgeSpec {
            from,
            from_port,
            to,
            to_port,
        });
        Ok(())
    }
    pub fn node_count(&self) -> usize { self.nodes.len() }

    pub fn compile(
        mut self,
        sample_rate: f64,
        max_block_size: usize,
        num_channels: usize,
    ) -> Result<CompiledAudioGraph, GraphCompileError> {
        if self.nodes.is_empty() { return Err(GraphCompileError::EmptyGraph); }
        let n = self.nodes.len();
        let sr = if sample_rate > 0.0 { sample_rate } else { 48_000.0 };
        let bs = max_block_size.max(1);
        let ch = num_channels.clamp(1, MAX_AUDIO_CHANNELS);
        if self.nodes.iter().any(|(_, node)| node.output_port_count() == 0) {
            return Err(GraphCompileError::NoOutputPorts);
        }
        let mut indeg = vec![0usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for edge in &self.edges {
            if edge.from_port >= self.nodes[edge.from].1.output_port_count() {
                return Err(GraphCompileError::InvalidPort);
            }
            adj[edge.from].push(edge.to);
            indeg[edge.to] += 1;
        }
        let mut queue: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut order: Vec<usize> = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() { order.push(u); for &v in &adj[u] { if indeg[v] > 0 { indeg[v] -= 1; if indeg[v] == 0 { queue.push_back(v); } } } }
        if order.len() != n { return Err(GraphCompileError::CycleDetected); }
        let mut in_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_ports: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (edge_id, edge) in self.edges.iter().enumerate() {
            out_edges[edge.from].push(edge_id);
            in_edges[edge.to].push(edge_id);
            in_ports[edge.to].push(edge.to_port);
        }
        for node_idx in 0..n {
            let mut paired: Vec<(usize, usize)> = in_edges[node_idx]
                .iter()
                .copied()
                .zip(in_ports[node_idx].iter().copied())
                .collect();
            paired.sort_unstable_by_key(|(_, port)| *port);
            in_edges[node_idx] = paired.iter().map(|(edge, _)| *edge).collect();
            in_ports[node_idx] = paired.iter().map(|(_, port)| *port).collect();
        }
        for (_, node) in &mut self.nodes {
            node.initialize_with_channels(sr, bs, ch);
        }
        let edge_buffers: Vec<AudioEdgeBuffer> = (0..self.edges.len()).map(|_| AudioEdgeBuffer::new(ch, bs)).collect();
        // --- Plugin Delay Compensation (PDC): critical-path latency per node ---
        let mut path_latency = vec![0usize; n];
        for &idx in &order {
            let node = &self.nodes[idx].1;
            let mut max_in = 0usize;
            for e in &self.edges {
                if e.to == idx && e.from != e.to {
                    max_in = max_in.max(path_latency[e.from]);
                }
            }
            path_latency[idx] = max_in + node.latency_samples();
        }
        // Per-edge compensation delay: align each incoming edge to the longest incoming branch.
        let edge_delays: Vec<usize> = (0..self.edges.len()).map(|eidx| {
            let e = &self.edges[eidx];
            let mut align = 0usize;
            for candidate in &self.edges {
                if candidate.to == e.to {
                    align = align.max(path_latency[candidate.from]);
                }
            }
            align.saturating_sub(path_latency[e.from])
        }).collect();
        let edge_delay_lines: Vec<CompensationDelayLine> = (0..self.edges.len())
            .map(|eidx| CompensationDelayLine::new(ch, edge_delays[eidx], bs))
            .collect();
        // Terminal nodes = nodes with no outgoing edges (sinks of the graph).
        let mut is_terminal = vec![true; n];
        for edge in &self.edges {
            is_terminal[edge.from] = false;
        }
        let terminal_nodes: Vec<usize> = (0..n).filter(|&i| is_terminal[i]).collect();
        let mut graph_latency = 0usize;
        for &tid in &terminal_nodes {
            graph_latency = graph_latency.max(path_latency[tid]);
        }
        let terminal_delays: Vec<usize> = terminal_nodes
            .iter()
            .map(|&tid| graph_latency.saturating_sub(path_latency[tid]))
            .collect();
        let terminal_accum: AudioEdgeBuffer = AudioEdgeBuffer::new(ch, bs);
        let terminal_delay_lines: Vec<CompensationDelayLine> = terminal_delays
            .iter()
            .map(|&d| CompensationDelayLine::new(ch, d, bs))
            .collect();
        let node_output_staging: Vec<Vec<AudioEdgeBuffer>> = order
            .iter()
            .map(|&node_idx| {
                (0..self.nodes[node_idx].1.output_port_count())
                    .map(|_| AudioEdgeBuffer::new(ch, bs))
                    .collect()
            })
            .collect();
        let mut terminal_slots = vec![None; n];
        for (slot, &node_idx) in terminal_nodes.iter().enumerate() {
            terminal_slots[node_idx] = Some(slot);
        }
        let compiled_nodes: Vec<CompiledNode> = (0..n).map(|i| CompiledNode { name: self.nodes[i].1.node_name(), offload_eligible: self.nodes[i].1.offload_eligible(), in_edges: std::mem::take(&mut in_edges[i]), out_edges: std::mem::take(&mut out_edges[i]) }).collect();
        let steps: Vec<ExecutionStep> = order.clone().into_iter().enumerate().map(|(i, idx)| ExecutionStep {
            node_idx: i,
            in_edges: compiled_nodes[idx].in_edges.clone(),
            in_ports: std::mem::take(&mut in_ports[idx]),
            out_edges: compiled_nodes[idx].out_edges.clone(),
            terminal_slot: terminal_slots[idx],
        }).collect();
        let mut nodes_by_id: Vec<Option<(String, Box<dyn DspGraphNode>)>> = self.nodes.into_iter().map(Some).collect();
        let mut ordered_nodes: Vec<Box<dyn DspGraphNode>> = Vec::with_capacity(n);
        for &idx in &order { if let Some(slot) = nodes_by_id.get_mut(idx) { if let Some((_, node)) = slot.take() { ordered_nodes.push(node); } } }
        Ok(CompiledAudioGraph { nodes: ordered_nodes, compiled_nodes, steps, edge_spec: self.edges, edge_buffers, edge_delay_lines, edge_delays, node_output_staging, terminal_nodes, terminal_delays, terminal_accum, terminal_delay_lines, sample_rate: sr, max_block_size: bs, num_channels: ch, graph_latency_samples: graph_latency, panic_guard: PanicProtection::default() })
    }
}

// ============================================================================
// CompiledAudioGraph - deterministic real-time execution
// ============================================================================

#[allow(dead_code)]
pub struct CompiledAudioGraph {
    nodes: Vec<Box<dyn DspGraphNode>>,
    compiled_nodes: Vec<CompiledNode>,
    steps: Vec<ExecutionStep>,
    edge_spec: Vec<EdgeSpec>,
    edge_buffers: Vec<AudioEdgeBuffer>,
    edge_delay_lines: Vec<CompensationDelayLine>,
    edge_delays: Vec<usize>,
    node_output_staging: Vec<Vec<AudioEdgeBuffer>>,
    terminal_nodes: Vec<usize>,
    terminal_delays: Vec<usize>,
    terminal_accum: AudioEdgeBuffer,
    terminal_delay_lines: Vec<CompensationDelayLine>,
    sample_rate: f64,
    max_block_size: usize,
    num_channels: usize,
    graph_latency_samples: usize,
    panic_guard: PanicProtection,
}

impl CompiledAudioGraph {
    /// Returns the total graph latency in samples (PDC).
    pub fn latency_samples(&self) -> usize { self.graph_latency_samples }
    /// Returns node names that reported errors since the previous poll.
    ///
    /// Call outside the audio callback; the returned vector is allocated here.
    pub fn take_process_errors(&mut self) -> Vec<&'static str> {
        self.nodes
            .iter_mut()
            .filter_map(|node| node.take_process_error().then(|| node.node_name()))
            .collect()
    }
    /// Returns the sample rate the graph was compiled for.
    pub fn sample_rate(&self) -> f64 { self.sample_rate }
    /// Returns the maximum block size the graph was compiled for.
    pub fn max_block_size(&self) -> usize { self.max_block_size }
    /// Clears node and delay-line state without allocating.
    pub fn reset(&mut self) {
        for node in &mut self.nodes {
            node.reset();
        }
        for buffer in &mut self.edge_buffers {
            buffer.clear(self.max_block_size);
        }
        for node_outputs in &mut self.node_output_staging {
            for output in node_outputs {
                output.clear(self.max_block_size);
            }
        }
        for delay in &mut self.edge_delay_lines {
            delay.reset();
        }
        for delay in &mut self.terminal_delay_lines {
            delay.reset();
        }
        self.terminal_accum.clear(self.max_block_size);
    }

    pub fn process(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_samples: usize) {
        let Self {
            nodes,
            steps,
            edge_buffers,
            edge_spec,
            edge_delay_lines,
            node_output_staging,
            terminal_accum,
            terminal_delay_lines,
            num_channels,
            ..
        } = self;
        let channel_count = (*num_channels).min(MAX_AUDIO_CHANNELS);
        for output in outputs.iter_mut().take(channel_count) {
            output.iter_mut().take(num_samples).for_each(|sample| *sample = 0.0);
        }
        terminal_accum.clear(num_samples);
        for step in steps.iter() {
            let Some(node_outputs) = node_output_staging.get_mut(step.node_idx) else {
                continue;
            };
            for output in node_outputs.iter_mut() {
                output.clear(num_samples);
            }
            let graph_inputs = GraphInputs {
                edge_buffers,
                edge_ids: &step.in_edges,
                edge_ports: &step.in_ports,
                external_inputs: inputs,
                num_channels: channel_count,
            };
            if let Some(node) = nodes.get_mut(step.node_idx) {
                node.process_graph_node_ports(
                    &graph_inputs,
                    node_outputs,
                    channel_count,
                    num_samples,
                );
            }

            for &edge_id in &step.out_edges {
                let source_port = edge_spec.get(edge_id).map(|edge| edge.from_port);
                if let (Some(buffer), Some(source)) = (
                    edge_buffers.get_mut(edge_id),
                    source_port.and_then(|port| node_outputs.get(port)),
                ) {
                    for channel in 0..channel_count {
                        buffer.copy_channel_from(channel, source, channel, num_samples);
                        if let Some(delay) = edge_delay_lines.get_mut(edge_id) {
                            if let Some(samples) = buffer.channel_mut(channel) {
                                let count = num_samples.min(samples.len());
                                delay.process_block(channel, &mut samples[..count]);
                            }
                        }
                    }
                }
            }

            if let Some(terminal_slot) = step.terminal_slot {
                let Some(output) = node_outputs.first_mut() else {
                    continue;
                };
                for channel in 0..channel_count {
                    if let Some(samples) = output.channel_mut(channel) {
                        let count = num_samples.min(samples.len());
                        if let Some(delay) = terminal_delay_lines.get_mut(terminal_slot) {
                            delay.process_block(channel, &mut samples[..count]);
                        }
                        if let Some(destination) = terminal_accum.channel_mut(channel) {
                            for (destination, source) in destination[..count]
                                .iter_mut()
                                .zip(samples.iter().take(count))
                            {
                                *destination += *source;
                            }
                        }
                    }
                }
            }
        }

        for (channel, output) in outputs.iter_mut().enumerate().take(channel_count) {
            if let Some(source) = terminal_accum.channel(channel) {
                for (destination, sample) in output
                    .iter_mut()
                    .take(num_samples)
                    .zip(source.iter().take(num_samples))
                {
                    *destination = if sample.is_finite() { *sample } else { 0.0 };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_graph_is_rejected() {
        let builder = AudioGraphBuilder::new();
        match builder.compile(48_000.0, 256, 2) {
            Err(GraphCompileError::EmptyGraph) => {},
            _ => panic!("expected EmptyGraph error"),
        }
    }

    #[test]
    fn direct_cycle_is_detected() {
        let mut builder = AudioGraphBuilder::new();
        let _ = builder.add_node("gain_a", Box::new(GainPanNode::new(1.0, 0.0)));
        let _ = builder.add_node("gain_b", Box::new(GainPanNode::new(2.0, 0.0)));
        let _ = builder.connect(0, 1);
        let _ = builder.connect(1, 0);
        match builder.compile(48_000.0, 256, 2) {
            Err(GraphCompileError::CycleDetected) => {},
            _ => panic!("expected CycleDetected error"),
        }
    }

    #[test]
    fn serial_chain_compiles_without_cycle() {
        let mut builder = AudioGraphBuilder::new();
        let _ = builder.add_node("gain_a", Box::new(GainPanNode::new(1.0, 0.0)));
        let _ = builder.add_node("gain_b", Box::new(GainPanNode::new(2.0, 0.0)));
        let _ = builder.connect(0, 1);
        let graph = builder.compile(48_000.0, 256, 2).expect("serial chain must compile");
        assert!(graph.latency_samples() < 256);
    }

    #[test]
    fn fan_out_and_two_input_mix_preserve_the_signal() {
        let mut builder = AudioGraphBuilder::new();
        builder.add_node("input", Box::new(SplitterNode));
        builder.add_node("branch_a", Box::new(GainPanNode::new(2.0, 0.0)));
        builder.add_node("branch_b", Box::new(GainPanNode::new(3.0, 0.0)));
        builder.add_node("mix", Box::new(SummerMixerNode::new()));
        builder.add_node("output", Box::new(GainPanNode::new(1.0, 0.0)));
        builder.connect(0, 1).expect("first branch connection");
        builder.connect(0, 2).expect("second branch connection");
        builder.connect(1, 3).expect("first mixer input");
        builder.connect(2, 3).expect("second mixer input");
        builder.connect(3, 4).expect("output connection");

        let mut graph = builder.compile(48_000.0, 8, 2).expect("valid graph");
        let input_left = [0.1, -0.2, 0.3];
        let input_right = [-0.4, 0.5, -0.6];
        let inputs: [&[f64]; 2] = [&input_left, &input_right];
        let mut output_left = [0.0; 3];
        let mut output_right = [0.0; 3];
        let mut outputs: [&mut [f64]; 2] = [&mut output_left, &mut output_right];

        graph.process(&inputs, &mut outputs, 3);

        for (actual, input) in output_left.iter().zip(input_left) {
            assert!((actual - input * 5.0).abs() < 1.0e-12);
        }
        for (actual, input) in output_right.iter().zip(input_right) {
            assert!((actual - input * 5.0).abs() < 1.0e-12);
        }
    }

    #[test]
    fn explicit_ports_reject_duplicates_and_unsupported_outputs() {
        let mut builder = AudioGraphBuilder::new();
        builder.add_node("input", Box::new(SplitterNode));
        builder.add_node("output", Box::new(SplitterNode));
        builder
            .connect_ports(0, 0, 1, 4)
            .expect("first input-port connection");
        assert_eq!(
            builder.connect_ports(0, 0, 1, 4),
            Err(GraphCompileError::DuplicateInputPort)
        );
        assert_eq!(
            builder.connect_ports(0, 1, 1, 5),
            Err(GraphCompileError::InvalidPort)
        );
    }

    struct ErrorReportingNode {
        initialized_channels: usize,
        failed: bool,
    }

    impl DspGraphNode for ErrorReportingNode {
        fn initialize_with_channels(
            &mut self,
            _sample_rate: f64,
            _max_block_size: usize,
            num_channels: usize,
        ) {
            self.initialized_channels = num_channels;
        }

        fn process_node(
            &mut self,
            inputs: &[&[f64]],
            outputs: &mut [&mut [f64]],
            _num_channels: usize,
            num_samples: usize,
        ) {
            if inputs.len() != self.initialized_channels {
                self.failed = true;
            }
            for (input, output) in inputs.iter().zip(outputs) {
                let count = num_samples.min(input.len()).min(output.len());
                output[..count].copy_from_slice(&input[..count]);
            }
            self.failed = true;
        }

        fn take_process_error(&mut self) -> bool {
            std::mem::take(&mut self.failed)
        }

        fn node_name(&self) -> &'static str {
            "ErrorReportingNode"
        }
    }

    #[test]
    fn graph_initializes_channel_layout_and_surfaces_node_errors() {
        let mut builder = AudioGraphBuilder::new();
        builder.add_node(
            "error_node",
            Box::new(ErrorReportingNode {
                initialized_channels: 0,
                failed: false,
            }),
        );
        let mut graph = builder.compile(48_000.0, 8, 3).expect("graph compiles");
        let source = [0.1, -0.2];
        let inputs: [&[f64]; 3] = [&source, &source, &source];
        let mut left = [0.0; 2];
        let mut center = [0.0; 2];
        let mut right = [0.0; 2];
        let mut outputs: [&mut [f64]; 3] = [&mut left, &mut center, &mut right];

        graph.process(&inputs, &mut outputs, 2);

        assert_eq!(graph.take_process_errors(), vec!["ErrorReportingNode"]);
        assert!(graph.take_process_errors().is_empty());
        assert_eq!(left, source);
        assert_eq!(center, source);
        assert_eq!(right, source);
    }

    struct TwoOutputNode;

    impl DspGraphNode for TwoOutputNode {
        fn output_port_count(&self) -> usize {
            2
        }

        fn process_node(
            &mut self,
            _inputs: &[&[f64]],
            _outputs: &mut [&mut [f64]],
            _num_channels: usize,
            _num_samples: usize,
        ) {
        }

        fn process_graph_node_ports(
            &mut self,
            inputs: &GraphInputs<'_>,
            outputs: &mut [AudioEdgeBuffer],
            num_channels: usize,
            num_samples: usize,
        ) {
            for channel in 0..num_channels {
                let Some(input) = inputs.channel(0, channel) else {
                    continue;
                };
                let count = num_samples.min(input.len());
                for (port, gain) in [(0, 2.0), (1, 3.0)] {
                    let Some(destination) = outputs
                        .get_mut(port)
                        .and_then(|output| output.channel_mut(channel))
                    else {
                        continue;
                    };
                    for (sample, source) in destination.iter_mut().zip(input).take(count) {
                        *sample = *source * gain;
                    }
                }
            }
        }
    }

    #[test]
    fn graph_routes_distinct_output_ports_to_independent_branches() {
        let mut builder = AudioGraphBuilder::new();
        builder.add_node("two_output_source", Box::new(TwoOutputNode));
        builder.add_node("branch_a", Box::new(SplitterNode));
        builder.add_node("branch_b", Box::new(SplitterNode));
        builder.add_node("mix", Box::new(SummerMixerNode::new()));
        builder
            .connect_ports(0, 0, 1, 0)
            .expect("first output port connection");
        builder
            .connect_ports(0, 1, 2, 0)
            .expect("second output port connection");
        builder.connect(1, 3).expect("first mixer branch");
        builder.connect(2, 3).expect("second mixer branch");
        let mut graph = builder.compile(48_000.0, 4, 1).expect("valid graph");

        let input = [0.1, -0.2, 0.3, -0.4];
        let inputs: [&[f64]; 1] = [&input];
        let mut output = [0.0; 4];
        let mut outputs: [&mut [f64]; 1] = [&mut output];
        graph.process(&inputs, &mut outputs, input.len());

        for (actual, source) in output.iter().zip(input) {
            assert!((actual - source * 5.0).abs() < 1.0e-12);
        }
    }

    #[test]
    fn graph_routes_all_channels_without_cross_channel_leakage() {
        for channel_count in 1..=8 {
            let mut builder = AudioGraphBuilder::new();
            builder.add_node("input", Box::new(SplitterNode));
            builder.add_node("gain", Box::new(GainPanNode::new(2.0, 0.0)));
            builder.connect(0, 1).expect("valid connection");
            let mut graph = builder
                .compile(48_000.0, 4, channel_count)
                .expect("valid graph");

            let input_storage: Vec<Vec<f64>> = (0..channel_count)
                .map(|channel| vec![(channel + 1) as f64; 4])
                .collect();
            let inputs: Vec<&[f64]> = input_storage.iter().map(Vec::as_slice).collect();
            let mut output_storage = vec![vec![0.0; 4]; channel_count];
            let mut outputs: Vec<&mut [f64]> =
                output_storage.iter_mut().map(Vec::as_mut_slice).collect();

            graph.process(&inputs, &mut outputs, 4);

            for (channel, output) in output_storage.iter().enumerate() {
                let expected = 2.0 * (channel + 1) as f64;
                assert!(output.iter().all(|sample| (*sample - expected).abs() < 1.0e-12));
            }
        }
    }

    #[test]
    fn gain_pan_node_produces_finite_output() {
        let mut node = GainPanNode::new(0.5, 0.0);
        node.initialize(48_000.0, 256);
        let num_samples = 64;
        let mut out: Vec<f64> = vec![0.0; num_samples];
        let mut outs: [&mut [f64]; 1] = [&mut out[..]];
        node.process_node(&[], &mut outs, 1, num_samples);
        for v in &out { assert!(!v.is_nan()); assert!(!v.is_infinite()); }
    }

    #[test]
    fn feedback_delay_latency_and_reset() {
        let mut node = FeedbackDelayZ1Node::new(64);
        assert_eq!(node.latency_samples(), 64);
        node.initialize(48_000.0, 256);
        node.reset();
        let num_samples = 128;
        let mut out: Vec<f64> = vec![0.0; num_samples];
        let mut outs: [&mut [f64]; 1] = [&mut out[..]];
        let in_data = [vec![1.0f64; num_samples]];
        let in_slices: Vec<&[f64]> = in_data.iter().map(|v| v.as_slice()).collect();
        node.process_node(&in_slices, &mut outs, 1, num_samples);
        for v in &out { assert!(!v.is_nan()); assert!(!v.is_infinite()); }
    }

    #[test]
    fn dry_wet_mix_stays_finite() {
        let mut node = ParallelDryWetNode::new(0.5);
        node.initialize(48_000.0, 256);
        let num_samples = 64;
        let dry = vec![0.25f64; num_samples];
        let wet = vec![0.5f64; num_samples];
        let mut out: Vec<f64> = vec![0.0; num_samples];
        let mut outs: [&mut [f64]; 1] = [&mut out[..]];
        // Provide dry signal on channel 0; wet signal is empty (default to silence)
        let in_slices: Vec<&[f64]> = vec![dry.as_slice(), wet.as_slice()];
        node.process_node(&in_slices, &mut outs, 1, num_samples);
        for v in &out { assert!(!v.is_nan()); assert!(!v.is_infinite()); }
    }
}

// ============================================================================
// Tool Event / FixedEventBuffer / ToolEngine / ToolGraphNode (top-level)
// ============================================================================

/// Single control / MIDI-style event tagged with a sample-accurate offset
/// within the current audio block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ToolEvent {
    NoteOn { sample_offset: u32, note: u8, velocity: f64 },
    NoteOff { sample_offset: u32, note: u8 },
    ControlChange { sample_offset: u32, controller: u8, value: f64 },
    PitchBend { sample_offset: u32, bend: f64 },
    Trigger { sample_offset: u32 },
    ParamMod { sample_offset: u32, param_id: u32, value: f64 },
}

/// Fixed-capacity, pre-allocated event buffer (zero heap allocations).
#[derive(Debug, Clone)]
pub struct FixedEventBuffer<const N: usize> {
    events: [ToolEvent; N],
    len: usize,
}

impl<const N: usize> FixedEventBuffer<N> {
    pub fn new() -> Self {
        Self { events: [ToolEvent::Trigger { sample_offset: 0 }; N], len: 0 }
    }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn is_full(&self) -> bool { self.len == N }
    pub fn push(&mut self, event: ToolEvent) -> bool {
        if self.len >= N { return false; }
        self.events[self.len] = event;
        self.len += 1;
        true
    }
    pub fn clear(&mut self) { self.len = 0; }
    pub fn iter(&self) -> std::slice::Iter<'_, ToolEvent> { self.events[..self.len].iter() }
}

impl<const N: usize> Default for FixedEventBuffer<N> {
    fn default() -> Self { Self::new() }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolEngineError { BufferFull, InvalidParameter, ProcessingError }

/// Audio + event engine for tool-style modules.
pub trait ToolEngine<const N: usize>: Send {
    fn initialize(&mut self, sample_rate: f64, max_block_size: usize);
    fn reset(&mut self);
    fn process_events(&mut self, events: &FixedEventBuffer<N>, num_samples: usize) -> Result<(), ToolEngineError>;
    fn process_audio(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize);
}

/// Adapts a [`ToolEngine`] into a [`DspGraphNode`] so tool modules can sit in
/// a [`CompiledAudioGraph`] alongside [`MonoEngine`]-style nodes.
pub struct ToolGraphNode<const N: usize, E: ToolEngine<N>> {
    engine: E,
    events: FixedEventBuffer<N>,
    sample_rate: f64,
    max_block_size: usize,
    initialized: bool,
}

impl<const N: usize, E: ToolEngine<N>> ToolGraphNode<N, E> {
    pub fn new(engine: E) -> Self {
        Self { engine, events: FixedEventBuffer::new(), sample_rate: 48_000.0, max_block_size: 256, initialized: false }
    }
    pub fn push_event(&mut self, event: ToolEvent) -> bool { self.events.push(event) }
    pub fn clear_events(&mut self) { self.events.clear(); }
    pub fn pending_events(&self) -> usize { self.events.len() }
}

impl<const N: usize, E: ToolEngine<N> + Send> DspGraphNode for ToolGraphNode<N, E> {
    fn initialize(&mut self, sample_rate: f64, max_block_size: usize) {
        self.sample_rate = sample_rate;
        self.max_block_size = max_block_size;
        self.engine.initialize(sample_rate, max_block_size);
        self.initialized = true;
    }
    fn reset(&mut self) { self.events.clear(); self.engine.reset(); }
    fn process_node(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize) {
        let _ = self.engine.process_events(&self.events, num_samples);
        self.events.clear();
        self.engine.process_audio(inputs, outputs, num_channels, num_samples);
    }
    fn node_name(&self) -> &'static str { "ToolGraphNode" }
}

// ============================================================================
// Regressioni sidechain aux + stereo/surround link [GRAPH-SIDECHAIN-LINK-01]
// ============================================================================
#[cfg(test)]
mod sidechain_link_tests {
    use super::*;

    #[test]
    fn stereo_link_max_peak_detector() {
        let link_mode = StereoLinkMode::IndependentSidechainLink;
        let pairs = build_surround_adjacent_pairs(2);
        let lfe = lfe_index_for_channel_count(2);

        let k0 = [-0.8, 0.0];
        let k1 = [0.3, 0.0];
        let keys: [&[f64]; 2] = [&k0, &k1];
        let gr = compute_linked_gain_reduction(&keys, link_mode, &pairs, lfe);
        assert_eq!(gr, 0.8);
        assert_eq!(lfe, None);
    }

    #[test]
    fn stereo_link_5_1_lfe_isolation() {
        let link_mode = StereoLinkMode::IndependentSidechainLink;
        let pairs = build_surround_adjacent_pairs(6);
        let lfe = lfe_index_for_channel_count(6);
        assert_eq!(lfe, Some(3));

        let silent = [0.0, 0.0];
        let strong_lfe = [0.99, 0.0];
        let light_lr = [-0.2, -0.2];
        let mut keys: [&[f64]; 6] = [&silent; 6];
        keys[3] = &strong_lfe;
        keys[0] = &light_lr; // L/R leggera
        let gr = compute_linked_gain_reduction(&keys, link_mode, &pairs, lfe);
        assert!((gr - 0.2).abs() < 1e-9);
    }

    #[test]
    fn stereo_link_7_1_lfe_isolation() {
        let link_mode = StereoLinkMode::IndependentSidechainLink;
        let pairs = build_surround_adjacent_pairs(8);
        let lfe = lfe_index_for_channel_count(8);
        assert_eq!(lfe, Some(3));

        let silent = [0.0, 0.0];
        let strong_lfe = [1.0, 1.0];
        let lr = [0.5, 0.5];
        let lsrs = [0.3, 0.3];
        let lrsrrs = [0.7, 0.7];
        let mut keys: [&[f64]; 8] = [&silent; 8];
        keys[3] = &strong_lfe; // LFE escluso
        keys[0] = &lr;         // L/R
        keys[4] = &lsrs;       // Ls/Rs
        keys[6] = &lrsrrs;     // Lrs/Rrs
        let gr = compute_linked_gain_reduction(&keys, link_mode, &pairs, lfe);
        assert!((gr - 0.7).abs() < 1e-9);
    }

    #[test]
    fn apply_linked_gain_reduction_skips_lfe() {
        let mut ch0 = [0.5, -0.25]; // canale normale indice 0
        let mut ch1 = [0.0, 0.0];   // canale indice 1
        let mut ch2 = [0.0, 0.0];   // canale indice 2
        let mut ch3 = [0.9, -0.9];  // LFE canale indice 3
        let mut channels: [&mut [f64]; 4] = [&mut ch0, &mut ch1, &mut ch2, &mut ch3];

        apply_linked_gain_reduction(&mut channels, 0.4, Some(3));

        let gain = 1.0 - 0.4; // 0.6
        // ch0 dovrebbe essere attenuato di gain=0.6 -> 0.5 * 0.6 = 0.3
        assert!((ch0[0] - 0.5 * gain).abs() < 1e-9);
        // LFE (indice 3) non deve essere modificato
        assert_eq!(ch3, [0.9, -0.9]);
    }

    #[test]
    fn link_mode_off_returns_zero() {
        let pairs = build_surround_adjacent_pairs(2);
        let k0 = [1.0, 0.0];
        let k1 = [1.0, 0.0];
        let keys: [&[f64]; 2] = [&k0, &k1];
        let gr = compute_linked_gain_reduction(&keys, StereoLinkMode::Off, &pairs, None);
        assert_eq!(gr, 0.0);
    }

    #[test]
    fn silence_at_rest_sidechain_link() {
        let pairs = build_surround_adjacent_pairs(8);
        let lfe = lfe_index_for_channel_count(8);
        let silent = [0.0, 0.0];
        let keys: [&[f64]; 8] = [&silent; 8];

        let gr = compute_linked_gain_reduction(&keys, StereoLinkMode::IndependentSidechainLink, &pairs, lfe);
        assert_eq!(gr, 0.0);
        assert!(gr.is_finite());

        let mut zero0 = [0.0, 0.0];
        let mut zero1 = [0.0, 0.0];
        let mut channels: [&mut [f64]; 2] = [&mut zero0, &mut zero1];
        apply_linked_gain_reduction(&mut channels, gr, lfe);
        assert_eq!(&channels[0][..], &[0.0, 0.0][..]);
        assert_eq!(&channels[1][..], &[0.0, 0.0][..]);
    }

    #[test]
    fn build_adjacent_pairs_lcr_and_quad() {
        let lcr = build_surround_adjacent_pairs(3);
        assert_eq!(lcr[0], (0, 2));
        assert_eq!(lcr[1], (2, 1));
        assert_eq!(lcr[2], (usize::MAX, usize::MAX));
        assert_eq!(lcr[3], (usize::MAX, usize::MAX));
        assert_eq!(lfe_index_for_channel_count(3), None);

        let quad = build_surround_adjacent_pairs(4);
        assert_eq!(quad[0], (0, 1));
        assert_eq!(quad[1], (2, 3));
        assert_eq!(quad[2], (usize::MAX, usize::MAX));
        assert_eq!(lfe_index_for_channel_count(4), None);
    }
}

// ============================================================================
// Tests for ToolEvent / FixedEventBuffer / ToolEngine / ToolGraphNode
// ============================================================================
#[cfg(test)]
mod tool_tests {
    use super::*;

    struct TestEngine {
        received: Vec<ToolEvent>,
        silence_input: bool,
    }

    impl TestEngine {
        fn new() -> Self { Self { received: Vec::new(), silence_input: false } }
    }

    impl<const N: usize> ToolEngine<N> for TestEngine {
        fn initialize(&mut self, _sample_rate: f64, _max_block_size: usize) {}
        fn reset(&mut self) { self.received.clear(); }
        fn process_events(&mut self, events: &FixedEventBuffer<N>, _num_samples: usize) -> Result<(), ToolEngineError> {
            for ev in events.iter() { self.received.push(*ev); }
            Ok(())
        }
        fn process_audio(&mut self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], num_channels: usize, num_samples: usize) {
            for ch in 0..num_channels.min(outputs.len()) {
                if let Some(out) = outputs.get_mut(ch) {
                    let n = num_samples.min(out.len());
                    for i in 0..n {
                        let sample = inputs.get(ch).and_then(|s| s.get(i)).copied().unwrap_or(0.0);
                        out[i] = if self.silence_input { 0.0 } else { sample };
                    }
                }
            }
        }
    }

    #[test]
    fn tool_event_and_buffer_roundtrip() {
        const N: usize = 16;
        let mut buf = FixedEventBuffer::<N>::new();
        assert!(buf.is_empty());
        assert!(buf.push(ToolEvent::NoteOn { sample_offset: 10, note: 60, velocity: 0.8 }));
        assert_eq!(buf.len(), 1);
        assert!(buf.push(ToolEvent::ControlChange { sample_offset: 25, controller: 7, value: 0.5 }));
        assert_eq!(buf.len(), 2);
        assert!(!buf.is_full());
        let events: Vec<ToolEvent> = buf.iter().copied().collect();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], ToolEvent::NoteOn { sample_offset: 10, note: 60, velocity: 0.8 });
        assert_eq!(events[1], ToolEvent::ControlChange { sample_offset: 25, controller: 7, value: 0.5 });
        buf.clear();
        assert!(buf.is_empty());
    }

    #[test]
    fn tool_buffer_full_extra_push_returns_false() {
        const N: usize = 2;
        let mut buf = FixedEventBuffer::<N>::new();
        assert!(buf.push(ToolEvent::NoteOn { sample_offset: 0, note: 60, velocity: 0.9 }));
        assert!(buf.push(ToolEvent::ControlChange { sample_offset: 1, controller: 0, value: 1.0 }));
        assert!(buf.is_full());
        assert!(!buf.push(ToolEvent::PitchBend { sample_offset: 2, bend: 0.0 }));
        assert_eq!(buf.len(), N);
    }

    #[test]
    fn tool_graph_node_processes_events_then_audio() {
        const N: usize = 8;
        let mut node = ToolGraphNode::<N, _>::new(TestEngine::new());
        node.initialize(48_000.0, 256);
        node.push_event(ToolEvent::NoteOn { sample_offset: 0, note: 60, velocity: 0.8 });
        node.push_event(ToolEvent::ControlChange { sample_offset: 5, controller: 7, value: 0.5 });
        assert_eq!(node.pending_events(), 2);
        node.process_node(&[], &mut [], 1, 64);
        node.clear_events();
        assert_eq!(node.pending_events(), 0);
        node.reset();
        assert!(node.pending_events() == 0);
    }

    #[test]
    fn tool_graph_node_reset_and_init() {
        const N: usize = 4;
        let engine = TestEngine::new();
        let mut node = ToolGraphNode::<N, _>::new(engine);
        node.initialize(44_100.0, 512);
        node.push_event(ToolEvent::Trigger { sample_offset: 3 });
        assert_eq!(node.pending_events(), 1);
        node.reset();
        assert_eq!(node.pending_events(), 0);
        assert!(node.initialized);
    }
}
