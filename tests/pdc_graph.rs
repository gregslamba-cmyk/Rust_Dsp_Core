//! Integration tests for Plugin Delay Compensation (PDC) in `dsp_graph`.
//!
//! Covers:
//! - Critical-path latency computation (serial chains).
//! - Parallel-branch alignment (diamond graph feeding a summer mixer).
//! - `CompensationDelayLine` impulse response (exact integer delay).
//! - Graph `process()` produces finite output and preserves digital silence.

use core_dsp::core_dsp_modules::dsp_graph::{
    AudioGraphBuilder, CompensationDelayLine, DspGraphNode, GainPanNode, SplitterNode,
    SummerMixerNode,
};

/// Latency node with a configurable integer delay (in samples).
struct TestLatencyNode {
    delay: usize,
    buffer: Vec<f64>,
    write_idx: usize,
}

impl TestLatencyNode {
    fn new(delay: usize) -> Self {
        Self {
            delay: delay.max(1),
            buffer: vec![0.0; delay.max(1)],
            write_idx: 0,
        }
    }
}

impl DspGraphNode for TestLatencyNode {
    fn latency_samples(&self) -> usize {
        self.delay
    }
    fn process_node(
        &mut self,
        inputs: &[&[f64]],
        outputs: &mut [&mut [f64]],
        num_channels: usize,
        num_samples: usize,
    ) {
        let in_ch: &[f64] = inputs.first().copied().unwrap_or(&[]);
        let out_ch = outputs.get_mut(0).map(|s| s.as_mut()).unwrap_or(&mut []);
        let len = self.buffer.len();
        for i in 0..num_samples.min(in_ch.len()).min(out_ch.len()) {
            let read_idx = (self.write_idx + len - self.delay) % len;
            out_ch[i] = self.buffer[read_idx];
            self.buffer[self.write_idx] = in_ch[i];
            self.write_idx = (self.write_idx + 1) % len;
        }
        for ch in 1..num_channels {
            let ch_out = outputs.get_mut(ch).map(|s| s.as_mut()).unwrap_or(&mut []);
            for v in ch_out.iter_mut().take(num_samples) {
                *v = 0.0;
            }
        }
    }
    fn node_name(&self) -> &'static str {
        "TestLatencyNode"
    }
}

#[test]
fn pdc_critical_path_serial_latency_sums() {
    let mut builder = AudioGraphBuilder::new();
    builder.add_node("src", Box::new(SplitterNode));
    builder.add_node("d1", Box::new(TestLatencyNode::new(64)));
    builder.add_node("d2", Box::new(TestLatencyNode::new(32)));
    builder.add_node("out", Box::new(GainPanNode::new(1.0, 0.0)));
    let _ = builder.connect(0, 1);
    let _ = builder.connect(1, 2);
    let _ = builder.connect(2, 3);
    let graph = builder
        .compile(48_000.0, 256, 2)
        .expect("serial chain must compile");
    assert_eq!(
        graph.latency_samples(),
        96,
        "critical-path latency must equal 64 + 32"
    );
}

#[test]
fn pdc_parallel_branches_align_at_mixer() {
    let mut builder = AudioGraphBuilder::new();
    builder.add_node("src", Box::new(SplitterNode));
    builder.add_node("a", Box::new(TestLatencyNode::new(100)));
    builder.add_node("b", Box::new(TestLatencyNode::new(10)));
    builder.add_node("mix", Box::new(SummerMixerNode::new()));
    builder.add_node("out", Box::new(GainPanNode::new(1.0, 0.0)));
    let _ = builder.connect(0, 1);
    let _ = builder.connect(0, 2);
    let _ = builder.connect(1, 3);
    let _ = builder.connect(2, 3);
    let _ = builder.connect(3, 4);
    let graph = builder
        .compile(48_000.0, 256, 2)
        .expect("diamond must compile");
    assert_eq!(
        graph.latency_samples(),
        100,
        "critical path = max(100, 10) + 0"
    );
}

#[test]
fn compensation_delay_line_delays_impulse_exactly() {
    let mut line = CompensationDelayLine::new(1, 5, 256);
    let mut data = vec![0.0f64; 10];
    data[0] = 1.0;
    line.process_block(0, &mut data);
    assert!(data[..5].iter().all(|&x| x == 0.0), "samples before delay must be 0");
    assert_eq!(data[5], 1.0, "impulse must appear exactly at the delay position");
    assert!(data[6..].iter().all(|&x| x == 0.0), "samples after impulse must be 0");
}

#[test]
fn compensation_delay_line_zero_delay_is_passthrough() {
    let mut line = CompensationDelayLine::new(1, 0, 256);
    let mut data = vec![0.5f64; 8];
    line.process_block(0, &mut data);
    for v in &data {
        assert_eq!(*v, 0.5, "zero-delay line must be bit-transparent");
    }
}

#[test]
fn pdc_graph_process_with_delays_completes_finite() {
    let mut builder = AudioGraphBuilder::new();
    builder.add_node("src", Box::new(SplitterNode));
    builder.add_node("d1", Box::new(TestLatencyNode::new(32)));
    builder.add_node("d2", Box::new(TestLatencyNode::new(16)));
    builder.add_node("mix", Box::new(SummerMixerNode::new()));
    builder.add_node("out", Box::new(GainPanNode::new(1.0, 0.0)));
    let _ = builder.connect(0, 1);
    let _ = builder.connect(0, 2);
    let _ = builder.connect(1, 3);
    let _ = builder.connect(2, 3);
    let _ = builder.connect(3, 4);
    let mut graph = builder.compile(48_000.0, 256, 2).expect("must compile");
    let num_samples = 128;
    let mut out = vec![0.0f64; num_samples];
    let mut outs: [&mut [f64]; 1] = [&mut out[..]];
    graph.process(&[], &mut outs, num_samples);
    for v in &out {
        assert!(!v.is_nan() && !v.is_infinite(), "output must be finite");
    }
}

#[test]
fn pdc_silence_in_silence_out() {
    let mut builder = AudioGraphBuilder::new();
    builder.add_node("src", Box::new(SplitterNode));
    builder.add_node("d1", Box::new(TestLatencyNode::new(64)));
    builder.add_node("d2", Box::new(TestLatencyNode::new(32)));
    builder.add_node("out", Box::new(GainPanNode::new(1.0, 0.0)));
    let _ = builder.connect(0, 1);
    let _ = builder.connect(1, 2);
    let _ = builder.connect(2, 3);
    let mut graph = builder.compile(48_000.0, 256, 2).expect("must compile");
    let num_samples = 256;
    let mut out = vec![0.0f64; num_samples];
    let mut outs: [&mut [f64]; 1] = [&mut out[..]];
    graph.process(&[], &mut outs, num_samples);
    for v in &out {
        assert_eq!(*v, 0.0, "silence input must yield silence output");
    }
}