use crate::{audio::AudioPreprocessor, session};
use eyre::{ContextCompat, Result};
use ndarray::{Array2, ArrayViewD, Axis};
use ort::session::Session;
use std::{collections::VecDeque, path::Path};

#[derive(Debug, Clone)]
#[repr(C)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub samples: Vec<i16>,
}

#[derive(Debug, Clone)]
pub struct SegmentationConfig {
    pub duration_s: f64,
    pub step_s: f64,
    pub threshold_on: f32,
    pub threshold_off: f32,
    pub min_duration_on_s: f64,
    pub min_duration_off_s: f64,
}

impl Default for SegmentationConfig {
    fn default() -> Self {
        Self {
            duration_s: 10.0,
            step_s: 0.5,
            threshold_on: 0.3,
            threshold_off: 0.2,
            min_duration_on_s: 0.0,
            min_duration_off_s: 0.0,
        }
    }
}

pub fn inspect_onnx_io(session: &Session) -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
    let input_names = session.inputs.iter().map(|i| i.name.clone()).collect();
    let input_shapes = session
        .inputs
        .iter()
        .map(|i| format!("{:?}", i.input_type))
        .collect();
    let output_names = session.outputs.iter().map(|o| o.name.clone()).collect();
    let output_shapes = session
        .outputs
        .iter()
        .map(|o| format!("{:?}", o.output_type))
        .collect();

    (input_names, input_shapes, output_names, output_shapes)
}

pub fn get_segments<P: AsRef<Path>>(
    samples: &[i16],
    sample_rate: u32,
    model_path: P,
) -> Result<impl Iterator<Item = Result<Segment>> + '_> {
    let mut session = session::create_session(model_path.as_ref())?;
    let cfg = SegmentationConfig::default();
    let audio = AudioPreprocessor::default();
    let (audio_f32, sr) = audio.process(samples, sample_rate)?;

    let (in_names, in_shapes, out_names, out_shapes) = inspect_onnx_io(&session);
    if std::env::var("PYANNOTE_RS_DEBUG").is_ok() {
        eprintln!(
            "segmentation io => inputs={:?} shapes={:?}; outputs={:?} shapes={:?}",
            in_names, in_shapes, out_names, out_shapes
        );
    }

    let scores = sliding_window_scores(&mut session, &audio_f32, sr, &cfg)?;
    if std::env::var("PYANNOTE_RS_DEBUG").is_ok() {
        debug_scores(&scores);
    }

    let mut all_segments = Vec::new();
    for track in 0..scores.ncols() {
        let track_scores = scores.column(track).to_vec();
        let frame_hz = scores.nrows() as f64 / (audio_f32.len() as f64 / sr as f64);
        let track_segments = post_process_track(
            &track_scores,
            frame_hz,
            cfg.threshold_on,
            cfg.threshold_off,
            cfg.min_duration_on_s,
            cfg.min_duration_off_s,
        );
        if std::env::var("PYANNOTE_RS_DEBUG").is_ok() {
            let active = track_scores
                .iter()
                .filter(|v| **v >= cfg.threshold_on)
                .count();
            eprintln!(
                "track {} active_ratio {:.3} segments {}",
                track,
                active as f64 / track_scores.len() as f64,
                track_segments.len()
            );
        }

        for (start, end) in track_segments {
            let start_idx = (start * sr as f64).floor().max(0.0) as usize;
            let end_idx = (end * sr as f64).ceil().max(0.0) as usize;
            let end_idx = end_idx.min(audio_f32.len());
            let segment_i16: Vec<i16> = audio_f32[start_idx.min(end_idx)..end_idx]
                .iter()
                .map(|x| (*x * 32768.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16)
                .collect();
            all_segments.push(Segment {
                start,
                end,
                samples: segment_i16,
            });
        }
    }

    if all_segments.is_empty() {
        for (start, end) in fallback_vad_intervals(&scores, audio_f32.len(), sr) {
            let start_idx = (start * sr as f64).floor().max(0.0) as usize;
            let end_idx = (end * sr as f64).ceil().max(0.0) as usize;
            let end_idx = end_idx.min(audio_f32.len());
            let segment_i16: Vec<i16> = audio_f32[start_idx.min(end_idx)..end_idx]
                .iter()
                .map(|x| (*x * 32768.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16)
                .collect();
            all_segments.push(Segment {
                start,
                end,
                samples: segment_i16,
            });
        }
    }

    all_segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut queue: VecDeque<Segment> = all_segments.into();
    Ok(std::iter::from_fn(move || queue.pop_front().map(Ok)))
}

fn sliding_window_scores(
    session: &mut Session,
    audio: &[f32],
    sample_rate: u32,
    cfg: &SegmentationConfig,
) -> Result<Array2<f32>> {
    let win_samples = (cfg.duration_s * sample_rate as f64).round() as usize;
    let step_samples = (cfg.step_s * sample_rate as f64).round().max(1.0) as usize;
    let total_samples = audio.len();

    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos < total_samples {
        starts.push(pos);
        if pos + win_samples >= total_samples {
            break;
        }
        pos += step_samples;
    }

    let mut first: Option<(usize, usize)> = None;
    let mut windows = Vec::new();

    for start in &starts {
        let end = (*start + win_samples).min(total_samples);
        let mut win = vec![0.0f32; win_samples];
        let copy_len = end - *start;
        win[..copy_len].copy_from_slice(&audio[*start..end]);

        let array = ndarray::Array1::from_vec(win)
            .insert_axis(Axis(0))
            .insert_axis(Axis(1));
        let inputs = ort::inputs![ort::value::TensorRef::from_array_view(
            array.view().into_dyn()
        )?];
        let outs = session.run(inputs)?;
        let out_name = outs.keys().next().context("no output")?.to_string();
        let extracted = outs
            .get(&out_name)
            .context("output not found")?
            .try_extract_tensor::<f32>()?;
        let shape: Vec<usize> = (0..extracted.0.len())
            .map(|i| extracted.0[i] as usize)
            .collect();
        let view = ArrayViewD::<f32>::from_shape(ndarray::IxDyn(&shape), extracted.1)?;
        let normalized = maybe_apply_sigmoid(normalize_output(view)?);

        if first.is_none() {
            first = Some((normalized.nrows(), normalized.ncols()));
        }
        windows.push((*start, normalized));
    }

    let (frames_per_window, tracks) = first.context("segmentation produced empty windows")?;
    let frame_hz = frames_per_window as f64 / cfg.duration_s;
    let global_frames =
        ((total_samples as f64 / sample_rate as f64) * frame_hz).ceil() as usize + 1;

    let mut global_scores = Array2::<f32>::zeros((global_frames, tracks));
    let mut global_weights = vec![0.0f32; global_frames];
    let weights = if starts.len() <= 1 {
        vec![1.0; frames_per_window]
    } else {
        hann_weights(frames_per_window)
    };

    for (start_sample, win_scores) in windows {
        let start_s = start_sample as f64 / sample_rate as f64;
        let global_start = (start_s * frame_hz).round() as usize;
        for frame in 0..frames_per_window {
            let g = global_start + frame;
            if g >= global_frames {
                continue;
            }
            let w = weights[frame];
            global_weights[g] += w;
            for t in 0..tracks {
                global_scores[(g, t)] += win_scores[(frame, t)] * w;
            }
        }
    }

    for g in 0..global_frames {
        let w = global_weights[g];
        if w > 0.0 {
            for t in 0..tracks {
                global_scores[(g, t)] /= w;
            }
        }
    }

    Ok(global_scores)
}

fn normalize_output(view: ArrayViewD<'_, f32>) -> Result<Array2<f32>> {
    match view.ndim() {
        2 => {
            let s = view.shape();
            let (a, b) = (s[0], s[1]);
            let arr = if a < b && a <= 8 {
                view.to_owned()
                    .into_dimensionality::<ndarray::Ix2>()?
                    .reversed_axes()
            } else {
                view.to_owned().into_dimensionality::<ndarray::Ix2>()?
            };
            Ok(arr)
        }
        3 => {
            let s = view.shape().to_vec();
            let v3 = view.into_dimensionality::<ndarray::Ix3>()?;
            let batched = v3.index_axis(Axis(0), 0);
            let arr = if s[1] <= 8 && s[2] > s[1] {
                batched.reversed_axes().to_owned()
            } else {
                batched.to_owned()
            };
            Ok(arr)
        }
        _ => eyre::bail!("unsupported segmentation output shape: {:?}", view.shape()),
    }
}

fn hann_weights(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| {
            let phase = (2.0 * std::f32::consts::PI * i as f32) / (n as f32 - 1.0);
            0.5 * (1.0 - phase.cos())
        })
        .collect()
}

fn post_process_track(
    scores: &[f32],
    frame_hz: f64,
    threshold_on: f32,
    threshold_off: f32,
    min_duration_on_s: f64,
    min_duration_off_s: f64,
) -> Vec<(f64, f64)> {
    let mut active = vec![false; scores.len()];
    let mut state = false;
    for (i, s) in scores.iter().enumerate() {
        if !state && *s >= threshold_on {
            state = true;
        } else if state && *s <= threshold_off {
            state = false;
        }
        active[i] = state;
    }

    // fill short off gaps
    let min_off = (min_duration_off_s * frame_hz).round() as usize;
    let mut i = 0;
    while i < active.len() {
        if active[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < active.len() && !active[i] {
            i += 1;
        }
        let end = i;
        if start > 0 && end < active.len() && end - start <= min_off {
            for v in &mut active[start..end] {
                *v = true;
            }
        }
    }

    let min_on = (min_duration_on_s * frame_hz).round() as usize;
    let mut segments = Vec::new();
    let mut idx = 0;
    while idx < active.len() {
        if !active[idx] {
            idx += 1;
            continue;
        }
        let start = idx;
        while idx < active.len() && active[idx] {
            idx += 1;
        }
        let end = idx;
        if end - start >= min_on.max(1) {
            segments.push((start as f64 / frame_hz, end as f64 / frame_hz));
        }
    }
    segments
}

fn debug_scores(scores: &Array2<f32>) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for v in scores.iter() {
        min = min.min(*v);
        max = max.max(*v);
        sum += *v as f64;
    }
    let mean = sum / scores.len() as f64;
    eprintln!(
        "global_scores stats => min {:.4} max {:.4} mean {:.4}",
        min, max, mean
    );
}

fn maybe_apply_sigmoid(mut scores: Array2<f32>) -> Array2<f32> {
    let outside_unit_range = scores.iter().any(|v| *v < 0.0 || *v > 1.0);
    if outside_unit_range {
        for v in &mut scores {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
    }
    scores
}

fn fallback_vad_intervals(
    scores: &Array2<f32>,
    n_samples: usize,
    sample_rate: u32,
) -> Vec<(f64, f64)> {
    if scores.nrows() == 0 || scores.ncols() == 0 || n_samples == 0 {
        return Vec::new();
    }

    let frame_hz = scores.nrows() as f64 / (n_samples as f64 / sample_rate as f64);
    let mut active = vec![false; scores.nrows()];
    for frame in 0..scores.nrows() {
        let row = scores.row(frame);
        let mut best_idx = 0usize;
        let mut best = f32::MIN;
        for (idx, value) in row.iter().enumerate() {
            if *value > best {
                best = *value;
                best_idx = idx;
            }
        }
        active[frame] = best_idx != 0;
    }

    let mut segments = Vec::new();
    let mut i = 0usize;
    while i < active.len() {
        if !active[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < active.len() && active[i] {
            i += 1;
        }
        let end = i;
        segments.push((start as f64 / frame_hz, end as f64 / frame_hz));
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postprocess_fills_holes_and_drops_short_turns() {
        let scores = vec![0.8, 0.8, 0.1, 0.8, 0.8, 0.1, 0.1, 0.8];
        let segs = post_process_track(&scores, 10.0, 0.5, 0.3, 0.2, 0.15);
        assert_eq!(segs.len(), 1);
        assert!(segs[0].1 > 0.6);
    }

    #[test]
    fn overlap_add_constant_keeps_constant() {
        let n = 128;
        let w = hann_weights(n);
        let mut sum = vec![0.0f32; n * 2];
        let mut ws = vec![0.0f32; n * 2];
        for start in [0usize, n / 2] {
            for i in 0..n {
                let g = start + i;
                sum[g] += 0.7 * w[i];
                ws[g] += w[i];
            }
        }
        for i in n / 2..n {
            let v = sum[i] / ws[i].max(1e-9);
            assert!((v - 0.7).abs() < 1e-4);
        }
    }

    #[test]
    fn sigmoid_is_applied_to_logits() {
        let scores = Array2::from_shape_vec((2, 2), vec![-2.0, 0.0, 2.0, 4.0]).unwrap();
        let out = maybe_apply_sigmoid(scores);
        assert!(out[(0, 0)] > 0.0 && out[(0, 0)] < 0.5);
        assert!(out[(1, 1)] < 1.0);
    }

    #[test]
    fn fallback_vad_produces_segments_when_non_silence_track_wins() {
        let scores = Array2::from_shape_vec(
            (6, 3),
            vec![
                0.9, 0.1, 0.0, // silence
                0.2, 0.8, 0.0, // speech
                0.1, 0.7, 0.2, // speech
                0.8, 0.1, 0.1, // silence
                0.1, 0.1, 0.8, // speech
                0.9, 0.1, 0.0, // silence
            ],
        )
        .unwrap();
        let segments = fallback_vad_intervals(&scores, 16_000, 16_000);
        assert!(!segments.is_empty());
        assert!(segments.len() >= 2);
    }
}
