use eyre::Result;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone)]
pub struct AudioPreprocessor {
    pub target_sample_rate: u32,
}

impl Default for AudioPreprocessor {
    fn default() -> Self {
        Self {
            target_sample_rate: TARGET_SAMPLE_RATE,
        }
    }
}

impl AudioPreprocessor {
    pub fn process(&self, samples: &[i16], sample_rate: u32) -> Result<(Vec<f32>, u32)> {
        let normalized = normalize_i16(samples);
        if sample_rate == self.target_sample_rate {
            return Ok((normalized, self.target_sample_rate));
        }
        Ok((
            linear_resample(&normalized, sample_rate, self.target_sample_rate),
            self.target_sample_rate,
        ))
    }
}

pub fn normalize_i16(samples: &[i16]) -> Vec<f32> {
    samples
        .iter()
        .map(|&x| (x as f32 / 32768.0).clamp(-1.0, 1.0))
        .collect()
}

fn linear_resample(samples: &[f32], in_sr: u32, out_sr: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let ratio = out_sr as f64 / in_sr as f64;
    let out_len = ((samples.len() as f64) * ratio).round() as usize;
    (0..out_len)
        .map(|i| {
            let src_pos = i as f64 / ratio;
            let left = src_pos.floor() as usize;
            let right = (left + 1).min(samples.len() - 1);
            let frac = (src_pos - left as f64) as f32;
            samples[left] * (1.0 - frac) + samples[right] * frac
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{linear_resample, normalize_i16};

    #[test]
    fn normalize_i16_bounds() {
        let values = normalize_i16(&[-32768, 0, 32767]);
        assert_eq!(values[0], -1.0);
        assert!(values[2] <= 1.0);
    }

    #[test]
    fn resample_length_matches_ratio() {
        let src = vec![0.0; 48_000];
        let out = linear_resample(&src, 48_000, 16_000);
        assert!((out.len() as isize - 16_000).abs() <= 1);
    }
}
