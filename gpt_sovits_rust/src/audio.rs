use anyhow::Result;
use hound::{WavWriter, SampleFormat};
use std::path::Path;

/// Audio data structure
pub struct AudioData {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioData {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            samples,
            sample_rate,
        }
    }
}

/// Save audio data to WAV file
pub fn save_wav(audio_data: &AudioData, sample_rate: u32, path: &Path) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };

    let mut writer = WavWriter::create(path, spec)?;
    
    for sample in &audio_data.samples {
        // Clamp sample to valid range for WAV
        let clamped_sample = sample.clamp(-1.0, 1.0);
        writer.write_sample((clamped_sample * std::i32::MAX as f32) as i32)?;
    }
    
    writer.finalize()?;
    Ok(())
}

/// Load audio from WAV file
pub fn load_wav(path: &Path) -> Result<AudioData> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    
    let samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Int => {
            reader.samples::<i32>()
                .map(|s| s.map(|sample| sample as f32 / std::i32::MAX as f32))
                .collect::<std::result::Result<Vec<_>, _>>()?
        },
        SampleFormat::Float => {
            reader.samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
    };
    
    Ok(AudioData {
        samples,
        sample_rate: spec.sample_rate,
    })
}

/// Resample audio to target sample rate (simplified)
pub fn resample_audio(audio: &AudioData, target_sample_rate: u32) -> AudioData {
    if audio.sample_rate == target_sample_rate {
        return audio.clone();
    }
    
    // Simple resampling by dropping/adding samples (in practice, use proper resampling)
    let ratio = target_sample_rate as f32 / audio.sample_rate as f32;
    let new_len = (audio.samples.len() as f32 * ratio) as usize;
    
    let mut new_samples = Vec::with_capacity(new_len);
    for i in 0..new_len {
        let src_idx = (i as f32 / ratio) as usize;
        if src_idx < audio.samples.len() {
            new_samples.push(audio.samples[src_idx]);
        }
    }
    
    AudioData {
        samples: new_samples,
        sample_rate: target_sample_rate,
    }
}

/// Preprocess audio for model input
pub fn preprocess_audio(audio: &AudioData) -> Result<Vec<f32>> {
    // In a real implementation, this would include:
    // - Audio normalization
    // - Feature extraction (e.g., mel-spectrogram)
    // - Padding/truncation
    
    // For now, return the samples directly
    Ok(audio.samples.clone())
}