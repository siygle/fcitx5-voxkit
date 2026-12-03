//! Pause detection over 16 kHz dictation audio, so a long dictation can be
//! transcribed in pieces while the user is still talking.
//!
//! Ported from Hex (anomalyco/hex, MIT), `src/transcription/pause_segmenter.rs`
//! at 5a9d956, with its dictation thresholds (PR #3077): a dictation shorter
//! than 10 s is never cut, so it keeps the single whole-clip path; a longer
//! one is cut in the middle of a pause of at least 400 ms (300 ms once the
//! piece reaches 18 s).
//!
//! Speech is any 20 ms frame at least 12 dB above an adaptive noise floor and
//! never quieter than -55 dBFS. The floor starts at the first frame, falls at
//! once and rises slowly (~3 dB/s), so word gaps cannot drag it up to speech.

use std::time::Duration;

const SAMPLE_RATE: usize = 16_000;
pub const FRAME_SAMPLES: usize = SAMPLE_RATE / 50;
const SPEECH_MARGIN_DB: f32 = 12.0;
const MINIMUM_SPEECH_DB: f32 = -55.0;
const LOWEST_FLOOR_DB: f32 = -90.0;
const FLOOR_RISE_DB_PER_FRAME: f32 = 0.06;

const MINIMUM_PIECE: Duration = Duration::from_secs(10);
const PAUSE: Duration = Duration::from_millis(400);
const LONG_PIECE: Duration = Duration::from_secs(18);
const LONG_PIECE_PAUSE: Duration = Duration::from_millis(300);

#[derive(Default)]
struct SpeechFrames {
    floor_db: Option<f32>,
}

impl SpeechFrames {
    fn is_speech(&mut self, frame: &[f32]) -> bool {
        // DC is removed first: some built-in microphones carry an offset far
        // louder than the speech on it (Hex #841).
        let count = frame.len() as f32;
        let mean = frame.iter().sum::<f32>() / count;
        let energy = frame.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>() / count;
        let level_db = if energy.is_finite() {
            10.0 * energy.max(1e-18).log10()
        } else {
            0.0
        };
        let floor_db = match self.floor_db {
            Some(floor) if level_db >= floor => floor + FLOOR_RISE_DB_PER_FRAME,
            _ => level_db.max(LOWEST_FLOOR_DB),
        };
        self.floor_db = Some(floor_db);
        level_db > (floor_db + SPEECH_MARGIN_DB).max(MINIMUM_SPEECH_DB)
    }
}

#[derive(Default)]
pub struct PauseSegmenter {
    speech: SpeechFrames,
    frame: Vec<f32>,
    position: usize,
    piece_start: usize,
    silent_frames: usize,
    heard_speech: bool,
}

impl PauseSegmenter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Consumes contiguous 16 kHz samples and returns the last cut found in
    /// them, as an offset from the first sample ever pushed.
    pub fn push(&mut self, mut samples: &[f32]) -> Option<usize> {
        let mut cut = None;
        while !samples.is_empty() {
            let take = samples.len().min(FRAME_SAMPLES - self.frame.len());
            self.frame.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.frame.len() == FRAME_SAMPLES {
                cut = self.complete_frame().or(cut);
                self.frame.clear();
            }
        }
        cut
    }

    fn complete_frame(&mut self) -> Option<usize> {
        self.position += FRAME_SAMPLES;
        if self.speech.is_speech(&self.frame) {
            self.silent_frames = 0;
            self.heard_speech = true;
            return None;
        }
        self.silent_frames += 1;
        let piece = self.position - self.piece_start;
        let pause = if piece >= samples(LONG_PIECE) {
            LONG_PIECE_PAUSE
        } else {
            PAUSE
        };
        if !self.heard_speech
            || piece < samples(MINIMUM_PIECE)
            || self.silent_frames * FRAME_SAMPLES < samples(pause)
        {
            return None;
        }
        let cut = self.position - self.silent_frames * FRAME_SAMPLES / 2;
        self.piece_start = cut;
        self.silent_frames = 0;
        self.heard_speech = false;
        Some(cut)
    }
}

const fn samples(duration: Duration) -> usize {
    duration.as_millis() as usize * SAMPLE_RATE / 1_000
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f32) -> Vec<f32> {
        (0..(seconds * SAMPLE_RATE as f32) as usize)
            .map(|i| (i as f32 * 0.07).sin() * 0.3)
            .collect()
    }

    fn quiet(seconds: f32) -> Vec<f32> {
        (0..(seconds * SAMPLE_RATE as f32) as usize)
            .map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.0005)
            .collect()
    }

    #[test]
    fn short_dictation_is_never_cut() {
        let mut seg = PauseSegmenter::new();
        let mut audio = quiet(0.5);
        audio.extend(tone(4.0));
        audio.extend(quiet(1.0));
        audio.extend(tone(4.0));
        assert_eq!(seg.push(&audio), None);
    }

    #[test]
    fn long_dictation_is_cut_in_a_pause() {
        let mut seg = PauseSegmenter::new();
        let mut audio = quiet(0.5);
        audio.extend(tone(11.0));
        let pause_start = audio.len();
        audio.extend(quiet(0.6));
        let pause_end = audio.len();
        audio.extend(tone(2.0));
        let cut = seg.push(&audio).expect("cut at the pause");
        assert!(cut > pause_start && cut < pause_end, "cut {cut}");
    }

    #[test]
    fn a_short_breath_does_not_cut() {
        let mut seg = PauseSegmenter::new();
        let mut audio = quiet(0.5);
        audio.extend(tone(11.0));
        audio.extend(quiet(0.2));
        audio.extend(tone(2.0));
        assert_eq!(seg.push(&audio), None);
    }

    #[test]
    fn pushing_in_small_blocks_matches_one_push() {
        let mut audio = quiet(0.5);
        audio.extend(tone(11.0));
        audio.extend(quiet(0.6));
        audio.extend(tone(1.0));
        let whole = PauseSegmenter::new().push(&audio);
        let mut seg = PauseSegmenter::new();
        let mut last = None;
        for block in audio.chunks(1_234) {
            last = seg.push(block).or(last);
        }
        assert_eq!(whole, last);
    }
}
