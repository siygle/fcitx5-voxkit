//! Pause detection over 16 kHz dictation audio, so a long dictation can be
//! transcribed in pieces while the user is still talking.
//!
//! Ported from Hex (anomalyco/hex, MIT), `src/transcription/pause_segmenter.rs`
//! and `src/transcription/engine/pause_chunks.rs` (PRs #3077, #3392, #3404,
//! #3456): a dictation shorter than 12 s stays on the single whole-clip path;
//! a longer one is cut in the middle of a pause of at least 650 ms (480 ms
//! once the piece reaches 18 s).
//!
//! Speech is any 20 ms frame at least 12 dB above an adaptive noise floor and
//! never quieter than -55 dBFS. The floor starts at the first frame, falls at
//! once and rises slowly (~3 dB/s), so word gaps cannot drag it up to speech.

use std::collections::VecDeque;
use std::time::Duration;

const SAMPLE_RATE: usize = 16_000;
pub const FRAME_SAMPLES: usize = SAMPLE_RATE / 50;
const SPEECH_MARGIN_DB: f32 = 12.0;
/// How far above the floor a frame may sit and still count as quiet.
const QUIET_MARGIN_DB: f32 = 4.0;
const MINIMUM_SPEECH_DB: f32 = -55.0;
/// Below this a frame is quiet whatever the floor (lower than MINIMUM_SPEECH_DB
/// so a quiet microphone's dictation is never stripped as quiet).
const QUIET_MINIMUM_DB: f32 = -70.0;
const LOWEST_FLOOR_DB: f32 = -90.0;
const FLOOR_RISE_DB_PER_FRAME: f32 = 0.06;

/// Dictation pause-chunking thresholds (Hex #3392): short dictations (<12 s)
/// stay on the single-clip path untouched, while long dictations seal chunks
/// at natural >=650 ms pauses (>=480 ms once a piece reaches 18 s).
const MINIMUM_PIECE: Duration = Duration::from_secs(12);
const PAUSE: Duration = Duration::from_millis(650);
const LONG_PIECE: Duration = Duration::from_secs(18);
const LONG_PIECE_PAUSE: Duration = Duration::from_millis(480);

/// Leading room audio kept before the first non-quiet frame of a chunk (100 ms).
pub const CHUNK_LEAD_IN_SAMPLES: usize = 1_600;
/// Maximum quiet tail sent to the decoder (80 ms, Hex #3392).
pub const CHUNK_TAIL_SAMPLES: usize = 1_280;

/// Steady low-level room hiss detector (Hex #3456): 300 ms of frames within
/// 3 dB of each other and <= -40 dBFS is steady noise, not speech.
const STEADY_FRAMES: usize = 15;
const STEADY_SPAN_DB: f32 = 3.0;
const STEADY_NOISE_MAX_DB: f32 = -40.0;

/// One frame against the noise floor.
pub struct FrameLevel {
    pub quiet: bool,
    pub speech: bool,
}

#[derive(Default)]
pub struct SpeechFrames {
    floor_db: Option<f32>,
}

impl SpeechFrames {
    /// DC-removed frame energy in dBFS, independent of the streaming floor.
    pub fn level_db(frame: &[f32]) -> f32 {
        // DC is removed first: some built-in microphones carry an offset far
        // louder than the speech on it (Hex #841).
        let count = frame.len() as f32;
        if count == 0.0 {
            return LOWEST_FLOOR_DB;
        }
        let mean = frame.iter().sum::<f32>() / count;
        let energy = frame.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>() / count;
        if energy.is_finite() {
            10.0 * energy.max(1e-18).log10()
        } else {
            0.0
        }
    }

    pub fn quiet_at(level: f32, floor: f32) -> bool {
        level <= (floor.max(LOWEST_FLOOR_DB) + QUIET_MARGIN_DB).max(QUIET_MINIMUM_DB)
    }

    pub fn is_speech(&mut self, frame: &[f32]) -> bool {
        self.classify(frame).speech
    }

    pub fn classify(&mut self, frame: &[f32]) -> FrameLevel {
        let level_db = Self::level_db(frame);
        let floor_db = match self.floor_db {
            Some(floor) if level_db >= floor => floor + FLOOR_RISE_DB_PER_FRAME,
            _ => level_db.max(LOWEST_FLOOR_DB),
        };
        self.floor_db = Some(floor_db);
        FrameLevel {
            quiet: Self::quiet_at(level_db, floor_db),
            speech: level_db > (floor_db + SPEECH_MARGIN_DB).max(MINIMUM_SPEECH_DB),
        }
    }
}

/// Whether any frame rises to speech over the piece's own noise floor,
/// discounting steady low-level room hiss that follows digital silence (#3456).
pub fn has_speech_level(samples: &[f32]) -> bool {
    let mut frames = SpeechFrames::default();
    let mut speech_flags: Vec<bool> = Vec::new();
    let mut steady_flags: Vec<bool> = Vec::new();
    let mut recent: VecDeque<(f32, usize)> = VecDeque::with_capacity(STEADY_FRAMES);

    for frame in samples.chunks_exact(FRAME_SAMPLES) {
        let level_db = SpeechFrames::level_db(frame);
        let is_speech = frames.classify(frame).speech;
        let idx = speech_flags.len();
        speech_flags.push(is_speech);
        steady_flags.push(false);
        if recent.len() == STEADY_FRAMES {
            recent.pop_front();
        }
        recent.push_back((level_db, idx));
        if recent.len() == STEADY_FRAMES {
            let (low, high) = recent
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &(lvl, _)| {
                    (lo.min(lvl), hi.max(lvl))
                });
            if high <= STEADY_NOISE_MAX_DB && high - low <= STEADY_SPAN_DB {
                for &(_, i) in &recent {
                    steady_flags[i] = true;
                }
            }
        }
    }
    speech_flags
        .into_iter()
        .zip(steady_flags)
        .any(|(speech, steady)| speech && !steady)
}

/// Trims excess leading silence before the first non-quiet frame down to
/// `CHUNK_LEAD_IN_SAMPLES`. Leaves an all-quiet slice untouched so quiet
/// microphones are never stripped.
pub fn trim_leading_silence(mut samples: Vec<f32>) -> Vec<f32> {
    let mut frames = SpeechFrames::default();
    let mut first_active = None;
    for (index, frame) in samples.chunks_exact(FRAME_SAMPLES).enumerate() {
        if !frames.classify(frame).quiet {
            first_active = Some(index * FRAME_SAMPLES);
            break;
        }
    }
    if let Some(active) = first_active {
        let trim = active.saturating_sub(CHUNK_LEAD_IN_SAMPLES);
        if trim > 0 {
            samples.drain(..trim);
        }
    }
    samples
}

/// Caps only confirmed quiet tail frames down to `CHUNK_TAIL_SAMPLES` (Hex
/// #3392, #3404). Uses a fixed whole-chunk minimum floor so an adaptive floor
/// cannot climb into continuous speech and truncate the end of a long chunk.
pub fn trim_trailing_silence(mut samples: Vec<f32>) -> Vec<f32> {
    let floor = samples
        .chunks_exact(FRAME_SAMPLES)
        .map(SpeechFrames::level_db)
        .fold(f32::INFINITY, f32::min);
    if !floor.is_finite() {
        return samples;
    }
    let last_active = samples
        .chunks_exact(FRAME_SAMPLES)
        .enumerate()
        .rev()
        .find(|(_, frame)| !SpeechFrames::quiet_at(SpeechFrames::level_db(frame), floor))
        .map(|(index, _)| index);
    if let Some(index) = last_active {
        let end = (index + 1) * FRAME_SAMPLES;
        samples.truncate(samples.len().min(end + CHUNK_TAIL_SAMPLES));
    }
    samples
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

    fn noise(duration_ms: usize, level_db: f32, seed: &mut u32) -> Vec<f32> {
        let amplitude = 10f32.powf(level_db / 20.0) * 3f32.sqrt();
        (0..duration_ms * SAMPLE_RATE / 1_000)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                amplitude * ((*seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0)
            })
            .collect()
    }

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
    fn short_dictation_under_12s_is_never_cut() {
        let mut seg = PauseSegmenter::new();
        let mut audio = quiet(0.5);
        audio.extend(tone(5.0));
        audio.extend(quiet(0.8));
        audio.extend(tone(5.0));
        assert_eq!(seg.push(&audio), None);
    }

    #[test]
    fn long_dictation_is_cut_in_a_clause_pause() {
        let mut seg = PauseSegmenter::new();
        let mut audio = quiet(0.5);
        audio.extend(tone(12.5));
        let pause_start = audio.len();
        audio.extend(quiet(0.8));
        let pause_end = audio.len();
        audio.extend(tone(2.0));
        let cut = seg.push(&audio).expect("cut at the pause");
        assert!(cut > pause_start && cut < pause_end, "cut {cut}");
    }

    #[test]
    fn a_short_breath_does_not_cut() {
        let mut seg = PauseSegmenter::new();
        let mut audio = quiet(0.5);
        audio.extend(tone(12.5));
        audio.extend(quiet(0.5)); // < 650 ms
        audio.extend(tone(2.0));
        assert_eq!(seg.push(&audio), None);
    }

    /// Syllable-like speech bursts separated by 60 ms word gaps, matching real
    /// speech so the adaptive noise floor resets between words.
    fn speech(seconds: f32) -> Vec<f32> {
        let mut out = Vec::new();
        let total = (seconds * SAMPLE_RATE as f32) as usize;
        while out.len() < total {
            let burst = tone(0.24);
            let take = burst.len().min(total - out.len());
            out.extend_from_slice(&burst[..take]);
            if out.len() < total {
                let gap = quiet(0.06);
                let take = gap.len().min(total - out.len());
                out.extend_from_slice(&gap[..take]);
            }
        }
        out
    }

    #[test]
    fn relaxes_pause_threshold_after_18s() {
        let mut seg = PauseSegmenter::new();
        let mut audio = quiet(0.5);
        audio.extend(speech(18.5));
        let pause_start = audio.len();
        audio.extend(quiet(0.5)); // >= 480 ms
        let pause_end = audio.len();
        audio.extend(speech(1.0));
        let cut = seg.push(&audio).expect("cut at 480ms+ pause after 18s");
        assert!(cut > pause_start && cut < pause_end, "cut {cut}");
    }

    #[test]
    fn pushing_in_small_blocks_matches_one_push() {
        let mut audio = quiet(0.5);
        audio.extend(tone(12.5));
        audio.extend(quiet(0.8));
        audio.extend(tone(1.0));
        let whole = PauseSegmenter::new().push(&audio);
        let mut seg = PauseSegmenter::new();
        let mut last = None;
        for block in audio.chunks(1_234) {
            last = seg.push(block).or(last);
        }
        assert_eq!(whole, last);
    }

    #[test]
    fn trim_trailing_silence_preserves_continuous_speech() {
        let speech = tone(15.0);
        let trimmed = trim_trailing_silence(speech.clone());
        assert_eq!(trimmed.len(), speech.len());

        let mut with_tail = quiet(0.2);
        with_tail.extend(tone(2.0));
        with_tail.extend(quiet(1.5));
        let trimmed = trim_trailing_silence(with_tail.clone());
        assert!(trimmed.len() < with_tail.len());
        assert!(trimmed.len() >= (2.2 * SAMPLE_RATE as f32) as usize);
    }

    #[test]
    fn steady_quiet_hiss_after_digital_silence_is_not_speech() {
        let mut seed = 2_344;
        let mut clip = vec![0.0; 4_800];
        clip.extend(noise(1_200, -48.0, &mut seed));
        assert!(!has_speech_level(&clip));

        // Modulated syllables at -48 dBFS still register as speech.
        let mut spoken = vec![0.0; 4_800];
        for _ in 0..5 {
            spoken.extend(noise(120, -48.0, &mut seed));
            spoken.extend(vec![0.0; 960]);
        }
        assert!(has_speech_level(&spoken));
    }
}
