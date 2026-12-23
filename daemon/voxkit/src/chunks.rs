//! Pause chunks for long dictations, after Hex PR #3077: while the key is
//! held, audio up to each natural pause (see `pause`) is transcribed in the
//! background, so releasing the key only waits for the last piece.
//!
//! A dictation under 10 s never seals a chunk and takes the old whole-clip
//! path unchanged. Any chunk error, a cancel, or a model switch drops the
//! chunks and the dictation is transcribed whole, as before.
//!
//! Chunks are cut from the same 16 kHz samples the final whole-clip resample
//! would produce (same interpolation, only for samples whose right neighbour
//! has arrived), so the tail starts exactly where the last chunk ended.
//! `VOXKIT_PAUSE_CHUNKS=0` turns this off.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use transcribe_cpp::CancelToken;

use crate::audio::{sinc_input_radius, sinc_sample_at, DcBlocker, TARGET_RATE};
use crate::engine::{Piece, Transcriber};
use crate::pause::PauseSegmenter;

const TICK: Duration = Duration::from_millis(200);

pub fn enabled() -> bool {
    !matches!(
        std::env::var("VOXKIT_PAUSE_CHUNKS")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

/// What the chunks covered: raw (unconverted) texts of `0..sealed_end`.
pub struct Chunked {
    pub pieces: Vec<String>,
    pub sealed_end: usize,
}

struct State {
    pieces: Vec<String>,
    sealed_end: usize,
    /// A chunk failed or was cancelled: fall back to the whole clip.
    broken: bool,
}

pub struct Chunker {
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<State>>,
    thread: Option<JoinHandle<()>>,
}

pub struct Request {
    pub model: String,
    pub language: String,
    pub terms: Vec<String>,
    pub token: CancelToken,
}

impl Chunker {
    pub fn spawn(
        samples: Arc<Mutex<Vec<f32>>>,
        rate: u32,
        engine: Arc<Mutex<Transcriber>>,
        request: Request,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(State {
            pieces: Vec::new(),
            sealed_end: 0,
            broken: false,
        }));
        let thread = {
            let stop = Arc::clone(&stop);
            let state = Arc::clone(&state);
            thread::spawn(move || run(samples, rate, engine, request, stop, state))
        };
        Chunker {
            stop,
            state,
            thread: Some(thread),
        }
    }

    /// Stops sealing chunks and waits for one in flight. `None` when nothing
    /// was sealed or a chunk failed (the caller transcribes the whole clip).
    /// Must run before the capture's samples are taken.
    pub fn finish(mut self) -> Option<Chunked> {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.broken || state.sealed_end == 0 {
            return None;
        }
        Some(Chunked {
            pieces: state.pieces.clone(),
            sealed_end: state.sealed_end,
        })
    }
}

impl Drop for Chunker {
    fn drop(&mut self) {
        // Cancelled or replaced: let a chunk in flight finish on its own.
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn run(
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
    engine: Arc<Mutex<Transcriber>>,
    request: Request,
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<State>>,
) {
    let mut segmenter = PauseSegmenter::new();
    let mut dc = DcBlocker::default();
    let mut pcm: Vec<f32> = Vec::new();
    let mut sealed = 0usize;
    while !stop.load(Ordering::SeqCst) {
        thread::sleep(TICK);
        if stop.load(Ordering::SeqCst) || request.token.is_cancelled() {
            break;
        }
        let before = pcm.len();
        {
            let guard = samples.lock().unwrap_or_else(|e| e.into_inner());
            resample_more(&guard, rate, &mut dc, &mut pcm);
        }
        let Some(cut) = segmenter.push(&pcm[before..]) else {
            continue;
        };
        if cut <= sealed || cut > pcm.len() {
            continue;
        }
        // Trim excess leading/trailing quiet frames (Hex #3392, #3404) while
        // keeping `sealed_end` in original clip coordinates so the tail starts
        // cleanly at the pause midpoint.
        let slice = crate::pause::trim_trailing_silence(crate::pause::trim_leading_silence(
            pcm[sealed..cut].to_vec(),
        ));
        let piece = {
            let mut engine = engine.lock().unwrap_or_else(|e| e.into_inner());
            engine.transcribe_piece(
                &slice,
                &request.model,
                &request.language,
                &request.terms,
                &request.token,
            )
        };
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        match piece {
            Ok(Piece::Text(text)) => state.pieces.push(text),
            Ok(Piece::NoSpeech) => {}
            Ok(Piece::Cancelled) => {
                state.broken = true;
                break;
            }
            Err(err) => {
                eprintln!("voxkit: pause chunk failed ({err:#}); will transcribe whole");
                state.broken = true;
                break;
            }
        }
        sealed = cut;
        state.sealed_end = cut;
    }
}

/// Appends to `out` the 16 kHz samples of `input` (device rate `rate`) that
/// `audio::prepare_16k` produces at the same indices, for every index whose
/// full anti-aliasing kernel window has arrived.
fn resample_more(input: &[f32], rate: u32, dc: &mut DcBlocker, out: &mut Vec<f32>) {
    if input.is_empty() || rate == 0 {
        return;
    }
    let to = TARGET_RATE;
    if rate == to {
        let end = input.len().saturating_sub(1);
        if out.len() < end {
            for &s in &input[out.len()..end] {
                out.push(dc.process(s));
            }
        }
        return;
    }
    let radius = sinc_input_radius(rate, to);
    let last = input.len() - 1;
    loop {
        let index = out.len();
        let position = index as f64 * rate as f64 / to as f64;
        if position.ceil() as usize + radius > last {
            break;
        }
        let sample = sinc_sample_at(input, position, rate, to);
        out.push(dc.process(sample));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::prepare_16k;

    #[test]
    fn incremental_resample_matches_the_final_one() {
        for rate in [48_000u32, 44_100, 16_000, 8_000] {
            let input: Vec<f32> = (0..rate as usize)
                .map(|i| ((i as f32) * 0.013).sin() * 1.2)
                .collect();
            let whole = prepare_16k(&input, rate);
            let mut dc = DcBlocker::default();
            let mut out = Vec::new();
            for end in (1_000..=input.len()).step_by(1_000).chain([input.len()]) {
                resample_more(&input[..end], rate, &mut dc, &mut out);
            }
            assert!(!out.is_empty(), "{rate}");
            assert!(out.len() <= whole.len(), "{rate}");
            for (i, (&a, &b)) in whole[..out.len()].iter().zip(&out).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "{rate} Hz prefix differs at {i}: whole={a} inc={b}"
                );
            }
        }
    }
}
