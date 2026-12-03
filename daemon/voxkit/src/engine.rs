//! Offline transcription: Silero (when installed) then one transcribe-cpp run.
//!
//! Streaming partials are intentionally not implemented. The authoritative
//! result is the offline transcript after push-to-talk ends, which is also
//! what Hex falls back to on CPU.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, Context};
use transcribe_cpp::{
    init_backends_with, Backend, BackendMask, CancelToken, Feature, Model, ModelOptions,
    RunExtension, RunOptions, Session, SessionOptions, TimestampKind, VadOptions, VadSession,
    WhisperRunOptions,
};

use crate::audio::{prepare_16k, TARGET_RATE};
use crate::convert::maybe_convert;
use crate::models::{self, Kind};
use crate::vad::{self, passes_level_gate};
use crate::vocab::{prompt_for, sanitize_terms, terms_for};

pub enum Outcome {
    Text(String),
    NoSpeech,
    Cancelled,
}

/// Most vocabulary terms one Qwen3-ASR run reads through its structured
/// vocabulary slot (Hex `MAX_QWEN_TERMS`, PR #3137).
pub const MAX_QWEN_TERMS: usize = 24;

/// What a run of one piece of audio produced, before Chinese conversion and
/// formatting (`finish_text`).
pub enum Piece {
    Text(String),
    NoSpeech,
    Cancelled,
}

/// Chinese-English spacing for dictation output (Hex's "Space between
/// Chinese and English", on by default). `VOXKIT_CJK_SPACING=0` turns it off.
pub fn default_cjk_spacing() -> bool {
    !matches!(
        std::env::var("VOXKIT_CJK_SPACING")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

/// OpenCC conversion, then Chinese formatting for Chinese dictation.
pub fn finish_text(raw: &str, language: &str, convert: &str, cjk_spacing: bool) -> String {
    let converted = maybe_convert(raw, convert);
    if is_chinese(language) {
        crate::cjk::format(&converted, cjk_spacing)
    } else {
        converted
    }
}

fn is_chinese(language: &str) -> bool {
    let primary = language.trim().split(['-', '_']).next().unwrap_or("");
    primary.is_empty()
        || primary.eq_ignore_ascii_case("zh")
        || primary.eq_ignore_ascii_case("yue")
        || primary.eq_ignore_ascii_case("auto")
}

struct Asr {
    session: Session,
    id: String,
    prompt_chars: usize,
    timestamps: TimestampKind,
    context_prompt: bool,
    whisper: bool,
    vocabulary: bool,
    /// `qwen3_asr`: takes the vocabulary as a term list and is not forced
    /// to Chinese (see `language_hint`).
    qwen: bool,
}

struct Vad {
    session: VadSession,
}

pub struct Transcriber {
    store: std::path::PathBuf,
    asr: Option<Asr>,
    vad: Option<Vad>,
    warned_energy_only: bool,
}

impl Transcriber {
    pub fn new(store: impl Into<std::path::PathBuf>) -> Self {
        Transcriber {
            store: store.into(),
            asr: None,
            vad: None,
            warned_energy_only: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transcribe(
        &mut self,
        pcm_any_rate: &[f32],
        sample_rate: u32,
        model_id: &str,
        language: &str,
        terms: &[String],
        convert: &str,
        cancel: &CancelToken,
    ) -> anyhow::Result<Outcome> {
        let pcm = prepare_16k(pcm_any_rate, sample_rate);
        Ok(
            match self.transcribe_piece(&pcm, model_id, language, terms, cancel)? {
                Piece::Text(raw) => {
                    Outcome::Text(finish_text(&raw, language, convert, default_cjk_spacing()))
                }
                Piece::NoSpeech => Outcome::NoSpeech,
                Piece::Cancelled => Outcome::Cancelled,
            },
        )
    }

    /// One run over 16 kHz audio: level gate, Silero trim, the model, then
    /// vocabulary echoes dropped. The text is not converted or formatted, so
    /// pieces of one dictation can be joined first.
    pub fn transcribe_piece(
        &mut self,
        pcm: &[f32],
        model_id: &str,
        language: &str,
        terms: &[String],
        cancel: &CancelToken,
    ) -> anyhow::Result<Piece> {
        if pcm.is_empty() || !passes_level_gate(pcm, TARGET_RATE) {
            return Ok(Piece::NoSpeech);
        }
        if cancel.is_cancelled() {
            return Ok(Piece::Cancelled);
        }
        self.ensure(model_id)?;
        let speech = self.speech_slice(pcm)?;
        let Some(speech) = speech else {
            return Ok(Piece::NoSpeech);
        };
        if cancel.is_cancelled() {
            return Ok(Piece::Cancelled);
        }
        let asr = self.asr.as_mut().context("ASR model was not loaded")?;
        asr.session.set_cancel_token(cancel);
        let terms = sanitize_terms(terms);
        let budget = crate::vocab::prompt_budget(asr.prompt_chars);
        let vocab = if asr.qwen && asr.vocabulary {
            Vocab::Terms(terms_for(&terms, MAX_QWEN_TERMS, budget))
        } else {
            Vocab::Prompt(prompt_for(&terms, budget))
        };
        let text = match run(asr, &speech, language, &vocab) {
            Err(transcribe_cpp::Error::Aborted { .. }) => return Ok(Piece::Cancelled),
            Err(transcribe_cpp::Error::InvalidArgument(message)) if !vocab.is_empty() => {
                eprintln!("voxkit: vocabulary rejected ({message}); retrying without it");
                match run(asr, &speech, language, &Vocab::None) {
                    Ok(text) => text,
                    Err(transcribe_cpp::Error::Aborted { .. }) => return Ok(Piece::Cancelled),
                    Err(err) => return Err(anyhow!(err.to_string())),
                }
            }
            Err(err) => return Err(anyhow!(err.to_string())),
            Ok(text) => text,
        };
        let text = crate::echo::drop_echo(text.trim(), &vocab.terms());
        let text = text.trim().to_string();
        if text.is_empty() {
            return Ok(Piece::NoSpeech);
        }
        Ok(Piece::Text(text))
    }

    /// Load the model and run it once on silence-free noise, so the first
    /// real dictation does not pay for allocation and kernel warm-up.
    pub fn prewarm(&mut self, model_id: &str) -> anyhow::Result<()> {
        self.ensure(model_id)?;
        if let Some(asr) = self.asr.as_mut() {
            // 1 s of low noise; the transcript is discarded.
            let pcm: Vec<f32> = (0..TARGET_RATE as usize)
                .map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.01)
                .collect();
            let _ = run(asr, &pcm, "zh", &Vocab::None);
        }
        Ok(())
    }

    /// Load the model (and Silero) without running it. Called when the
    /// push-to-talk key goes down, so loading overlaps the recording.
    pub fn preload(&mut self, model_id: &str) -> anyhow::Result<()> {
        self.ensure(model_id)
    }

    pub fn loaded_model(&self) -> Option<&str> {
        self.asr.as_ref().map(|asr| asr.id.as_str())
    }

    fn ensure(&mut self, model_id: &str) -> anyhow::Result<()> {
        ensure_runtime()?;
        if self.asr.as_ref().map(|asr| asr.id.as_str()) != Some(model_id) {
            let spec = models::get(model_id)
                .filter(|spec| spec.kind == Kind::Asr)
                .ok_or_else(|| anyhow!("unknown ASR model '{model_id}'"))?;
            let path = models::require_file(&self.store, spec.id)?;
            eprintln!("voxkit: loading {model_id}");
            let loaded = load_asr(spec.id, spec.prompt_chars, &path)?;
            self.asr = Some(loaded);
        }
        if self.vad.is_none() {
            match models::get("silero-vad") {
                Some(spec) if models::locate(&self.store, spec).is_some() => {
                    let path = models::require_file(&self.store, "silero-vad")?;
                    match load_vad(&path) {
                        Ok(vad) => self.vad = Some(vad),
                        Err(err) => {
                            eprintln!(
                                "voxkit: Silero VAD failed to load ({err}); using the energy gate"
                            );
                            self.warned_energy_only = true;
                        }
                    }
                }
                _ if !self.warned_energy_only => {
                    eprintln!("voxkit: Silero VAD is not installed; using the -50 dBFS gate only");
                    self.warned_energy_only = true;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn speech_slice(&mut self, pcm: &[f32]) -> anyhow::Result<Option<Vec<f32>>> {
        let Some(vad) = self.vad.as_mut() else {
            return Ok(Some(pcm.to_vec()));
        };
        let mut options = VadOptions::default();
        options.threshold = 0.4;
        options.min_speech_ms = 160;
        let result = vad
            .session
            .run(pcm, &options)
            .map_err(|err| anyhow!(err.to_string()))?;
        let spans: Vec<(i64, i64)> = result
            .segments
            .iter()
            .map(|segment| (segment.start_sample, segment.end_sample))
            .collect();
        let Some((start, end)) = vad::span_bounds(pcm.len(), &spans, TARGET_RATE as usize / 10)
        else {
            return Ok(None);
        };
        Ok(Some(pcm[start..end].to_vec()))
    }
}

impl crate::lifecycle::Unload for Transcriber {
    fn loaded(&self) -> bool {
        self.asr.is_some() || self.vad.is_some()
    }
    fn unload(&mut self) {
        self.asr = None;
        self.vad = None;
    }
}

fn load_asr(id: &str, prompt_chars: usize, path: &Path) -> anyhow::Result<Asr> {
    let options = ModelOptions {
        backend: Backend::Cpu,
        ..ModelOptions::default()
    };
    let threads = asr_threads();
    let model = Model::load_with(path, &options).map_err(|err| anyhow!(err.to_string()))?;
    let session = model
        .session_with(&SessionOptions {
            n_threads: threads,
            ..SessionOptions::default()
        })
        .map_err(|err| anyhow!(err.to_string()))?;
    let arch = model.arch().to_ascii_lowercase();
    let timestamps = model
        .capabilities()
        .map(|caps| caps.max_timestamp_kind)
        .unwrap_or(TimestampKind::None);
    let context_prompt = model.supports(Feature::ContextPrompt);
    let vocabulary = model.supports(Feature::Vocabulary);
    // `session` keeps the native model alive after `model` is dropped.
    Ok(Asr {
        session,
        context_prompt,
        vocabulary,
        qwen: arch == "qwen3_asr",
        whisper: arch.contains("whisper"),
        id: id.to_string(),
        prompt_chars,
        timestamps,
    })
}

/// ASR worker threads. ggml scales well past 4 on hybrid CPUs: on a 2P+8E
/// Core Ultra 5 135U a 5 s clip took 1200 ms at 4, 760 ms at 8, 700-1450 ms
/// (noisy) at 10-12. Default: available cores minus a couple for the
/// desktop, capped at 8. Override with VOXKIT_THREADS.
pub fn asr_threads() -> i32 {
    if let Some(n) = std::env::var("VOXKIT_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|n| *n > 0)
    {
        return n;
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(2);
    (cores - 2).clamp(1, 8)
}

fn load_vad(path: &Path) -> anyhow::Result<Vad> {
    let options = ModelOptions {
        backend: Backend::Cpu,
        ..ModelOptions::default()
    };
    let model = Model::load_with(path, &options).map_err(|err| anyhow!(err.to_string()))?;
    let session = model
        .vad_session()
        .map_err(|err| anyhow!(err.to_string()))?;
    Ok(Vad { session })
}

/// What one run reads besides the audio.
enum Vocab {
    /// A comma-separated context prompt (Whisper, other prompt models).
    Prompt(String),
    /// Qwen3-ASR's structured vocabulary list (space-joined by
    /// transcribe.cpp), not a comma prompt the model can echo as one line.
    Terms(Vec<String>),
    None,
}

impl Vocab {
    fn is_empty(&self) -> bool {
        match self {
            Vocab::Prompt(p) => p.is_empty(),
            Vocab::Terms(t) => t.is_empty(),
            Vocab::None => true,
        }
    }

    /// The terms the model was given, for the echo filter.
    fn terms(&self) -> Vec<String> {
        match self {
            Vocab::Prompt(p) => crate::echo::prompt_terms(p),
            Vocab::Terms(t) => t.clone(),
            Vocab::None => Vec::new(),
        }
    }
}

/// The language hint a run passes. Chinese is not forced on Qwen3-ASR: with
/// `language Chinese` it writes English words inside Mandarin as Hanzi; left
/// to detect, it keeps them in Latin script (Hex PR #3137).
fn language_hint(asr: &Asr, language: &str) -> Option<String> {
    let language = language.trim();
    if language.is_empty() || language.eq_ignore_ascii_case("auto") {
        return None;
    }
    if asr.qwen && language.eq_ignore_ascii_case("zh") {
        return None;
    }
    Some(language.to_string())
}

fn run(
    asr: &mut Asr,
    pcm: &[f32],
    language: &str,
    vocab: &Vocab,
) -> Result<String, transcribe_cpp::Error> {
    let mut options = RunOptions {
        language: language_hint(asr, language),
        timestamps: asr.timestamps,
        ..RunOptions::default()
    };
    apply_vocab(&mut options, asr, vocab);
    match asr.session.run(pcm, &options) {
        Ok(transcript) => Ok(transcript.text),
        Err(transcribe_cpp::Error::Unsupported(message))
            if options.language.is_some() && message.to_ascii_lowercase().contains("language") =>
        {
            options.language = None;
            asr.session
                .run(pcm, &options)
                .map(|transcript| transcript.text)
        }
        Err(transcribe_cpp::Error::OutputTruncated { partial, .. })
        | Err(transcribe_cpp::Error::OutputRepetition { partial, .. }) => Ok(partial
            .map(|transcript| transcript.text)
            .unwrap_or_default()),
        Err(err) => Err(err),
    }
}

fn apply_vocab(options: &mut RunOptions, asr: &Asr, vocab: &Vocab) {
    match vocab {
        Vocab::None => {}
        Vocab::Terms(terms) if !terms.is_empty() => {
            options.vocabulary = terms.clone();
        }
        Vocab::Terms(_) => {}
        Vocab::Prompt(prompt) if prompt.is_empty() => {}
        Vocab::Prompt(prompt) => {
            if asr.context_prompt {
                options.prompt = Some(prompt.clone());
            } else if asr.whisper {
                options.family = Some(RunExtension::Whisper(WhisperRunOptions {
                    initial_prompt: Some(prompt.clone()),
                    ..WhisperRunOptions::default()
                }));
            } else if asr.vocabulary {
                options.vocabulary = crate::echo::prompt_terms(prompt);
            }
        }
    }
}

fn ensure_runtime() -> anyhow::Result<()> {
    static READY: OnceLock<Result<(), String>> = OnceLock::new();
    READY
        .get_or_init(|| {
            transcribe_cpp::disable_logging();
            init_backends_with(None::<&Path>, BackendMask::CPU).map_err(|err| err.to_string())
        })
        .clone()
        .map_err(|err| anyhow!(err))
}
