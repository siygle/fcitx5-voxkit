//! Offline transcription: Silero (when installed) then one transcribe-cpp run.
//!
//! Streaming partials are intentionally not implemented. The authoritative
//! result is the offline transcript after push-to-talk ends, which is also
//! what Hex falls back to on CPU.
//!
//! Backend selection (`VOXKIT_BACKEND=auto|cpu|gpu`, default `auto`):
//! - Under `auto`, tries healthy GPUs (discrete before integrated), warming on
//!   1.5 s of silence. If an integrated GPU takes > 300 ms on the warm run,
//!   times an 8 s run against CPU (Hex PR #3504) and remembers slow or hung
//!   GPUs in `gpu-failures.json` (Hex PR #3542).
//! - Falls back transparently to CPU if a GPU fails at load or runtime.

use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{anyhow, Context};
use transcribe_cpp::{
    init_backends_with, Backend, BackendMask, CancelToken, Device, DeviceType, Feature, Model,
    ModelOptions, RunExtension, RunOptions, Session, SessionOptions, TimestampKind, VadOptions,
    VadSession, WhisperRunOptions,
};

use crate::audio::{prepare_16k, TARGET_RATE};
use crate::convert::maybe_convert;
use crate::gpu_health;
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

/// 1.5 s of silence for GPU warm-up timing (Hex PR #3504).
const PREWARM_SAMPLES: usize = 24_000;
/// Warm-up threshold above which an integrated GPU is compared against CPU.
const SLOW_WARM_MS: u128 = 300;
/// 8 s of silence: what Auto times an integrated GPU and CPU on before marking
/// the GPU slow (Hex PR #3504).
const COMPARE_SAMPLES: usize = 8 * TARGET_RATE as usize;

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

/// OpenCC conversion, then Chinese or English formatting for dictation.
pub fn finish_text(raw: &str, language: &str, convert: &str, cjk_spacing: bool) -> String {
    finish_text_with_terms(raw, language, convert, cjk_spacing, &[])
}

/// Like [`finish_text`], passing active vocabulary terms so English casing
/// normalization preserves capitalized user terms (Hex PR #3221).
pub fn finish_text_with_terms(
    raw: &str,
    language: &str,
    convert: &str,
    cjk_spacing: bool,
    terms: &[String],
) -> String {
    let converted = maybe_convert(raw, convert);
    if is_chinese(language) {
        crate::cjk::format(&converted, cjk_spacing)
    } else if crate::english_casing::is_english(language) {
        crate::english_casing::apply(&converted, language, terms)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendPolicy {
    Auto,
    Cpu,
    Gpu,
}

fn backend_policy() -> BackendPolicy {
    match std::env::var("VOXKIT_BACKEND")
        .ok()
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("cpu") => BackendPolicy::Cpu,
        Some("gpu" | "metal" | "vulkan" | "cuda" | "rocm") => BackendPolicy::Gpu,
        _ => BackendPolicy::Auto,
    }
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
    /// The GPU device backing this session, or `None` on CPU.
    gpu: Option<Device>,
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

enum SpeechGate {
    /// Silero found speech (or Silero is not installed and the level gate passed).
    Speech(Vec<f32>),
    /// Silero ran and heard no speech, yet a frame rose above the noise floor
    /// (e.g. a soft final word). Decode without Qwen terms and drop silence
    /// hallucination phrases (Hex PRs #3185, #3575).
    UnheardWithLevel(Vec<f32>),
    /// Confirmed speechless: skip decoding.
    None,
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
                Piece::Text(raw) => Outcome::Text(finish_text_with_terms(
                    &raw,
                    language,
                    convert,
                    default_cjk_spacing(),
                    terms,
                )),
                Piece::NoSpeech => Outcome::NoSpeech,
                Piece::Cancelled => Outcome::Cancelled,
            },
        )
    }

    /// One run over 16 kHz audio: level gate, Silero trim, the model, then
    /// vocabulary echoes and silence phrases dropped. The text is not converted
    /// or formatted, so pieces of one dictation can be joined first.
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
        let (speech, unheard) = match self.speech_gate(pcm)? {
            SpeechGate::Speech(s) => (s, false),
            SpeechGate::UnheardWithLevel(s) => (s, true),
            SpeechGate::None => return Ok(Piece::NoSpeech),
        };
        if cancel.is_cancelled() {
            return Ok(Piece::Cancelled);
        }
        // Hex #3185: never run Qwen3-ASR with a vocabulary term prompt when the
        // speech detector heard no speech (or without VAD, only steady noise),
        // because Qwen echoes its term list on silence/room tone/clicks.
        let asr_is_qwen = self.asr.as_ref().is_some_and(|a| a.qwen);
        let skip_qwen_terms = asr_is_qwen
            && (unheard || (self.vad.is_none() && !crate::pause::has_speech_level(&speech)));
        if skip_qwen_terms && unheard {
            return Ok(Piece::NoSpeech);
        }

        let terms = sanitize_terms(terms);
        let vocab = {
            let asr = self.asr.as_ref().context("ASR model was not loaded")?;
            let budget = crate::vocab::prompt_budget(asr.prompt_chars);
            if skip_qwen_terms {
                Vocab::None
            } else if asr.qwen && asr.vocabulary {
                Vocab::Terms(terms_for(&terms, MAX_QWEN_TERMS, budget))
            } else {
                Vocab::Prompt(prompt_for(&terms, budget))
            }
        };

        let text = match self.run_with_gpu_fallback(model_id, &speech, language, &vocab, cancel) {
            Ok(Some(text)) => text,
            Ok(None) => return Ok(Piece::Cancelled),
            Err(err) => return Err(err),
        };
        let text = crate::echo::drop_silence_phrase(unheard, text);
        let text = crate::echo::drop_echo(text.trim(), &vocab.terms());
        let text = text.trim().to_string();
        if text.is_empty() {
            return Ok(Piece::NoSpeech);
        }
        Ok(Piece::Text(text))
    }

    fn run_with_gpu_fallback(
        &mut self,
        model_id: &str,
        speech: &[f32],
        language: &str,
        vocab: &Vocab,
        cancel: &CancelToken,
    ) -> anyhow::Result<Option<String>> {
        let asr = self.asr.as_mut().context("ASR model was not loaded")?;
        asr.session.set_cancel_token(cancel);
        let first = run(asr, speech, language, vocab);
        match first {
            Ok(text) => Ok(Some(text)),
            Err(transcribe_cpp::Error::Aborted { .. }) => Ok(None),
            Err(transcribe_cpp::Error::InvalidArgument(message)) if !vocab.is_empty() => {
                eprintln!("voxkit: vocabulary rejected ({message}); retrying without it");
                match run(asr, speech, language, &Vocab::None) {
                    Ok(text) => Ok(Some(text)),
                    Err(transcribe_cpp::Error::Aborted { .. }) => Ok(None),
                    Err(err) => Err(anyhow!(err.to_string())),
                }
            }
            Err(err) if asr.gpu.is_some() && gpu_health::is_device_error(&err) => {
                let device = asr.gpu.clone().unwrap();
                let reason = err.to_string();
                if !gpu_health::is_out_of_memory(&err) {
                    gpu_health::record(&self.store, &device, &reason);
                } else {
                    eprintln!("voxkit: GPU out of memory ({reason}); falling back to CPU");
                }
                let spec = models::get(model_id)
                    .filter(|spec| spec.kind == Kind::Asr)
                    .ok_or_else(|| anyhow!("unknown ASR model '{model_id}'"))?;
                let path = models::require_file(&self.store, spec.id)?;
                let cpu_asr = load_asr_on(spec.id, spec.prompt_chars, &path, Backend::Cpu, None)?;
                self.asr = Some(cpu_asr);
                let asr = self.asr.as_mut().unwrap();
                asr.session.set_cancel_token(cancel);
                match run(asr, speech, language, vocab) {
                    Ok(text) => Ok(Some(text)),
                    Err(transcribe_cpp::Error::Aborted { .. }) => Ok(None),
                    Err(err2) => Err(anyhow!(err2.to_string())),
                }
            }
            Err(err) => Err(anyhow!(err.to_string())),
        }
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
            let loaded = load_asr(&self.store, spec.id, spec.prompt_chars, &path)?;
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

    fn speech_gate(&mut self, pcm: &[f32]) -> anyhow::Result<SpeechGate> {
        let Some(vad) = self.vad.as_mut() else {
            return Ok(SpeechGate::Speech(pcm.to_vec()));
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
        // Keep 250 ms padding around Silero speech spans so unvoiced initial
        // consonants (aspirated stops/sibilants) and soft word tails are not
        // clipped.
        if let Some((start, end)) = vad::span_bounds(pcm.len(), &spans, TARGET_RATE as usize / 4) {
            return Ok(SpeechGate::Speech(pcm[start..end].to_vec()));
        }
        // Hex #3575: Silero alone can miss a very short/soft trailing word.
        // If frames still rise above the piece's floor (excluding steady room
        // hiss, #3456), let non-Qwen pieces decode with silence-phrase filtering.
        if crate::pause::has_speech_level(pcm) {
            Ok(SpeechGate::UnheardWithLevel(pcm.to_vec()))
        } else {
            Ok(SpeechGate::None)
        }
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

fn load_asr(store: &Path, id: &str, prompt_chars: usize, path: &Path) -> anyhow::Result<Asr> {
    let policy = backend_policy();
    if policy == BackendPolicy::Cpu {
        return load_asr_on(id, prompt_chars, path, Backend::Cpu, None);
    }
    let gpus = gpu_health::gpus();
    for device in gpus {
        if policy == BackendPolicy::Auto && gpu_health::failed(store, &device) {
            continue;
        }
        let Some(backend) = gpu_health::backend(&device) else {
            continue;
        };
        match load_asr_on(id, prompt_chars, path, backend, Some(device.clone())) {
            Ok(mut gpu_asr) => {
                let warm_ms = match time_silence(&mut gpu_asr, PREWARM_SAMPLES) {
                    Ok(ms) => ms,
                    Err(err) => {
                        let reason = err.to_string();
                        if !gpu_health::is_out_of_memory(&err) {
                            gpu_health::record(store, &device, &reason);
                        }
                        continue;
                    }
                };
                eprintln!(
                    "voxkit: {id} on {} ({}) warm 1.5 s in {warm_ms} ms",
                    device.description, device.kind
                );
                // Hex PR #3504: if an integrated GPU takes > 300 ms on 1.5 s,
                // time an 8 s run against CPU so a fast GPU isn't marked slow
                // by fixed per-run overhead.
                if policy == BackendPolicy::Auto
                    && device.device_type == DeviceType::Igpu
                    && warm_ms > SLOW_WARM_MS
                {
                    if let Ok(mut cpu_asr) = load_asr_on(id, prompt_chars, path, Backend::Cpu, None)
                    {
                        let _ = time_silence(&mut cpu_asr, PREWARM_SAMPLES);
                        if let (Ok(gpu_8s), Ok(cpu_8s)) = (
                            time_silence(&mut gpu_asr, COMPARE_SAMPLES),
                            time_silence(&mut cpu_asr, COMPARE_SAMPLES),
                        ) {
                            eprintln!(
                                "voxkit: 8 s benchmark: GPU {gpu_8s} ms vs CPU {cpu_8s} ms"
                            );
                            if cpu_8s < gpu_8s {
                                gpu_health::record_slow(
                                    store,
                                    &device,
                                    &format!(
                                        "a warm 8 s run took {gpu_8s} ms on GPU and {cpu_8s} ms on CPU"
                                    ),
                                );
                                return Ok(cpu_asr);
                            }
                        }
                    }
                }
                return Ok(gpu_asr);
            }
            Err(err) => {
                eprintln!(
                    "voxkit: GPU load on {} failed ({err:#}); trying next backend",
                    device.description
                );
            }
        }
    }
    load_asr_on(id, prompt_chars, path, Backend::Cpu, None)
}

fn time_silence(asr: &mut Asr, samples: usize) -> Result<u128, transcribe_cpp::Error> {
    let silence = vec![0.0f32; samples];
    let started = Instant::now();
    let _ = run(asr, &silence, "zh", &Vocab::None)?;
    Ok(started.elapsed().as_millis())
}

fn load_asr_on(
    id: &str,
    prompt_chars: usize,
    path: &Path,
    backend: Backend,
    device: Option<Device>,
) -> anyhow::Result<Asr> {
    let options = ModelOptions {
        backend,
        device: device.clone(),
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
    Ok(Asr {
        session,
        context_prompt,
        vocabulary,
        qwen: arch == "qwen3_asr",
        whisper: arch.contains("whisper"),
        id: id.to_string(),
        prompt_chars,
        timestamps,
        gpu: device,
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
    Prompt(String),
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
            let mask = match backend_policy() {
                BackendPolicy::Cpu => BackendMask::CPU,
                BackendPolicy::Auto | BackendPolicy::Gpu => BackendMask::ALL,
            };
            init_backends_with(None::<&Path>, mask).map_err(|err| err.to_string())
        })
        .clone()
        .map_err(|err| anyhow!(err))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finish_text_recases_english_and_keeps_active_terms() {
        let terms = vec!["Because".to_string(), "VoxKit".to_string()];
        assert_eq!(
            finish_text_with_terms(
                "Hello world. it works And i'm using VoxKit Because today.",
                "en",
                "none",
                true,
                &terms
            ),
            "Hello world. It works and I'm using VoxKit Because today."
        );
        // Chinese path keeps CJK spacing/punctuation and does not run English recasing.
        assert_eq!(
            finish_text_with_terms("你好VoxKit,世界", "zh", "none", true, &terms),
            "你好 VoxKit，世界"
        );
    }
}
