//! Microphone capture and WAV loading.
//!
//! cpal's callback only downmixes to mono and appends. Resampling to 16 kHz is
//! a linear interpolator, which is good enough for this proof of concept and
//! keeps the dependency list small (Hex uses rubato). The capture stream is
//! `!Send`; keep it on the thread that created it.
//!
//! Includes Hex ports:
//! - #3522: Bluetooth headset warm-up (`FirstAudio`) waits for the first chunk
//!   above -70 dBFS (capped at 2.5 s) before signalling ready, avoiding dropped
//!   opening words while HFP switches profiles.
//! - #3282: Streams are always closed immediately on finish/drop so Bluetooth
//!   headsets never stay locked in low-quality mono call audio.
//! - #3567: Linux PipeWire/PulseAudio source pinning via `VOXKIT_INPUT_DEVICE`
//!   (moves the ALSA default stream via `pactl`) and deduplicated busy-device
//!   warnings.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

pub const TARGET_RATE: u32 = 16_000;
pub const MAX_CAPTURE_SECS: u32 = 60;

/// RMS level below which a Bluetooth chunk still counts as profile-switch
/// silence (measured near -86 dBFS, Hex #3522).
const BLUETOOTH_SILENCE_DBFS: f32 = -70.0;
/// Maximum time a Bluetooth microphone waits for real audio before ready.
pub const BLUETOOTH_SETTLE_CAP: Duration = Duration::from_millis(2_500);

/// Deduplicates repeated device open/format failures so a busy saved
/// microphone warns once instead of spamming logs (Hex #3567).
pub struct RepeatWarning(Mutex<Option<(String, String)>>);

impl RepeatWarning {
    pub const fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub fn first(&self, device: &str, error: &str) -> bool {
        let mut last = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let key = (device.to_owned(), error.to_owned());
        if last.as_ref() == Some(&key) {
            return false;
        }
        *last = Some(key);
        true
    }

    pub fn clear(&self, device: &str) {
        let mut last = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if last.as_ref().is_some_and(|(warned, _)| warned == device) {
            *last = None;
        }
    }
}

static FORMAT_WARNING: RepeatWarning = RepeatWarning::new();

/// Tracks waiting for a reopened capture stream's first real audio (Hex #3522).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FirstAudio {
    awaiting: bool,
    bluetooth_since: Option<Instant>,
}

impl FirstAudio {
    pub fn start(bluetooth: bool, now: Instant) -> Self {
        Self {
            awaiting: true,
            bluetooth_since: bluetooth.then_some(now),
        }
    }

    /// Returns true once the stream has delivered usable audio (for Bluetooth,
    /// RMS >= -70 dBFS or `BLUETOOTH_SETTLE_CAP` elapsed).
    pub fn ready(&mut self, samples: &[f32], now: Instant) -> bool {
        if !self.awaiting {
            return true;
        }
        if samples.is_empty() {
            if let Some(since) = self.bluetooth_since {
                if now.duration_since(since) >= BLUETOOTH_SETTLE_CAP {
                    self.awaiting = false;
                    return true;
                }
            }
            return false;
        }
        if let Some(since) = self.bluetooth_since {
            if now.duration_since(since) < BLUETOOTH_SETTLE_CAP
                && chunk_rms_dbfs(samples) < BLUETOOTH_SILENCE_DBFS
            {
                return false;
            }
        }
        self.awaiting = false;
        true
    }
}

fn chunk_rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mean = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    10.0 * mean.max(f32::MIN_POSITIVE).log10()
}

/// Heuristic Bluetooth headset detection by input device name.
pub fn is_bluetooth_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "airpods",
        "bluetooth",
        "bluez",
        "hands-free",
        "handsfree",
        "hfp",
        "hsp",
        "beats",
        "galaxy buds",
        "pixel buds",
        "wh-1000",
        "wf-1000",
        "bose qc",
        "quietcomfort",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

pub struct MicCapture {
    stream: Option<Stream>,
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
    bluetooth: bool,
    errored: Arc<AtomicBool>,
}

/// Number of attempts to open and start CoreAudio/ALSA capture when a device
/// is transiently busy (e.g. another dictation app releasing or switching
/// sample rates).
const OPEN_ATTEMPTS: usize = 3;
const OPEN_RETRY_DELAY: Duration = Duration::from_millis(80);

impl MicCapture {
    pub fn start() -> anyhow::Result<Self> {
        // Benchmarks/tests: replay a WAV instead of opening the microphone,
        // so the full daemon path can be timed without speaking.
        if let Some(path) = std::env::var_os("VOXKIT_TEST_WAV").filter(|p| !p.is_empty()) {
            let pcm = load_wav_16k(std::path::Path::new(&path))?;
            if std::env::var("VOXKIT_TEST_WAV_REALTIME").is_ok_and(|v| v == "1") {
                let samples = Arc::new(Mutex::new(Vec::with_capacity(pcm.len())));
                let feed = Arc::clone(&samples);
                std::thread::spawn(move || {
                    for block in pcm.chunks(TARGET_RATE as usize / 50) {
                        std::thread::sleep(Duration::from_millis(20));
                        lock(&feed).extend_from_slice(block);
                    }
                });
                return Ok(MicCapture {
                    stream: None,
                    samples,
                    rate: TARGET_RATE,
                    bluetooth: false,
                    errored: Arc::new(AtomicBool::new(false)),
                });
            }
            return Ok(MicCapture {
                stream: None,
                samples: Arc::new(Mutex::new(pcm)),
                rate: TARGET_RATE,
                bluetooth: false,
                errored: Arc::new(AtomicBool::new(false)),
            });
        }

        let mut last_err = None;
        for attempt in 0..OPEN_ATTEMPTS {
            match Self::start_once() {
                Ok(cap) => return Ok(cap),
                Err(err) => {
                    last_err = Some(err);
                    if attempt + 1 < OPEN_ATTEMPTS {
                        std::thread::sleep(OPEN_RETRY_DELAY);
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("no default input device")))
    }

    fn start_once() -> anyhow::Result<Self> {
        let host = cpal::default_host();
        let wanted = std::env::var("VOXKIT_INPUT_DEVICE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        #[cfg(target_os = "linux")]
        let pipewire_target = wanted
            .as_deref()
            .and_then(linux_route::find_source_for_target);
        #[cfg(not(target_os = "linux"))]
        let pipewire_target: Option<String> = None;

        let device = if pipewire_target.is_some() {
            // Under PipeWire/PulseAudio, cards are held by the sound server so
            // open the ALSA default device and move our stream to the target
            // source (Hex #3567).
            host.default_input_device()
                .ok_or_else(|| anyhow!("no default input device"))?
        } else if let Some(ref name) = wanted {
            find_named_input(&host, name).unwrap_or_else(|| {
                if FORMAT_WARNING.first(name, "not found") {
                    eprintln!(
                        "voxkit: input device '{name}' not found; using system default"
                    );
                }
                host.default_input_device()
            }).ok_or_else(|| anyhow!("no default input device"))?
        } else {
            host.default_input_device()
                .ok_or_else(|| anyhow!("no default input device"))?
        };

        let device_name = device.name().unwrap_or_else(|_| "default".into());
        let supported = match device.default_input_config() {
            Ok(cfg) => {
                FORMAT_WARNING.clear(&device_name);
                cfg
            }
            Err(err) => {
                let msg = format!("{err:#}");
                if FORMAT_WARNING.first(&device_name, &msg) {
                    eprintln!("voxkit: input device '{device_name}' default config failed: {msg}");
                }
                return Err(err).context("default input config");
            }
        };
        let rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        if channels == 0 || rate == 0 {
            anyhow::bail!("input device reported an empty format");
        }
        let format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let samples = Arc::new(Mutex::new(Vec::with_capacity(rate as usize * 2)));
        let cap = rate as usize * MAX_CAPTURE_SECS as usize;
        let samples_cb = Arc::clone(&samples);
        let errored = Arc::new(AtomicBool::new(false));
        let errored_cb = Arc::clone(&errored);
        let stream = match format {
            SampleFormat::F32 => {
                build::<f32>(&device, &config, channels, cap, samples_cb, errored_cb, |s| s)?
            }
            SampleFormat::I16 => build::<i16>(
                &device,
                &config,
                channels,
                cap,
                samples_cb,
                errored_cb,
                |s| s as f32 / 32768.0,
            )?,
            SampleFormat::I32 => build::<i32>(
                &device,
                &config,
                channels,
                cap,
                samples_cb,
                errored_cb,
                |s| (s as f64 / 2_147_483_648.0) as f32,
            )?,
            SampleFormat::U16 => build::<u16>(
                &device,
                &config,
                channels,
                cap,
                samples_cb,
                errored_cb,
                |s| (s as f32 - 32768.0) / 32768.0,
            )?,
            other => anyhow::bail!("unsupported capture format {other:?}"),
        };
        stream.play().context("start microphone")?;

        #[cfg(target_os = "linux")]
        if let Some(ref source_name) = pipewire_target {
            linux_route::move_our_streams_to(source_name);
        }

        let bluetooth = pipewire_target
            .as_deref()
            .is_some_and(is_bluetooth_name)
            || is_bluetooth_name(&device_name);

        Ok(MicCapture {
            stream: Some(stream),
            samples,
            rate,
            bluetooth,
            errored,
        })
    }

    pub fn stream_errored(&self) -> bool {
        self.errored.load(Ordering::Relaxed)
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    pub fn is_bluetooth(&self) -> bool {
        self.bluetooth
    }

    /// Waits for a Bluetooth headset's first real audio (above -70 dBFS, capped
    /// at 2.5 s) so the client does not prompt the user while the headset is
    /// still switching into hands-free mode (Hex #3522). Discards the leading
    /// near-digital profile-switch silence once real audio arrives.
    pub fn wait_for_bluetooth_ready(&self, is_cancelled: impl Fn() -> bool) -> bool {
        if !self.bluetooth {
            return true;
        }
        let started = Instant::now();
        let mut first = FirstAudio::start(true, started);
        let mut checked = 0usize;
        loop {
            if is_cancelled() {
                return false;
            }
            let ready = {
                let mut guard = lock(&self.samples);
                let tail = if checked <= guard.len() {
                    &guard[checked..]
                } else {
                    &guard[..]
                };
                let ok = first.ready(tail, Instant::now());
                if ok {
                    // Drop the leading profile-switching digital silence before
                    // the chunk that carried real audio.
                    if checked > 0 && checked < guard.len() {
                        guard.drain(..checked);
                    }
                } else {
                    checked = guard.len();
                }
                ok
            };
            if ready {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    pub fn samples_handle(&self) -> Arc<Mutex<Vec<f32>>> {
        Arc::clone(&self.samples)
    }

    /// Stop the device callback and take the mono samples at the device rate.
    pub fn finish(&mut self) -> (Vec<f32>, u32) {
        self.stream.take();
        let samples = std::mem::take(&mut *lock(&self.samples));
        (samples, self.rate)
    }
}

fn find_named_input(host: &cpal::Host, wanted: &str) -> Option<Option<cpal::Device>> {
    let devices = host.input_devices().ok()?;
    for dev in devices {
        if dev
            .name()
            .ok()
            .is_some_and(|n| n.eq_ignore_ascii_case(wanted))
        {
            return Some(Some(dev));
        }
    }
    None
}

#[cfg(target_os = "linux")]
mod linux_route {
    use std::process::Command;

    /// Finds a PipeWire/PulseAudio source name matching a user-supplied
    /// description or internal source name via `pactl` (Hex #3567).
    pub fn find_source_for_target(wanted: &str) -> Option<String> {
        let out = Command::new("pactl")
            .args(["list", "sources"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let mut current_name: Option<String> = None;
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(name) = trimmed.strip_prefix("Name:") {
                let name = name.trim();
                if name.ends_with(".monitor") {
                    current_name = None;
                    continue;
                }
                current_name = Some(name.to_string());
                if name.eq_ignore_ascii_case(wanted) {
                    return current_name;
                }
            } else if let Some(desc) = trimmed.strip_prefix("Description:") {
                if desc.trim().eq_ignore_ascii_case(wanted) {
                    if let Some(name) = current_name.clone() {
                        return Some(name);
                    }
                }
            }
        }
        None
    }

    /// Moves this process's PulseAudio/PipeWire capture streams to `source`.
    pub fn move_our_streams_to(source: &str) {
        let pid = std::process::id().to_string();
        let Ok(out) = Command::new("pactl")
            .args(["list", "source-outputs"])
            .output()
        else {
            return;
        };
        if !out.status.success() {
            return;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let mut current_id: Option<String> = None;
        let mut matched_pid = false;
        let move_id = |id: &str| {
            let _ = Command::new("pactl")
                .args(["move-source-output", id, source])
                .output();
        };
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("Source Output #") {
                if matched_pid {
                    if let Some(ref id) = current_id {
                        move_id(id);
                    }
                }
                current_id = Some(rest.trim().to_string());
                matched_pid = false;
            } else if let Some(val) = trimmed.strip_prefix("application.process.id =") {
                if val.trim().trim_matches('"') == pid {
                    matched_pid = true;
                }
            }
        }
        if matched_pid {
            if let Some(ref id) = current_id {
                move_id(id);
            }
        }
    }
}

fn build<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    channels: usize,
    cap: usize,
    samples: Arc<Mutex<Vec<f32>>>,
    errored: Arc<AtomicBool>,
    to_f32: fn(T) -> f32,
) -> anyhow::Result<Stream>
where
    T: cpal::SizedSample + 'static,
{
    let stream = device
        .build_input_stream(
            config,
            move |data: &[T], _| {
                let mut buf = lock(&samples);
                if buf.len() >= cap {
                    return;
                }
                let frames = data.len() / channels;
                let room = cap - buf.len();
                let frames = frames.min(room);
                for frame in 0..frames {
                    let mut sum = 0.0f32;
                    for channel in 0..channels {
                        sum += to_f32(data[frame * channels + channel]);
                    }
                    buf.push(sum / channels as f32);
                }
            },
            move |err| {
                errored.store(true, Ordering::Relaxed);
                eprintln!("voxkit: microphone error: {err}");
            },
            None,
        )
        .context("open microphone stream")?;
    Ok(stream)
}

pub fn load_wav_16k(path: &std::path::Path) -> anyhow::Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("open wav {}", path.display()))?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        anyhow::bail!("wav has an empty format");
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|sample| sample.map(|value| value as f32 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    let mono = downmix(&interleaved, spec.channels as usize);
    Ok(prepare_16k(&mono, spec.sample_rate))
}

/// First-order DC-blocking high-pass filter (~12.7 Hz cutoff at 16 kHz).
/// Strips built-in mic DC offsets and sub-20 Hz rumble before Silero VAD and
/// Qwen3-ASR's mel filterbank.
#[derive(Clone, Copy, Debug, Default)]
pub struct DcBlocker {
    prev_x: f32,
    prev_y: f32,
}

impl DcBlocker {
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.prev_x + 0.995 * self.prev_y;
        self.prev_x = x;
        self.prev_y = y;
        y.clamp(-1.0, 1.0)
    }
}

/// Half-width in output-domain lobes for Blackman-windowed sinc resampling.
/// 6 lobes (~37 taps at 48->16 kHz) gives >65 dB stopband rejection without
/// adding external crate dependencies.
const SINC_LOBES: usize = 6;
const SINC_CUTOFF: f64 = 0.90;

/// Maximum input sample radius needed on each side of a resampled position.
pub fn sinc_input_radius(from: u32, to: u32) -> usize {
    if from == 0 || to == 0 || from == to {
        return 0;
    }
    let scale = (from as f64 / to as f64).max(1.0);
    (SINC_LOBES as f64 * scale).ceil() as usize
}

/// Computes one anti-aliased Blackman-windowed sinc sample at input `position`.
pub fn sinc_sample_at(input: &[f32], position: f64, from: u32, to: u32) -> f32 {
    let scale = (from as f64 / to as f64).max(1.0);
    let cutoff = SINC_CUTOFF / scale;
    let half = SINC_LOBES as f64 * scale;
    let center = position.floor() as isize;
    let lo = (position - half).ceil() as isize;
    let hi = (position + half).floor() as isize;
    let last = (input.len() - 1) as isize;
    let mut acc = 0.0f64;
    let mut wsum = 0.0f64;
    for i in lo..=hi {
        let idx = i.clamp(0, last) as usize;
        let dx = position - i as f64;
        if dx.abs() > half {
            continue;
        }
        let x = std::f64::consts::PI * cutoff * dx;
        let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
        // Blackman window over [-half, +half].
        let u = (dx + half) / (2.0 * half);
        let win = 0.42
            - 0.5 * (2.0 * std::f64::consts::PI * u).cos()
            + 0.08 * (4.0 * std::f64::consts::PI * u).cos();
        let w = sinc * win;
        acc += input[idx] as f64 * w;
        wsum += w;
    }
    let _ = center;
    if wsum.abs() > 1e-12 {
        (acc / wsum) as f32
    } else {
        input[(position.round() as isize).clamp(0, last) as usize]
    }
}

/// Anti-aliased windowed-sinc resampler. Fast-paths exact integer decimation
/// (e.g. 48 kHz -> 16 kHz on macOS microphones) by precomputing the symmetric
/// FIR kernel once.
pub fn resample_sinc(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if input.is_empty() || from == 0 || to == 0 || from == to {
        return input.to_vec();
    }
    let out_len = ((input.len() as u64) * (to as u64) / (from as u64)) as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(out_len);
    if from > to && from % to == 0 {
        let factor = (from / to) as usize;
        let half = SINC_LOBES * factor;
        let cutoff = SINC_CUTOFF / factor as f64;
        let mut kernel = Vec::with_capacity(2 * half + 1);
        let mut wsum = 0.0f64;
        for k in -(half as isize)..=(half as isize) {
            let x = std::f64::consts::PI * cutoff * k as f64;
            let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
            let u = (k as f64 + half as f64) / (2.0 * half as f64);
            let win = 0.42
                - 0.5 * (2.0 * std::f64::consts::PI * u).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * u).cos();
            let w = sinc * win;
            kernel.push(w);
            wsum += w;
        }
        let kernel: Vec<f32> = kernel.into_iter().map(|w| (w / wsum) as f32).collect();
        let last = (input.len() - 1) as isize;
        for index in 0..out_len {
            let center = (index * factor) as isize;
            let mut acc = 0.0f32;
            for (t, &w) in kernel.iter().enumerate() {
                let pos = (center + t as isize - half as isize).clamp(0, last) as usize;
                acc += input[pos] * w;
            }
            out.push(acc);
        }
        return out;
    }
    for index in 0..out_len {
        let position = index as f64 * from as f64 / to as f64;
        out.push(sinc_sample_at(input, position, from, to));
    }
    out
}

pub fn prepare_16k(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    let mut pcm = resample_sinc(samples, sample_rate, TARGET_RATE);
    let mut dc = DcBlocker::default();
    for sample in &mut pcm {
        *sample = dc.process(*sample);
    }
    pcm
}

pub fn downmix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut sum = 0.0f32;
        for channel in 0..channels {
            sum += interleaved[frame * channels + channel];
        }
        mono.push(sum / channels as f32);
    }
    mono
}

pub fn resample_linear(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if input.is_empty() || from == 0 || to == 0 || from == to {
        return input.to_vec();
    }
    let out_len = ((input.len() as u64) * (to as u64) / (from as u64)) as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(out_len);
    let last = input.len() - 1;
    for index in 0..out_len {
        let position = index as f64 * from as f64 / to as f64;
        let left = (position.floor() as usize).min(last);
        let right = (left + 1).min(last);
        let frac = (position - left as f64) as f32;
        let sample = input[left] + (input[right] - input[left]) * frac;
        out.push(sample);
    }
    out
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|err| err.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SILENT: [f32; 1_600] = [0.00005; 1_600];
    const ROOM: [f32; 1_600] = [0.003; 1_600];

    #[test]
    fn downmix_averages_channels() {
        assert_eq!(downmix(&[1.0, 3.0, 5.0, 7.0], 2), vec![2.0, 6.0]);
    }

    #[test]
    fn resample_keeps_duration() {
        let input = vec![0.0f32; 4800];
        let output = resample_linear(&input, 48_000, 16_000);
        assert_eq!(output.len(), 1600);
        assert_eq!(resample_linear(&input, 16_000, 16_000).len(), input.len());
        assert_eq!(resample_sinc(&input, 48_000, 16_000).len(), 1600);
    }

    #[test]
    fn sinc_resampler_attenuates_high_frequency_aliasing() {
        // 15 kHz tone at 48 kHz is above 16 kHz Nyquist (8 kHz): linear
        // decimation aliases it cleanly to 1 kHz at full amplitude (~0.707 RMS),
        // whereas the windowed-sinc resampler must attenuate it heavily.
        let n = 48_000;
        let high: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 15_000.0 * std::f32::consts::TAU / 48_000.0).sin())
            .collect();
        let aliased = resample_linear(&high, 48_000, 16_000);
        let filtered = resample_sinc(&high, 48_000, 16_000);
        let rms = |s: &[f32]| (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt();
        assert!(rms(&aliased[100..15_900]) > 0.5);
        assert!(rms(&filtered[100..15_900]) < 0.01);
    }

    #[test]
    fn prepare_16k_strips_dc_offset() {
        let dc = vec![0.35f32; 48_000];
        let out = prepare_16k(&dc, 48_000);
        let tail_mean = out[8_000..].iter().sum::<f32>() / (out.len() - 8_000) as f32;
        assert!(tail_mean.abs() < 1e-3, "tail_mean={tail_mean}");
    }

    #[test]
    fn bluetooth_first_audio_waits_for_sound_or_cap() {
        let now = Instant::now();
        let mut wired = FirstAudio::start(false, now);
        assert!(wired.ready(&SILENT, now));

        let mut bt = FirstAudio::start(true, now);
        assert!(!bt.ready(&SILENT, now + Duration::from_millis(500)));
        assert!(!bt.ready(&SILENT, now + Duration::from_millis(1_500)));
        assert!(bt.ready(&ROOM, now + Duration::from_millis(1_600)));

        let mut silent_bt = FirstAudio::start(true, now);
        assert!(!silent_bt.ready(&SILENT, now + Duration::from_millis(100)));
        assert!(silent_bt.ready(&SILENT, now + BLUETOOTH_SETTLE_CAP));
    }

    #[test]
    fn repeat_warning_warns_once_per_device_and_error() {
        let w = RepeatWarning::new();
        assert!(w.first("USB Mic", "busy"));
        assert!(!w.first("USB Mic", "busy"));
        assert!(w.first("USB Mic", "gone"));
        w.clear("USB Mic");
        assert!(w.first("USB Mic", "gone"));
    }

    #[test]
    fn bluetooth_name_heuristic_matches_headsets() {
        assert!(is_bluetooth_name("AirPods Pro"));
        assert!(is_bluetooth_name("WH-1000XM5 Hands-Free"));
        assert!(is_bluetooth_name("bluez_input.12_34"));
        assert!(!is_bluetooth_name("MacBook Pro Microphone"));
    }
}
