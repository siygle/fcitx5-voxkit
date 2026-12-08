//! GPUs that hung, failed, or proved slower than CPU while transcribing,
//! remembered per device and driver in `gpu-failures.json`.
//!
//! Ported from Hex (anomalyco/hex, MIT), `src/transcription/gpu_health.rs`
//! (PRs #3504, #3542):
//! - A hung/failed GPU stays off across Linux kernel-only updates as long as
//!   the installed Vulkan user-space drivers did not change (#3542).
//! - A slow GPU (timed slower than CPU on an 8 s run, #3504) is re-timed
//!   after a kernel or driver change.
//! - Out-of-memory errors are treated as transient and not blamed permanently
//!   on the driver.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use transcribe_cpp::{Backend, Device, DeviceType};

const KEPT: usize = 16;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Failure {
    pub device: String,
    pub driver: String,
    pub reason: String,
    pub at: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slow: bool,
}

static FAILURES: Mutex<Option<(PathBuf, Vec<Failure>)>> = Mutex::new(None);

fn record_path(store: &Path) -> PathBuf {
    store.join("gpu-failures.json")
}

fn with_failures<R>(store: &Path, work: impl FnOnce(&mut Vec<Failure>, &Path) -> R) -> R {
    let path = record_path(store);
    let mut guard = FAILURES.lock().unwrap_or_else(|e| e.into_inner());
    let need_load = match &*guard {
        Some((loaded_path, _)) => *loaded_path != path,
        None => true,
    };
    if need_load {
        let loaded = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Vec<Failure>>(&bytes).ok())
            .unwrap_or_default();
        *guard = Some((path.clone(), loaded));
    }
    let (_, list) = guard.as_mut().unwrap();
    work(list, &path)
}

fn save(path: &Path, failures: &[Failure]) {
    let written = (|| -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let staged = path.with_extension(format!("json.{}", std::process::id()));
        std::fs::write(&staged, serde_json::to_vec_pretty(failures)?)?;
        std::fs::rename(&staged, path)
    })();
    if let Err(err) = written {
        eprintln!(
            "voxkit: could not save {}: {err}",
            path.display()
        );
    }
}

pub fn device_key(device: &Device) -> String {
    format!(
        "{} ({}, {})",
        device.description,
        device.kind,
        device.device_id.as_deref().unwrap_or("-")
    )
}

/// The user-space GPU driver portion of a [`driver`] string: on Linux, the
/// installed Vulkan drivers' stamp after the kernel release.
fn user_space(driver: &str) -> &str {
    match driver.rsplit_once(' ') {
        Some((_, vulkan)) if vulkan.starts_with("vulkan-") => vulkan,
        _ => driver,
    }
}

/// Whether `failure` keeps its GPU off under `driver`:
/// - matches the exact driver string, OR
/// - for a real GPU hang/failure (`!failure.slow`), matches the same Linux
///   Vulkan user-space driver stamp across kernel-only updates (Hex #3542).
///   Slow GPUs (`failure.slow`) are re-timed after a kernel update.
pub fn applies(failure: &Failure, driver: &str) -> bool {
    failure.driver == driver
        || (!failure.slow
            && user_space(&failure.driver) != failure.driver
            && user_space(&failure.driver) == user_space(driver))
}

pub fn failed(store: &Path, device: &Device) -> bool {
    let key = device_key(device);
    let drv = driver();
    with_failures(store, |failures, _| {
        failures
            .iter()
            .any(|failure| failure.device == key && applies(failure, &drv))
    })
}

pub fn record(store: &Path, device: &Device, reason: &str) {
    remember(store, device, reason, false);
}

pub fn record_slow(store: &Path, device: &Device, reason: &str) {
    remember(store, device, reason, true);
}

fn remember(store: &Path, device: &Device, reason: &str, slow: bool) {
    let failure = Failure {
        device: device_key(device),
        driver: driver(),
        reason: reason.chars().take(400).collect(),
        at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        slow,
    };
    if slow {
        eprintln!(
            "voxkit: CPU is faster than {} ({}); Auto will use CPU until driver changes",
            failure.device, failure.reason
        );
    } else {
        eprintln!(
            "voxkit: GPU {} failed ({}); Auto will use CPU until driver changes",
            failure.device, failure.reason
        );
    }
    with_failures(store, |failures, path| {
        failures.retain(|old| old.device != failure.device || old.driver != failure.driver);
        failures.push(failure);
        let excess = failures.len().saturating_sub(KEPT);
        failures.drain(..excess);
        save(path, failures);
    });
}

/// GPUs ggml can run on, discrete before integrated.
pub fn gpus() -> Vec<Device> {
    let mut gpus: Vec<Device> = transcribe_cpp::devices()
        .into_iter()
        .filter(|d| matches!(d.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .collect();
    gpus.sort_by_key(|d| d.device_type != DeviceType::Gpu);
    gpus
}

pub fn backend(device: &Device) -> Option<Backend> {
    match device.kind.as_str() {
        "vulkan" => Some(Backend::Vulkan),
        "cuda" => Some(Backend::Cuda),
        "rocm" => Some(Backend::Rocm),
        "metal" => Some(Backend::Metal),
        _ => None,
    }
}

pub fn is_device_error(err: &transcribe_cpp::Error) -> bool {
    matches!(
        err,
        transcribe_cpp::Error::Backend(_)
            | transcribe_cpp::Error::OutOfMemory(_)
            | transcribe_cpp::Error::ModelLoad(_)
            | transcribe_cpp::Error::Other(_)
    )
}

pub fn is_out_of_memory(err: &transcribe_cpp::Error) -> bool {
    if matches!(err, transcribe_cpp::Error::OutOfMemory(_)) {
        return true;
    }
    let message = err.to_string().to_ascii_lowercase();
    message.contains("out of memory")
        || message.contains("outofdevicememory")
        || message.contains("out_of_device_memory")
        || message.contains("failed to allocate")
}

pub fn driver() -> String {
    static DRIVER: OnceLock<String> = OnceLock::new();
    DRIVER.get_or_init(driver_now).clone()
}

#[cfg(target_os = "linux")]
fn driver_now() -> String {
    use std::hash::{Hash, Hasher};
    use std::os::unix::fs::MetadataExt;
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let mut directories = vec![PathBuf::from("/etc/vulkan/icd.d")];
    let data = std::env::var("XDG_DATA_DIRS")
        .ok()
        .filter(|dirs| !dirs.is_empty())
        .unwrap_or_else(|| "/usr/local/share:/usr/share".into());
    directories.extend(
        data.split(':')
            .filter(|dir| !dir.is_empty())
            .map(|dir| PathBuf::from(dir).join("vulkan/icd.d")),
    );
    let mut libraries = Vec::new();
    for directory in directories {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let manifest = entry.path();
            let library = std::fs::read(&manifest)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|json| json["ICD"]["library_path"].as_str().map(PathBuf::from));
            let Some(library) = library else { continue };
            let library = if library.is_absolute() {
                library
            } else if library.components().count() > 1 {
                directory.join(library)
            } else {
                [
                    "/usr/lib",
                    "/usr/lib64",
                    "/usr/lib/x86_64-linux-gnu",
                    "/run/opengl-driver/lib",
                ]
                .iter()
                .map(|dir| PathBuf::from(dir).join(&library))
                .find(|path| path.is_file())
                .unwrap_or(library)
            };
            let stamp = std::fs::metadata(&library)
                .map(|metadata| (metadata.len(), metadata.mtime()))
                .unwrap_or_default();
            libraries.push((library, stamp));
        }
    }
    libraries.sort();
    libraries.dedup();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    libraries.hash(&mut hasher);
    format!("{} vulkan-{:016x}", kernel.trim(), hasher.finish())
}

#[cfg(not(target_os = "linux"))]
fn driver_now() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_update_alone_keeps_hung_gpu_off_but_retimes_slow_gpu() {
        let hung = Failure {
            device: "Test GPU (vulkan, 0000:00:00.0)".into(),
            driver: "6.12.1-arch1 vulkan-00000000000000aa".into(),
            reason: "device lost".into(),
            at: 0,
            slow: false,
        };
        assert!(applies(&hung, "6.12.1-arch1 vulkan-00000000000000aa"));
        assert!(applies(&hung, "6.13.0-arch1 vulkan-00000000000000aa"));
        assert!(!applies(&hung, "6.13.0-arch1 vulkan-00000000000000bb"));

        let slow = Failure {
            slow: true,
            ..hung.clone()
        };
        assert!(!applies(&slow, "6.13.0-arch1 vulkan-00000000000000aa"));
        assert!(applies(&slow, "6.12.1-arch1 vulkan-00000000000000aa"));

        let mac = Failure {
            driver: "0.1.0".into(),
            ..hung
        };
        assert!(applies(&mac, "0.1.0"));
        assert!(!applies(&mac, "0.2.0"));
    }

    #[test]
    fn device_error_and_oom_classification() {
        let lost = transcribe_cpp::Error::Backend("device lost".into());
        assert!(is_device_error(&lost));
        assert!(!is_out_of_memory(&lost));

        let oom = transcribe_cpp::Error::Backend(
            "vk::Device::allocateMemory: ErrorOutOfDeviceMemory".into(),
        );
        assert!(is_device_error(&oom));
        assert!(is_out_of_memory(&oom));

        let bad_arg = transcribe_cpp::Error::InvalidArgument("x".into());
        assert!(!is_device_error(&bad_arg));
    }
}
