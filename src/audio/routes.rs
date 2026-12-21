//! Each enabled source owns its own device worker. A slow driver or a missing
//! endpoint must not block capture, the other source, or ordered controls.
use super::{Input, MIC, SYSTEM, label, stream, valid_output};
use crate::settings::Settings;
use anyhow::{Context, Result, ensure};
use cpal::{
    Device, DeviceId, Stream,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded, select};
use std::{thread, time::Duration};

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Route {
    #[default]
    Selected,
    Fallback,
    Reconnecting,
}

struct Connection<S> {
    id: DeviceId,
    route: Route,
    lost: Receiver<()>,
    stream: S,
}

fn find(source: usize, name: &str) -> Result<Option<(DeviceId, Device)>> {
    let host = cpal::default_host();
    let device = match (source, name.is_empty()) {
        (MIC, true) => host.default_input_device(),
        (_, true) => host.default_output_device(),
        (MIC, false) => host
            .input_devices()?
            .find(|d| label(d).as_deref() == Some(name)),
        (_, false) => host
            .output_devices()?
            .find(|d| label(d).as_deref() == Some(name)),
    };
    device.map(|d| Ok((d.id()?, d))).transpose()
}

fn build(
    source: usize,
    device: Device,
    generation: u64,
    tx: &Sender<Input>,
    lost: Sender<()>,
) -> Result<Stream> {
    ensure!(
        source == MIC || valid_output(&device),
        "This Mac device has a shared input and output. Choose a separate playback device or disable system audio."
    );
    stream(device, source, generation, tx, lost).context(if source == MIC {
        "Cannot open microphone. Check microphone permission and input selection."
    } else {
        "Cannot capture system audio. Check system audio recording permission or choose mic only."
    })
}

pub fn open(s: &Settings, tx: &Sender<Input>, stop: &Receiver<()>) -> Result<()> {
    // Resolve both selections before starting callbacks. Initial configuration
    // and permission errors still go directly to the user.
    let mut streams = vec![];
    for (source, enabled, name) in [
        (MIC, s.mic, &s.input_device_name),
        (SYSTEM, s.system, &s.output_device_name),
    ] {
        if !enabled {
            continue;
        }
        let (id, device) = find(source, name)?.context(if source == MIC {
            "Microphone unavailable. Choose another device or disable the mic."
        } else {
            "Playback device unavailable. Choose another output or disable system audio."
        })?;
        let (failed, lost) = bounded(1);
        let first = Connection {
            id,
            route: Route::Selected,
            lost,
            stream: build(source, device, 0, tx, failed)?,
        };
        streams.push((source, name.clone(), first));
    }
    for (source, name, first) in streams {
        first.stream.play()?;
        let tx = tx.clone();
        let stop = stop.clone();
        thread::spawn(move || {
            watch(
                first,
                &stop,
                source,
                &tx,
                &name,
                |name| find(source, name),
                |device, generation, lost| {
                    let stream = build(source, device, generation, &tx, lost)?;
                    ensure!(
                        stop.try_recv() == Err(crossbeam_channel::TryRecvError::Empty),
                        "Recording stopped"
                    );
                    stream.play()?;
                    Ok(stream)
                },
            );
        });
    }
    Ok(())
}

// None means the correct stream is already running. Try opening a returning
// device before dropping a working fallback, since enumeration can precede
// readiness (especially when switching Bluetooth profiles).
fn refresh<D, S>(
    name: &str,
    current: Option<&Connection<S>>,
    lookup: impl Fn(&str) -> Result<Option<(DeviceId, D)>>,
    mut connect: impl FnMut(D, Sender<()>) -> Result<S>,
) -> Result<Option<Connection<S>>> {
    let mut attempt = |name, route| {
        let (id, device) = lookup(name)?.context("Audio device unavailable")?;
        if current.is_some_and(|c| c.id == id && c.route == route) {
            return Ok(None);
        }
        let (failed, lost) = bounded(1);
        Ok(Some(Connection {
            id,
            route,
            lost,
            stream: connect(device, failed)?,
        }))
    };
    match attempt(name, Route::Selected) {
        Err(_) if !name.is_empty() => attempt("", Route::Fallback),
        result => result,
    }
}

fn watch<D, S>(
    first: Connection<S>,
    stop: &Receiver<()>,
    source: usize,
    tx: &Sender<Input>,
    name: &str,
    lookup: impl Fn(&str) -> Result<Option<(DeviceId, D)>>,
    connect: impl Fn(D, u64, Sender<()>) -> Result<S>,
) {
    const RETRY: Duration = Duration::from_millis(150);
    let notify = |generation, route| tx.send(Input::Route(source, generation, route)).is_ok();
    let mut delay = RETRY;
    let mut current = Some(first);
    let mut generation = 0;
    loop {
        if let Some(active) = &current {
            // Core Audio taps can stay on the old endpoint without an error.
            // Compare device IDs even when no playback samples are arriving.
            select! {
                recv(stop) -> _ => return,
                recv(active.lost) -> _ => {
                    current = None;
                    if !notify(generation, Route::Reconnecting) {
                        return;
                    }
                    continue;
                }
                default(Duration::from_secs(1)) => {}
            }
        } else if stop.recv_timeout(delay) != Err(RecvTimeoutError::Timeout) {
            return;
        }
        // Every attempt has private error notifications and a unique frame
        // generation, including attempts that fail during play().
        let result = refresh(name, current.as_ref(), &lookup, |device, failed| {
            generation += 1;
            connect(device, generation, failed)
        });
        match result {
            Ok(None) => continue,
            Ok(Some(next)) => {
                if !notify(generation, next.route) {
                    return;
                }
                current = Some(next);
                delay = RETRY;
            }
            Err(_) if current.is_some() => {
                current = None;
                if !notify(generation, Route::Reconnecting) {
                    return;
                }
            }
            Err(_) => delay = (delay * 2).min(Duration::from_secs(2)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::error_callback;
    use cpal::ErrorKind;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    fn endpoint(name: &str) -> DeviceId {
        DeviceId::new(cpal::default_host().id(), name)
    }

    #[test]
    fn follows_default_and_restores_a_named_device_only_when_ready() {
        let select = |name,
                      current: Option<&Connection<Sender<()>>>,
                      preferred: Option<&str>,
                      default: &str| {
            refresh(
                name,
                current,
                |requested| {
                    let device = if requested.is_empty() {
                        Some(default)
                    } else {
                        preferred
                    };
                    Ok(device.map(|id| (endpoint(id), id == "busy")))
                },
                |busy, failed| {
                    ensure!(!busy, "Device is still starting");
                    Ok(failed)
                },
            )
            .unwrap()
        };
        let original = select("", None, None, "speakers").unwrap();
        assert!(select("", Some(&original), None, "speakers").is_none());
        let next = select("", Some(&original), None, "headphones").unwrap();
        assert_eq!(next.id, endpoint("headphones"));
        assert_eq!(next.route, Route::Selected);

        let named = "headphones";
        assert!(select(named, Some(&next), Some(named), "speakers").is_none());
        let fallback = select(named, Some(&next), None, "speakers").unwrap();
        assert_eq!(fallback.route, Route::Fallback);
        assert!(select(named, Some(&fallback), Some("busy"), "speakers").is_none());
        let changed = select(named, Some(&fallback), None, "dock").unwrap();
        assert_eq!(changed.id, endpoint("dock"));
        let restored = select(named, Some(&changed), Some(named), "dock").unwrap();
        assert_eq!(restored.id, endpoint(named));
        assert_eq!(restored.route, Route::Selected);
    }

    #[test]
    fn invalidation_retries_after_a_failed_open_and_stop_cancels_the_next_retry() {
        let (failed, lost) = bounded(1);
        let flag = Arc::new(AtomicBool::new(false));
        let mut callback = error_callback(flag.clone(), failed);
        for kind in [
            ErrorKind::Xrun,
            ErrorKind::RealtimeDenied,
            ErrorKind::DeviceChanged,
        ] {
            callback(kind.into());
        }
        assert!(!flag.load(Ordering::Relaxed));
        assert!(lost.is_empty());
        callback(ErrorKind::StreamInvalidated.into());
        assert!(flag.load(Ordering::Relaxed));
        let (keep, stop) = bounded(0);
        let (tx, rx) = bounded(4);
        let (opened, callbacks) = bounded(1);
        let worker = thread::spawn(move || {
            let first = Connection {
                id: endpoint("first"),
                route: Route::Selected,
                lost,
                stream: (),
            };
            watch(
                first,
                &stop,
                SYSTEM,
                &tx,
                "",
                |_| Ok(Some((endpoint("next"), ()))),
                |(), generation, failed| {
                    ensure!(generation > 1, "Device is still starting");
                    opened.send(failed).unwrap();
                    Ok(())
                },
            );
        });
        let event = || rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(matches!(
            event(),
            Input::Route(SYSTEM, 0, Route::Reconnecting)
        ));
        assert!(matches!(event(), Input::Route(SYSTEM, 2, Route::Selected)));
        callback(ErrorKind::DeviceNotAvailable.into());
        callbacks.try_recv().unwrap().send(()).unwrap();
        assert!(matches!(
            event(),
            Input::Route(SYSTEM, 2, Route::Reconnecting)
        ));
        drop(keep);
        worker.join().unwrap();
        assert!(rx.is_empty());
    }
}
