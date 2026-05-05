use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

use iskander_core::{InferenceMetric, MetricsSink};
use serde::Serialize;
use tracing::warn;

pub struct JsonlMetricsSink {
    state: Mutex<WriterState>,
    flush_every: usize,
}

impl JsonlMetricsSink {
    pub fn new(path: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::with_flush_every(path, 1)
    }

    pub fn with_flush_every(path: impl AsRef<Path>, flush_every: usize) -> std::io::Result<Self> {
        if let Some(parent) = path
            .as_ref()
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        Ok(Self {
            state: Mutex::new(WriterState {
                writer: BufWriter::new(file),
                pending_events: 0,
            }),
            flush_every: flush_every.max(1),
        })
    }
}

impl MetricsSink for JsonlMetricsSink {
    fn record_inference(&self, event: InferenceMetric) {
        let record = ProfileRecord {
            event: "inference",
            timestamp_unix_ms: unix_epoch_ms(),
            metric: &event,
        };
        let mut line = match serde_json::to_vec(&record) {
            Ok(line) => line,
            Err(error) => {
                warn!(%error, "failed to encode profile event");
                return;
            }
        };
        line.push(b'\n');

        let Ok(mut state) = self.state.lock() else {
            warn!("profile writer lock is poisoned");
            return;
        };

        if let Err(error) = state.writer.write_all(&line) {
            warn!(%error, "failed to write profile event");
            return;
        }
        state.pending_events += 1;
        if state.pending_events >= self.flush_every {
            state.pending_events = 0;
            if let Err(error) = state.writer.flush() {
                warn!(%error, "failed to flush profile event");
            }
        }
    }
}

struct WriterState {
    writer: BufWriter<File>,
    pending_events: usize,
}

#[derive(Serialize)]
struct ProfileRecord<'a> {
    event: &'static str,
    timestamp_unix_ms: u128,
    #[serde(flatten)]
    metric: &'a InferenceMetric,
}

fn unix_epoch_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default()
}
