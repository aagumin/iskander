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
    writer: Mutex<BufWriter<File>>,
}

impl JsonlMetricsSink {
    pub fn new(path: impl AsRef<Path>) -> std::io::Result<Self> {
        if let Some(parent) = path
            .as_ref()
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        Ok(Self {
            writer: Mutex::new(BufWriter::new(file)),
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

        let Ok(mut writer) = self.writer.lock() else {
            warn!("profile writer lock is poisoned");
            return;
        };

        if let Err(error) = writer.write_all(&line) {
            warn!(%error, "failed to write profile event");
            return;
        }
        if let Err(error) = writer.flush() {
            warn!(%error, "failed to flush profile event");
        }
    }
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
