//! A recording `tracing` subscriber for tests.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};

#[derive(Default)]
struct Fields(HashMap<&'static str, String>);

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name(), value.to_owned());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0.insert(field.name(), format!("{value:?}"));
    }
}

/// Keeps the fields and follows-from links recorded on each span.
#[derive(Clone, Default)]
pub(crate) struct Recorder {
    next_id: Arc<AtomicU64>,
    spans: Arc<Mutex<HashMap<u64, (&'static str, Fields)>>>,
    follows: Arc<Mutex<Vec<(u64, u64)>>>,
}

impl Recorder {
    pub(crate) fn fields(&self, name: &str) -> HashMap<&'static str, String> {
        let spans = self.spans.lock().expect("spans");
        let (_, fields) = spans
            .values()
            .find(|(span, _)| *span == name)
            .expect("recorded span");
        fields.0.clone()
    }

    /// Whether a span named `name` follows from a span named `producer`.
    pub(crate) fn follows(&self, name: &str, producer: &str) -> bool {
        let spans = self.spans.lock().expect("spans");
        let named =
            |id: &u64, expected: &str| spans.get(id).is_some_and(|(span, _)| *span == expected);
        self.follows
            .lock()
            .expect("follows")
            .iter()
            .any(|(span, follows)| named(span, name) && named(follows, producer))
    }
}

impl tracing::Subscriber for Recorder {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let mut fields = Fields::default();
        span.record(&mut fields);
        self.spans
            .lock()
            .expect("spans")
            .insert(id, (span.metadata().name(), fields));
        Id::from_u64(id)
    }

    fn record(&self, span: &Id, values: &Record<'_>) {
        if let Some((_, fields)) = self.spans.lock().expect("spans").get_mut(&span.into_u64()) {
            values.record(fields);
        }
    }

    fn record_follows_from(&self, span: &Id, follows: &Id) {
        self.follows
            .lock()
            .expect("follows")
            .push((span.into_u64(), follows.into_u64()));
    }

    fn event(&self, _event: &tracing::Event<'_>) {}

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

/// With only one dispatcher registered, `tracing` caches callsite interest
/// from the global default and would disable spans under a scoped recorder.
pub(crate) fn register_a_second_dispatcher() {
    static SECOND: OnceLock<tracing::Dispatch> = OnceLock::new();
    SECOND.get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));
}
