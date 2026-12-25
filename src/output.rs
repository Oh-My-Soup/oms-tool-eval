//! UTF-8-safe bounded output capture and truncation helpers (`CS-36`, `CS-37`).

use std::io;

/// Truncation suffix appended when output exceeds its byte cap.
pub const TRUNCATION_NOTICE: &str = "\n... [output truncated]";

/// Bounded UTF-8 accumulator that never splits multi-byte codepoints or overflows counters.
#[derive(Debug, Clone)]
pub struct BoundedOutputBuffer {
    content: String,
    max_bytes: usize,
    truncated: bool,
    dropped_bytes: usize,
}

impl BoundedOutputBuffer {
    /// Create a new accumulator capped at `max_bytes` UTF-8 bytes.
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            content: String::new(),
            max_bytes,
            truncated: false,
            dropped_bytes: 0,
        }
    }

    /// Append a UTF-8 text chunk, truncating cleanly on a character boundary if the cap is reached.
    ///
    /// Once truncated, all subsequent chunks are dropped so the captured output remains a true
    /// contiguous prefix rather than splicing smaller later chunks after a skipped multi-byte char.
    pub fn push_str(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if self.truncated {
            self.dropped_bytes = self.dropped_bytes.saturating_add(chunk.len());
            return;
        }
        let remaining = self.max_bytes.saturating_sub(self.content.len());
        if remaining == 0 {
            self.truncated = true;
            self.dropped_bytes = self.dropped_bytes.saturating_add(chunk.len());
            return;
        }
        if chunk.len() <= remaining {
            self.content.push_str(chunk);
            return;
        }
        let cut = floor_char_boundary(chunk, remaining);
        if let Some(prefix) = chunk.get(..cut) {
            self.content.push_str(prefix);
        }
        self.truncated = true;
        self.dropped_bytes = self
            .dropped_bytes
            .saturating_add(chunk.len().saturating_sub(cut));
    }

    /// Append raw bytes via lossy UTF-8 decoding while preserving the byte cap.
    pub fn push_lossy_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let text = String::from_utf8_lossy(bytes);
        self.push_str(text.as_ref());
    }

    /// Current buffered byte length.
    pub fn len(&self) -> usize {
        self.content.len()
    }

    /// Whether no bytes have been captured.
    pub fn is_empty(&self) -> bool {
        self.content.is_empty()
    }

    /// Remaining byte budget before truncation occurs.
    pub fn remaining_bytes(&self) -> usize {
        if self.truncated {
            0
        } else {
            self.max_bytes.saturating_sub(self.content.len())
        }
    }

    /// Whether any content was dropped to stay within `max_bytes`.
    pub const fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Total number of bytes dropped after hitting the cap.
    pub const fn dropped_bytes(&self) -> usize {
        self.dropped_bytes
    }

    /// Consume the buffer and return `(text, truncated)`.
    pub fn into_parts(self) -> (String, bool) {
        (self.content, self.truncated)
    }
}

/// Truncate `text` to at most `max_bytes` UTF-8 bytes without splitting any codepoint.
///
/// Returns `(truncated_text, was_truncated)`.
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let cut = floor_char_boundary(text, max_bytes);
    let prefix = text.get(..cut).unwrap_or_default();
    (prefix.to_owned(), true)
}

/// Truncate `text` and append [`TRUNCATION_NOTICE`] when it exceeds `max_bytes`.
pub fn truncate_with_notice(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    (format_truncated_with_notice(text, max_bytes), true)
}

/// Format an already-known-oversized UTF-8 prefix to fit within `max_bytes`, appending
/// [`TRUNCATION_NOTICE`] when `max_bytes` is strictly greater than the notice length.
pub(crate) fn format_truncated_with_notice(prefix_text: &str, max_bytes: usize) -> String {
    if max_bytes <= TRUNCATION_NOTICE.len() {
        let cut = floor_char_boundary(prefix_text, max_bytes);
        return prefix_text.get(..cut).unwrap_or_default().to_owned();
    }
    let body_cap = max_bytes.saturating_sub(TRUNCATION_NOTICE.len());
    let cut = floor_char_boundary(prefix_text, body_cap);
    let prefix = prefix_text.get(..cut).unwrap_or_default();
    let mut result = String::with_capacity(cut.saturating_add(TRUNCATION_NOTICE.len()));
    result.push_str(prefix);
    result.push_str(TRUNCATION_NOTICE);
    result
}

/// Largest valid UTF-8 character boundary `<= max_bytes`.
pub(crate) fn floor_char_boundary(text: &str, max_bytes: usize) -> usize {
    if max_bytes >= text.len() {
        return text.len();
    }
    let mut boundary = max_bytes;
    while boundary > 0 && !text.is_char_boundary(boundary) {
        boundary = boundary.saturating_sub(1);
    }
    boundary
}

struct BoundedByteCounter {
    written: usize,
    max_bytes: usize,
    exceeded: bool,
}

impl BoundedByteCounter {
    const fn new(max_bytes: usize) -> Self {
        Self {
            written: 0,
            max_bytes,
            exceeded: false,
        }
    }
}

impl io::Write for BoundedByteCounter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let Some(next) = self.written.checked_add(buf.len()) else {
            self.exceeded = true;
            return Err(io::Error::other("serialized byte limit exceeded"));
        };
        if next > self.max_bytes {
            self.exceeded = true;
            return Err(io::Error::other("serialized byte limit exceeded"));
        }
        self.written = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Return `true` iff compact UTF-8 JSON serialization of `value` fits within `max_bytes`
/// without allocating the serialized JSON string.
pub(crate) fn json_value_fits_within_bytes(value: &serde_json::Value, max_bytes: usize) -> bool {
    let mut counter = BoundedByteCounter::new(max_bytes);
    serde_json::to_writer(&mut counter, value).is_ok() && !counter.exceeded
}
