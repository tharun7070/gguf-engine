//! GGUF bare-metal parser — Step 1
//!
//! Scope for this step:
//!   1. mmap the file (zero-copy, no read_to_end of multi-GB weights).
//!   2. Parse the fixed 4+4 byte GGUF preamble (magic, version).
//!   3. Parse tensor_count / metadata_kv_count (width depends on version).
//!   4. Walk the metadata key-value store.
//!   5. Walk the tensor info directory and print name + shape + dtype.
//!
//! Explicitly OUT of scope for this step (coming later):
//!   - Locating/slicing the actual tensor data blobs.
//!   - Q4_0 dequantization / SIMD math.
//!   - Any inference graph execution.
//!
//! Wire format reference: GGUF is a flat, self-describing, little-endian
//! binary format. Every multi-byte integer and float on disk is LE
//! regardless of host CPU, so every read below goes through `byteorder`'s
//! explicit `_le` (LittleEndian) methods — never native-endian reads.

use byteorder::{LittleEndian, ReadBytesExt};
use half::f16;
use memmap2::Mmap;
use std::env;
use std::fmt;
use std::fs::File;
use std::io::{Cursor, Read};
use std::process;

// ---------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------

/// The 4 magic bytes on disk are the ASCII characters 'G','G','U','F'
/// at file offset [0..4). Read as a single little-endian u32, that is
/// 0x46554747 (note the byte order flips when you read it as one int:
/// byte0='G'=0x47, byte1='G'=0x47, byte2='U'=0x55, byte3='F'=0x46 ->
/// LE u32 = 0x46_55_47_47).
const GGUF_MAGIC: u32 = 0x4655_4747;

/// Number of quantized elements packed into a single Q4_0 block.
/// Each block holds 32 4-bit weights alongside one shared f16 scale.
const QK4_0: usize = 32;

// ---------------------------------------------------------------------
// Error handling
// ---------------------------------------------------------------------

#[derive(Debug)]
enum EngineError {
    Io(std::io::Error),
    /// The first 4 bytes didn't spell "GGUF".
    InvalidMagic { found: u32 },
    /// We only understand GGUF versions 1-3; bail loudly on anything else
    /// rather than silently misinterpreting the byte layout.
    UnsupportedVersion(u32),
    /// Ran off the end of the mapped region. Carries the byte offset we
    /// were at and how many more bytes the read needed, so a debugger
    /// can `xxd` straight to the failure point.
    UnexpectedEof {
        at_offset: usize,
        wanted_bytes: usize,
        file_len: usize,
    },
    InvalidUtf8 { at_offset: usize },
    UnsupportedMetadataType { type_id: u32, at_offset: usize },
    /// Tensor byte data doesn't match what its declared type/shape
    /// requires (e.g. a Q4_0 tensor whose byte length isn't a multiple
    /// of 18). Signals either a corrupt file or a bug in our own
    /// offset/length computation.
    MalformedTensorData(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Io(e) => write!(f, "I/O error: {e}"),
            EngineError::InvalidMagic { found } => write!(
                f,
                "not a GGUF file: expected magic 0x{GGUF_MAGIC:08X} at offset 0, found 0x{found:08X}"
            ),
            EngineError::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version: {v} (supported: 1, 2, 3)")
            }
            EngineError::UnexpectedEof {
                at_offset,
                wanted_bytes,
                file_len,
            } => write!(
                f,
                "unexpected EOF: needed {wanted_bytes} more byte(s) at offset {at_offset}, but mapped file is only {file_len} byte(s) long"
            ),
            EngineError::InvalidUtf8 { at_offset } => {
                write!(f, "invalid UTF-8 string starting near offset {at_offset}")
            }
            EngineError::UnsupportedMetadataType { type_id, at_offset } => write!(
                f,
                "unrecognized metadata value type id {type_id} at offset {at_offset}"
            ),
            EngineError::MalformedTensorData(detail) => {
                write!(f, "malformed tensor data: {detail}")
            }
        }
    }
}

impl std::error::Error for EngineError {}

impl From<std::io::Error> for EngineError {
    fn from(e: std::io::Error) -> Self {
        EngineError::Io(e)
    }
}

// ---------------------------------------------------------------------
// Byte-offset-explicit reader
// ---------------------------------------------------------------------
//
// We deliberately wrap `std::io::Cursor` instead of hand-rolling pointer
// arithmetic: Cursor already tracks a single `position` index for us,
// which is exactly the "index-based" access pattern we want, and it
// plugs directly into `byteorder`'s ReadBytesExt. Every read goes
// through `require()` first so we get a precise offset in the error
// instead of a bare "failed to fill whole buffer" panic.

struct GgufReader<'a> {
    cursor: Cursor<&'a [u8]>,
    file_len: usize,
}

impl<'a> GgufReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        GgufReader {
            file_len: data.len(),
            cursor: Cursor::new(data),
        }
    }

    /// Current absolute byte offset into the mapped file.
    fn offset(&self) -> usize {
        self.cursor.position() as usize
    }

    /// Bail early with a precise offset instead of letting byteorder's
    /// generic UnexpectedEof io::Error surface without file context.
    fn require(&self, n: usize) -> Result<(), EngineError> {
        let remaining = self.file_len - self.offset();
        if remaining < n {
            return Err(EngineError::UnexpectedEof {
                at_offset: self.offset(),
                wanted_bytes: n,
                file_len: self.file_len,
            });
        }
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, EngineError> {
        self.require(1)?;
        Ok(self.cursor.read_u8()?)
    }

    fn read_i8(&mut self) -> Result<i8, EngineError> {
        self.require(1)?;
        Ok(self.cursor.read_i8()?)
    }

    fn read_u16(&mut self) -> Result<u16, EngineError> {
        self.require(2)?;
        Ok(self.cursor.read_u16::<LittleEndian>()?)
    }

    fn read_i16(&mut self) -> Result<i16, EngineError> {
        self.require(2)?;
        Ok(self.cursor.read_i16::<LittleEndian>()?)
    }

    fn read_u32(&mut self) -> Result<u32, EngineError> {
        self.require(4)?;
        Ok(self.cursor.read_u32::<LittleEndian>()?)
    }

    fn read_i32(&mut self) -> Result<i32, EngineError> {
        self.require(4)?;
        Ok(self.cursor.read_i32::<LittleEndian>()?)
    }

    fn read_u64(&mut self) -> Result<u64, EngineError> {
        self.require(8)?;
        Ok(self.cursor.read_u64::<LittleEndian>()?)
    }

    fn read_i64(&mut self) -> Result<i64, EngineError> {
        self.require(8)?;
        Ok(self.cursor.read_i64::<LittleEndian>()?)
    }

    fn read_f32(&mut self) -> Result<f32, EngineError> {
        self.require(4)?;
        Ok(self.cursor.read_f32::<LittleEndian>()?)
    }

    fn read_f64(&mut self) -> Result<f64, EngineError> {
        self.require(8)?;
        Ok(self.cursor.read_f64::<LittleEndian>()?)
    }

    /// GGUF strings are: u64 byte-length prefix, followed by that many
    /// raw UTF-8 bytes. NOT null-terminated — the length prefix is
    /// authoritative, so we never scan for a `\0`.
    fn read_string(&mut self) -> Result<String, EngineError> {
        let len = self.read_u64()? as usize;
        let start_offset = self.offset();
        self.require(len)?;

        let mut buf = vec![0u8; len];
        self.cursor.read_exact(&mut buf)?;

        String::from_utf8(buf).map_err(|_| EngineError::InvalidUtf8 {
            at_offset: start_offset,
        })
    }
}

// ---------------------------------------------------------------------
// GGML tensor element type tags (subset relevant right now)
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    /// Brain-float16 — same 2-byte size as F16 but a different
    /// exponent/mantissa split (more exponent range, less precision).
    /// Common for tensors that aren't heavily quantized, like vision/
    /// audio projector weights (mmproj files) — you'll see this on
    /// multimodal models.
    BF16,
    /// Anything we haven't wired up yet (k-quants, IQ-quants, etc.).
    /// We keep the raw id around rather than erroring out, since this
    /// step only needs to print the directory, not dequantize it.
    Other(u32),
}

impl GgmlType {
    /// Mapping matches `enum ggml_type` in ggml.h. Only the values we
    /// care about right now get a named variant.
    fn from_u32(v: u32) -> Self {
        match v {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            30 => GgmlType::BF16,
            other => GgmlType::Other(other),
        }
    }
}

impl GgmlType {
    /// How many bytes on disk does `n_elements` of this type occupy?
    /// This is the piece of knowledge you need before you can slice a
    /// tensor's raw bytes out of the mmap.
    ///
    /// - F32 / F16 are simple: fixed bytes-per-element, no packing.
    /// - Q4_0 is block-based: elements are grouped into blocks of
    ///   QK4_0 (32), and each *whole* block costs 18 bytes on disk
    ///   (2-byte f16 scale + 16 bytes of packed nibbles), regardless of
    ///   how "full" the last block is — GGUF requires element counts to
    ///   be exact multiples of the block size, so there's no partial
    ///   block to worry about.
    /// - `Other(_)` types (k-quants etc.) aren't wired up yet — we
    ///   return `None` so callers can skip them safely instead of
    ///   computing a wrong length.
    fn byte_size(&self, n_elements: u64) -> Option<u64> {
        match self {
            GgmlType::F32 => Some(n_elements * 4),
            GgmlType::F16 => Some(n_elements * 2),
            GgmlType::BF16 => Some(n_elements * 2), // same width as F16
            GgmlType::Q4_0 => {
                let block_size = QK4_0 as u64;
                if n_elements % block_size != 0 {
                    // Malformed file — a Q4_0 tensor must be a whole
                    // number of blocks. Refuse to guess.
                    return None;
                }
                let n_blocks = n_elements / block_size;
                Some(n_blocks * 18) // 18 bytes per BlockQ4_0
            }
            GgmlType::Q8_0 => {
                // Q8_0 block: f16 scale (2 bytes) + 32 raw int8 values
                // (32 bytes) = 34 bytes per 32 elements. Included here
                // since it's a simple, common type — full dequant of it
                // isn't implemented yet, but size accounting is trivial.
                let block_size = 32u64;
                if n_elements % block_size != 0 {
                    return None;
                }
                let n_blocks = n_elements / block_size;
                Some(n_blocks * 34)
            }
            _ => None,
        }
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgmlType::F32 => write!(f, "F32"),
            GgmlType::F16 => write!(f, "F16"),
            GgmlType::BF16 => write!(f, "BF16"),
            GgmlType::Q4_0 => write!(f, "Q4_0"),
            GgmlType::Q4_1 => write!(f, "Q4_1"),
            GgmlType::Q5_0 => write!(f, "Q5_0"),
            GgmlType::Q5_1 => write!(f, "Q5_1"),
            GgmlType::Q8_0 => write!(f, "Q8_0"),
            GgmlType::Q8_1 => write!(f, "Q8_1"),
            GgmlType::Other(id) => write!(f, "type#{id}"),
        }
    }
}

// ---------------------------------------------------------------------
// Q4_0 block layout — matches the GGML C struct byte-for-byte
// ---------------------------------------------------------------------
//
//   typedef struct {
//       ggml_fp16_t d;          // 2 bytes: scale
//       uint8_t qs[QK4_0 / 2];  // 16 bytes: packed nibbles
//   } block_q4_0;               // total: 18 bytes
//
// Each byte in `qs` packs two signed 4-bit weights (low nibble = element
// i, high nibble = element i+16 in the GGML packing convention). The
// dequant math (nibble unpack + `d * (nibble - 8)`) is implemented just
// below `BlockQ4_0` in the "Step 3: Q4_0 dequantization" section.

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct BlockQ4_0 {
    d: f16,                // offset 0..2  : block scale factor
    qs: [u8; QK4_0 / 2],   // offset 2..18 : 16 bytes of packed 4-bit weights
}

// Compile-time guardrail: if this ever stops being 18 bytes (e.g. due to
// an errant repr or field reordering), fail the build immediately rather
// than silently misreading every block in every tensor.
const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 18);

// ---------------------------------------------------------------------
// Step 3: Q4_0 dequantization — turning packed 4-bit weights into f32
// ---------------------------------------------------------------------
//
// DESIGN NOTE — why we don't just transmute `&[u8]` into `&[BlockQ4_0]`:
//
// `BlockQ4_0` exists above matching the GGML C layout, and in principle
// you could `unsafe { std::slice::from_raw_parts(ptr as *const BlockQ4_0, n) }`
// straight over the mmap bytes. We deliberately don't. mmap gives you a
// byte slice with NO alignment guarantee — the OS maps pages, not
// 2-byte-aligned f16 fields. Reinterpreting arbitrary bytes as a struct
// containing a u16-sized field requires that field to sit on a 2-byte
// boundary, or it's undefined behavior on architectures that enforce
// alignment. Since a tensor's byte offset in the file can be odd
// relative to 2, this is a real correctness bug waiting to happen, not
// a theoretical one.
//
// Instead we read every field out by hand with explicit byte indexing
// (`bytes[0]`, `bytes[1]`, ...) — the same "index-based, byte-offset
// explicit" style as the rest of this codebase. It's a few more lines,
// and it is always correct regardless of alignment.

/// Dequantizes exactly one 18-byte Q4_0 block into 32 f32 weights.
///
/// Block layout (see `BlockQ4_0` above):
///   bytes[0..2]  -> f16 scale `d`
///   bytes[2..18] -> 16 bytes, each packing two 4-bit signed weights
///
/// GGML's nibble convention is NOT "byte i holds elements 2i and 2i+1".
/// It's split into two halves: the low nibble of byte i holds element i,
/// and the high nibble of byte i holds element i+16. So qs[0]'s low
/// nibble is weight 0, and qs[0]'s high nibble is weight 16 — not weight 1.
///
/// Each 4-bit nibble is an unsigned value 0..15 representing a signed
/// range of -8..7 (quantized weights are zero-centered), so the actual
/// dequantized value is `scale * (nibble - 8)`.
fn dequantize_q4_0_block(bytes: &[u8]) -> [f32; QK4_0] {
    debug_assert_eq!(bytes.len(), 18, "Q4_0 block must be exactly 18 bytes");

    // bytes[0..2]: f16 scale, little-endian.
    let scale_bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let scale: f32 = f16::from_bits(scale_bits).to_f32();

    let mut out = [0f32; QK4_0];

    // bytes[2..18]: 16 bytes, each holding 2 packed nibbles.
    for i in 0..16 {
        let packed = bytes[2 + i];

        let low_nibble = (packed & 0x0F) as i32; // bits 0..3
        let high_nibble = ((packed >> 4) & 0x0F) as i32; // bits 4..7

        // -8 recenters the unsigned 0..15 nibble to signed -8..7.
        out[i] = (low_nibble - 8) as f32 * scale; // element i
        out[i + 16] = (high_nibble - 8) as f32 * scale; // element i + 16
    }

    out
}

/// Dequantizes an entire Q4_0 tensor's raw bytes (as sliced by
/// `slice_tensor_data`) into a flat `Vec<f32>` of length
/// `(data.len() / 18) * 32`.
///
/// Errors if `data.len()` isn't a whole number of 18-byte blocks —
/// that would mean either a corrupt file or a bug upstream in how we
/// computed the tensor's byte length.
fn dequantize_q4_0(data: &[u8]) -> Result<Vec<f32>, EngineError> {
    if data.len() % 18 != 0 {
        return Err(EngineError::MalformedTensorData(format!(
            "Q4_0 tensor data length {} is not a multiple of 18 (block size)",
            data.len()
        )));
    }

    let n_blocks = data.len() / 18;
    let mut out = Vec::with_capacity(n_blocks * QK4_0);

    for b in 0..n_blocks {
        let block_start = b * 18;
        let block_bytes = &data[block_start..block_start + 18];
        let values = dequantize_q4_0_block(block_bytes);

        for i in 0..QK4_0 {
            out.push(values[i]);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod dequant_tests {
    use super::*;

    /// Hand-computed test vector — the whole point of this test is that
    /// you (or anyone reading this repo) can verify the expected numbers
    /// with a calculator, not just trust the code.
    ///
    /// Setup:
    ///   - scale = 1.0, encoded as f16 bits 0x3C00 (sign=0, exponent=15
    ///     (bias 15 -> 2^0), mantissa=0 -> exactly 1.0)
    ///   - every packed byte = 0x9A -> low nibble 0xA (10), high nibble
    ///     0x9 (9)
    ///
    /// Expected output:
    ///   - elements 0..16 (low nibbles)  = (10 - 8) * 1.0 = 2.0
    ///   - elements 16..32 (high nibbles) = (9 - 8) * 1.0 = 1.0
    #[test]
    fn test_dequantize_q4_0_known_values() {
        let mut block_bytes = vec![0u8; 18];
        block_bytes[0] = 0x00; // scale low byte
        block_bytes[1] = 0x3C; // scale high byte -> f16 1.0
        for i in 0..16 {
            block_bytes[2 + i] = 0x9A;
        }

        let result = dequantize_q4_0_block(&block_bytes);

        for i in 0..16 {
            assert!(
                (result[i] - 2.0).abs() < 1e-6,
                "element {i} expected 2.0, got {}",
                result[i]
            );
        }
        for i in 16..32 {
            assert!(
                (result[i] - 1.0).abs() < 1e-6,
                "element {i} expected 1.0, got {}",
                result[i]
            );
        }
    }

    /// Sanity check that a full-tensor helper matches the per-block one
    /// across multiple blocks (2 blocks here) and produces the right
    /// total length.
    #[test]
    fn test_dequantize_q4_0_multi_block() {
        let mut data = vec![0u8; 36]; // two blocks
        data[0] = 0x00;
        data[1] = 0x3C; // block 0 scale = 1.0
        for i in 0..16 {
            data[2 + i] = 0x9A;
        }
        data[18] = 0x00;
        data[19] = 0x40; // block 1 scale = 2.0 (f16 0x4000)
        for i in 0..16 {
            data[20 + i] = 0x9A;
        }

        let result = dequantize_q4_0(&data).expect("valid Q4_0 data");
        assert_eq!(result.len(), 64);

        // Block 0, scale 1.0: same expectation as the single-block test.
        assert!((result[0] - 2.0).abs() < 1e-6);
        assert!((result[16] - 1.0).abs() < 1e-6);

        // Block 1, scale 2.0: values double.
        assert!((result[32] - 4.0).abs() < 1e-6);
        assert!((result[48] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_dequantize_q4_0_rejects_bad_length() {
        let data = vec![0u8; 17]; // not a multiple of 18
        let result = dequantize_q4_0(&data);
        assert!(result.is_err());
    }
}

// ---------------------------------------------------------------------
// Metadata value model
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
enum GgufMetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl fmt::Display for GgufMetadataValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufMetadataValue::U8(v) => write!(f, "{v}"),
            GgufMetadataValue::I8(v) => write!(f, "{v}"),
            GgufMetadataValue::U16(v) => write!(f, "{v}"),
            GgufMetadataValue::I16(v) => write!(f, "{v}"),
            GgufMetadataValue::U32(v) => write!(f, "{v}"),
            GgufMetadataValue::I32(v) => write!(f, "{v}"),
            GgufMetadataValue::F32(v) => write!(f, "{v}"),
            GgufMetadataValue::Bool(v) => write!(f, "{v}"),
            GgufMetadataValue::String(v) => write!(f, "\"{v}\""),
            GgufMetadataValue::U64(v) => write!(f, "{v}"),
            GgufMetadataValue::I64(v) => write!(f, "{v}"),
            GgufMetadataValue::F64(v) => write!(f, "{v}"),
            GgufMetadataValue::Array(items) => {
                // Truncate long arrays (e.g. tokenizer vocab lists with
                // 32k+ entries) so the console isn't flooded.
                const MAX_SHOWN: usize = 6;
                write!(f, "[")?;
                let shown = if items.len() < MAX_SHOWN {
                    items.len()
                } else {
                    MAX_SHOWN
                };
                for i in 0..shown {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", items[i])?;
                }
                if items.len() > shown {
                    write!(f, ", ... ({} total)", items.len())?;
                }
                write!(f, "]")
            }
        }
    }
}

/// GGUF metadata value type tags. These are fixed by the spec — do not
/// reorder.
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

/// Reads one metadata value given its already-parsed type tag.
/// Recurses for GGUF_TYPE_ARRAY (array-of-arrays is legal per spec,
/// though not common in practice).
fn read_metadata_value(
    reader: &mut GgufReader,
    type_id: u32,
) -> Result<GgufMetadataValue, EngineError> {
    match type_id {
        GGUF_TYPE_UINT8 => Ok(GgufMetadataValue::U8(reader.read_u8()?)),
        GGUF_TYPE_INT8 => Ok(GgufMetadataValue::I8(reader.read_i8()?)),
        GGUF_TYPE_UINT16 => Ok(GgufMetadataValue::U16(reader.read_u16()?)),
        GGUF_TYPE_INT16 => Ok(GgufMetadataValue::I16(reader.read_i16()?)),
        GGUF_TYPE_UINT32 => Ok(GgufMetadataValue::U32(reader.read_u32()?)),
        GGUF_TYPE_INT32 => Ok(GgufMetadataValue::I32(reader.read_i32()?)),
        GGUF_TYPE_FLOAT32 => Ok(GgufMetadataValue::F32(reader.read_f32()?)),
        // Bool is stored as a single byte, 0x00 or 0x01.
        GGUF_TYPE_BOOL => Ok(GgufMetadataValue::Bool(reader.read_u8()? != 0)),
        GGUF_TYPE_STRING => Ok(GgufMetadataValue::String(reader.read_string()?)),
        GGUF_TYPE_UINT64 => Ok(GgufMetadataValue::U64(reader.read_u64()?)),
        GGUF_TYPE_INT64 => Ok(GgufMetadataValue::I64(reader.read_i64()?)),
        GGUF_TYPE_FLOAT64 => Ok(GgufMetadataValue::F64(reader.read_f64()?)),
        GGUF_TYPE_ARRAY => {
            // Array layout: u32 element-type-tag, u64 element-count,
            // then that many values of the element type back-to-back.
            let elem_type = reader.read_u32()?;
            let count = reader.read_u64()?;
            let mut items = Vec::with_capacity(count as usize);
            for _ in 0..count {
                items.push(read_metadata_value(reader, elem_type)?);
            }
            Ok(GgufMetadataValue::Array(items))
        }
        other => Err(EngineError::UnsupportedMetadataType {
            type_id: other,
            at_offset: reader.offset(),
        }),
    }
}

// ---------------------------------------------------------------------
// Header + tensor directory
// ---------------------------------------------------------------------

// `magic` and `n_dims` below are part of the on-disk spec and are kept
// on the struct for fidelity / future debug output, even though this
// step's print loop doesn't display them directly (shape length already
// implies n_dims). Silence dead_code rather than deleting spec fields.
#[allow(dead_code)]
#[derive(Debug)]
struct GgufHeader {
    magic: u32,
    version: u32,
    tensor_count: u64,
    metadata_kv_count: u64,
}

#[allow(dead_code)]
#[derive(Debug)]
struct GgufTensorInfo {
    name: String,
    n_dims: u32,
    /// Element counts per dimension, GGML order (fastest-varying first).
    dims: Vec<u64>,
    ggml_type: GgmlType,
    /// Byte offset of this tensor's data, relative to the start of the
    /// tensor-data section (i.e. NOT an absolute file offset yet — that
    /// requires the alignment-padded base offset, which Step 2 will
    /// compute when it starts slicing real tensor bytes out of the mmap).
    offset: u64,
}

impl GgufTensorInfo {
    fn element_count(&self) -> u64 {
        let mut total: u64 = 1;
        for i in 0..self.dims.len() {
            total *= self.dims[i];
        }
        total
    }
}

/// Parses the fixed preamble: magic + version, then the version-dependent
/// width of tensor_count / metadata_kv_count.
///
/// GGUF v1 stored these two counts as u32. GGUF v2+ widened them to u64
/// to support models with >4B tensors' worth of metadata entries /
/// billions of tensors. We branch on `version` so both are readable.
fn parse_header(reader: &mut GgufReader) -> Result<GgufHeader, EngineError> {
    // Bytes [0..4): magic
    let magic = reader.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(EngineError::InvalidMagic { found: magic });
    }

    // Bytes [4..8): version
    let version = reader.read_u32()?;
    if version == 0 || version > 3 {
        return Err(EngineError::UnsupportedVersion(version));
    }

    // Bytes [8..) : tensor_count, then metadata_kv_count.
    // Width depends on version, per above.
    let (tensor_count, metadata_kv_count) = if version == 1 {
        let tc = reader.read_u32()? as u64; // [8..12)
        let mc = reader.read_u32()? as u64; // [12..16)
        (tc, mc)
    } else {
        let tc = reader.read_u64()?; // [8..16)
        let mc = reader.read_u64()?; // [16..24)
        (tc, mc)
    };

    Ok(GgufHeader {
        magic,
        version,
        tensor_count,
        metadata_kv_count,
    })
}

/// Walks `metadata_kv_count` key/value entries. Each entry is:
///   string  key
///   u32     value_type
///   <value> payload, shape determined by value_type
fn parse_metadata(
    reader: &mut GgufReader,
    count: u64,
) -> Result<Vec<(String, GgufMetadataValue)>, EngineError> {
    let mut entries = Vec::with_capacity(count as usize);

    let mut i: u64 = 0;
    while i < count {
        let key = reader.read_string()?;
        let type_id = reader.read_u32()?;
        let value = read_metadata_value(reader, type_id)?;
        entries.push((key, value));
        i += 1;
    }

    Ok(entries)
}

/// Walks `tensor_count` tensor-info records. Each entry is:
///   string  name
///   u32     n_dimensions
///   u64[n_dimensions]  dimensions
///   u32     ggml_type
///   u64     offset (into the tensor-data section, alignment-padded)
fn parse_tensor_directory(
    reader: &mut GgufReader,
    count: u64,
) -> Result<Vec<GgufTensorInfo>, EngineError> {
    let mut tensors = Vec::with_capacity(count as usize);

    for _ in 0..count {
        let name = reader.read_string()?;
        let n_dims = reader.read_u32()?;

        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(reader.read_u64()?);
        }

        let raw_type = reader.read_u32()?;
        let ggml_type = GgmlType::from_u32(raw_type);
        let offset = reader.read_u64()?;

        tensors.push(GgufTensorInfo {
            name,
            n_dims,
            dims,
            ggml_type,
            offset,
        });
    }

    Ok(tensors)
}

// ---------------------------------------------------------------------
// Step 2: locating and slicing real tensor data out of the mmap
// ---------------------------------------------------------------------

/// Rounds `offset` up to the next multiple of `alignment`.
/// GGUF pads the start of the tensor-data section (and each tensor's
/// offset within it) up to `general.alignment` bytes (default 32) so
/// that tensors land on cache/SIMD-friendly boundaries.
///
/// Example: align_up(318, 32) -> 320  (rounds 318 up to the next
/// multiple of 32).
fn align_up(offset: usize, alignment: usize) -> usize {
    if alignment == 0 {
        return offset;
    }
    (offset + alignment - 1) / alignment * alignment
}

/// Looks up `general.alignment` in the parsed metadata, defaulting to
/// 32 (the GGUF spec's default) if it's absent. Plain index-based scan
/// rather than a HashMap — this only runs once, so O(n) is fine and
/// keeps things simple.
fn find_alignment(metadata: &[(String, GgufMetadataValue)]) -> u64 {
    const DEFAULT_ALIGNMENT: u64 = 32;
    for i in 0..metadata.len() {
        let (key, value) = &metadata[i];
        if key == "general.alignment" {
            return match value {
                GgufMetadataValue::U32(v) => *v as u64,
                GgufMetadataValue::U64(v) => *v,
                GgufMetadataValue::I32(v) => *v as u64,
                _ => DEFAULT_ALIGNMENT,
            };
        }
    }
    DEFAULT_ALIGNMENT
}

/// A tensor's actual raw bytes, sliced directly out of the mmap.
/// Borrows from the mmap (`data: &'a [u8]`) — zero-copy, no allocation.
#[allow(dead_code)]
struct TensorView<'a> {
    name: &'a str,
    ggml_type: GgmlType,
    dims: &'a [u64],
    /// Raw on-disk bytes for this tensor only. For Q4_0 tensors this is
    /// `n_blocks * 18` bytes and can be reinterpreted as `&[BlockQ4_0]`
    /// once we get to Step 3's dequant code.
    data: &'a [u8],
}

/// Given the full mmap and one tensor's directory entry, computes the
/// tensor's absolute file offset and slices out exactly its bytes.
///
/// `data_section_start` is the alignment-padded absolute offset where
/// the tensor-data section begins (computed once, right after the
/// tensor directory). Each tensor's `offset` field (from the directory)
/// is *relative* to that point, not to the start of the file.
fn slice_tensor_data<'a>(
    file_data: &'a [u8],
    data_section_start: usize,
    tensor: &'a GgufTensorInfo,
) -> Result<TensorView<'a>, EngineError> {
    let absolute_offset = data_section_start + tensor.offset as usize;

    let byte_len = tensor
        .ggml_type
        .byte_size(tensor.element_count())
        .ok_or_else(|| EngineError::UnsupportedMetadataType {
            // Reusing this variant as a generic "don't know how to size
            // this type yet" signal, tagged with the ggml type id isn't
            // available here directly, so we surface offset context
            // instead — good enough for a Step 2 diagnostic.
            type_id: 0,
            at_offset: absolute_offset,
        })?;

    if absolute_offset + (byte_len as usize) > file_data.len() {
        return Err(EngineError::UnexpectedEof {
            at_offset: absolute_offset,
            wanted_bytes: byte_len as usize,
            file_len: file_data.len(),
        });
    }

    let slice = &file_data[absolute_offset..absolute_offset + byte_len as usize];

    Ok(TensorView {
        name: &tensor.name,
        ggml_type: tensor.ggml_type,
        dims: &tensor.dims,
        data: slice,
    })
}

/// Prints the first `n` bytes of a slice as hex, e.g. "4A 3F 00 12 ..."
/// Small debugging aid so you can visually sanity-check that we landed
/// on real weight bytes and not padding/garbage.
fn hex_preview(bytes: &[u8], n: usize) -> String {
    let mut s = String::new();
    let shown = if bytes.len() < n { bytes.len() } else { n };
    for i in 0..shown {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{:02X}", bytes[i]));
    }
    if bytes.len() > shown {
        s.push_str(" ...");
    }
    s
}

// ---------------------------------------------------------------------
// main
// ---------------------------------------------------------------------

fn run() -> Result<(), EngineError> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <path-to-model.gguf>", args[0]);
        process::exit(2);
    }
    let path = &args[1];

    // --- mmap the file: zero-copy, OS handles paging. We never call
    // read_to_end() here; for a 7B-parameter Q4_0 model that's ~4GB we'd
    // rather let the kernel page it in on demand.
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let data: &[u8] = &mmap;

    println!("mapped {} ({} bytes)", path, data.len());

    let mut reader = GgufReader::new(data);

    // --- Header ---
    let header = parse_header(&mut reader)?;
    println!(
        "GGUF header: version={} tensor_count={} metadata_kv_count={}",
        header.version, header.tensor_count, header.metadata_kv_count
    );

    // --- Metadata KV store ---
    let metadata = parse_metadata(&mut reader, header.metadata_kv_count)?;
    println!("\n-- metadata ({} entries) --", metadata.len());
    for i in 0..metadata.len() {
        let (key, value) = &metadata[i];
        println!("  {key} = {value}");
    }

    // --- Tensor directory ---
    let tensors = parse_tensor_directory(&mut reader, header.tensor_count)?;
    println!("\n-- tensors ({} entries) --", tensors.len());
    for i in 0..tensors.len() {
        let t = &tensors[i];

        // Render shape as e.g. [4096, 4096] using an index loop rather
        // than `dims.iter().map(...).join(...)`.
        let mut shape_str = String::from("[");
        for d in 0..t.dims.len() {
            if d > 0 {
                shape_str.push_str(", ");
            }
            shape_str.push_str(&t.dims[d].to_string());
        }
        shape_str.push(']');

        println!(
            "  {:<40} shape={:<20} dtype={:<8} elements={:<12} data_offset={}",
            t.name,
            shape_str,
            t.ggml_type.to_string(),
            t.element_count(),
            t.offset
        );

        // Sanity note (informational only): Q4_0 tensors must have an
        // element count that's a multiple of QK4_0, since weights are
        // packed in fixed-size 32-element blocks with no partial block.
        if t.ggml_type == GgmlType::Q4_0 && t.element_count() % QK4_0 as u64 != 0 {
            eprintln!(
                "    warning: {} is Q4_0 but element_count {} is not a multiple of {}",
                t.name,
                t.element_count(),
                QK4_0
            );
        }
    }

    // --- Step 2: locate + slice real tensor data ---
    let alignment = find_alignment(&metadata);
    let data_section_start = align_up(reader.offset(), alignment as usize);

    println!(
        "\nend of tensor directory at file offset {} -> data section starts at {} (alignment={})",
        reader.offset(),
        data_section_start,
        alignment
    );

    println!("\n-- tensor data (sliced from mmap) --");
    for i in 0..tensors.len() {
        let t = &tensors[i];
        match slice_tensor_data(data, data_section_start, t) {
            Ok(view) => {
                println!(
                    "  {:<40} {} bytes at absolute offset {}  first bytes: {}",
                    view.name,
                    view.data.len(),
                    data_section_start + t.offset as usize,
                    hex_preview(view.data, 8)
                );

                // Step 3: for Q4_0 tensors, actually dequantize and show
                // the first handful of real f32 weight values — this is
                // the first point in the pipeline where we're looking at
                // genuine model numbers instead of raw bytes.
                if view.ggml_type == GgmlType::Q4_0 {
                    match dequantize_q4_0(view.data) {
                        Ok(values) => {
                            print!("    dequantized (first 8 of {}): [", values.len());
                            let shown = if values.len() < 8 { values.len() } else { 8 };
                            for j in 0..shown {
                                if j > 0 {
                                    print!(", ");
                                }
                                print!("{:.4}", values[j]);
                            }
                            println!(", ...]");
                        }
                        Err(e) => {
                            println!("    <dequant failed: {e}>");
                        }
                    }
                }
            }
            Err(e) => {
                // Don't abort the whole run over one tensor — report and
                // keep going, since a k-quant type we don't size yet
                // shouldn't block inspecting the rest of the file.
                println!("  {:<40} <could not slice: {}>", t.name, e);
            }
        }
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
