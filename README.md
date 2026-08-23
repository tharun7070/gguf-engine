# gguf-engine

A bare-metal **GGUF parser and Q4_0 quantized inference engine**, built from scratch in Rust — no ML frameworks (no Candle, Burn, ONNX Runtime, or `llama.cpp` bindings).

This project exists to understand *what's actually inside* a large language model weights file and how inference works at the byte/memory level, rather than calling into an existing library.

> ⚠️ Work in progress — see [Roadmap](#roadmap) for current status.

## Why this project

Most ML projects call an existing framework's API. This one doesn't. It:
- Memory-maps a multi-gigabyte model file and parses its binary layout by hand, byte offset by byte offset
- Implements the GGUF spec's metadata and tensor-directory format from the raw bytes up
- Will implement Q4_0 dequantization and matrix multiplication with hand-written kernels
- Uses plain, index-based `for`/`while` loops instead of heavy iterator chains, so every pointer/offset computation stays explicit and easy to step through in a debugger

## What is GGUF / Q4_0? (quick primer)

- **GGUF** is the binary file format `llama.cpp` (and the broader local-LLM ecosystem) uses to store model weights + metadata in a single self-describing file — magic bytes, version, key-value metadata, then a tensor directory, then the raw tensor data.
- **Q4_0** is a quantization scheme: instead of storing each weight as a 4-byte `f32`, weights are packed 32-at-a-time into "blocks" — each block has one shared `f16` scale factor and 16 bytes of 4-bit packed values (2 weights per byte). This cuts model size by ~8x at the cost of some precision.

Full spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md

## Current status

**Steps 1, 2 & 3 — full parsing pipeline plus real Q4_0 dequantization are complete and tested.**

The program currently:
1. Memory-maps a `.gguf` file (zero-copy — never reads the whole file into RAM)
2. Parses and validates the `GGUF` magic + version
3. Parses the metadata key-value store (all GGUF value types, including nested arrays)
4. Parses the full tensor directory (name, shape, dtype, relative data offset for every tensor)
5. Reads `general.alignment` from metadata (default 32) and computes the alignment-padded absolute offset where the tensor-data section begins
6. Slices each tensor's **real raw bytes** directly out of the mmap (zero-copy) using its type, shape, and offset, with bounds-checked errors on truncated/corrupt files
7. **Dequantizes Q4_0 tensors into real `f32` weight values** — unpacks the 4-bit nibbles, applies the per-block `f16` scale, and prints the first several actual numbers per tensor. Verified against hand-computed test vectors in `cargo test`, not just run-and-eyeball.

It does **not** yet do any matrix math — that's the next milestone (Step 4).

### Example output

```
mapped model.gguf (318 bytes)
GGUF header: version=3 tensor_count=3 metadata_kv_count=3

-- metadata (3 entries) --
  general.architecture = "llama"
  general.name = "tiny-test-model"
  llama.context_length = 4096

-- tensors (3 entries) --
  token_embd.weight       shape=[32000, 4096]  dtype=Q4_0  elements=131072000  data_offset=0
  blk.0.attn_q.weight     shape=[4096, 4096]   dtype=Q4_0  elements=16777216   data_offset=32
  output_norm.weight      shape=[4096]         dtype=F32   elements=4096       data_offset=64

end of tensor directory at file offset 318 (tensor data section follows, alignment-padded)
```

## Roadmap

- [x] **Step 1** — mmap the file, parse header + metadata KV store + tensor directory
- [x] **Step 2** — compute the alignment-padded tensor data section offset; slice real tensor bytes out of the mmap per tensor entry
- [x] **Step 3** — implement Q4_0 block dequantization (`f16 scale × (nibble − 8)` → `f32`), validated against hand-computed test vectors
- [ ] **Step 4** — basic matrix-vector multiplication against dequantized weights (starting with the embedding lookup)
- [ ] **Step 5** — build up the transformer: RMSNorm, self-attention with KV cache, feed-forward (SwiGLU), residual connections
- [ ] **Step 6** — token sampling (greedy → top-k/top-p) and a minimal generation loop producing actual text
- [ ] **Step 7** — performance pass (SIMD dequant/matmul kernels, multi-threading)

## Architecture notes

- **`memmap2`** — zero-copy file mapping. A 4GB model is never fully loaded into a `Vec<u8>`.
- **`byteorder`** — every multi-byte read is explicitly little-endian, since GGUF is LE on disk regardless of host CPU.
- **`half`** — Q4_0 block scales are stored as IEEE-754 `f16`; this crate provides the type and `f16 → f32` conversion.
- **No unsafe struct-transmute over mmap bytes** — even though `BlockQ4_0` mirrors the GGML C layout, dequantization reads every field by explicit byte index (`bytes[0]`, `bytes[1]`, ...) instead of casting `&[u8]` to `&[BlockQ4_0]`. mmap gives no alignment guarantee, and a tensor's file offset can land a 2-byte `f16` field on an odd address — casting would risk real undefined behavior on strict-alignment platforms. See the comment above `dequantize_q4_0_block` in `main.rs`.
- **No iterator chains for parsing/math** — plain `for i in 0..len` loops throughout, so byte offsets and array indices are always explicit and easy to trace/debug.
- **Custom `EngineError` enum** — every failure mode (bad magic, unsupported version, EOF, invalid UTF-8, unknown metadata type) carries the exact byte offset it failed at.

## Getting started

### Prerequisites
- Rust (stable), install via [rustup](https://rustup.rs)

### Build & run
```bash
git clone <your-repo-url>
cd gguf-engine
cargo build --release
cargo run --release -- /path/to/model.gguf
```

### Don't have a real GGUF file to test with?
You can download a small quantized model from [Hugging Face](https://huggingface.co/models?library=gguf) (search for a Q4_0 GGUF file), or write a short Python script that emits a synthetic file following the GGUF spec linked above — useful for testing the parser without downloading gigabytes of real weights.

## Project structure
```
gguf-engine/
├── Cargo.toml       # dependencies: memmap2, half, byteorder
└── src/
    └── main.rs      # mmap + header/metadata/tensor-directory parser
```

## References
- GGUF spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
- ggml (reference C implementation): https://github.com/ggerganov/ggml
- llama.cpp: https://github.com/ggerganov/llama.cpp

## License
MIT (or your preferred license — update this section)
