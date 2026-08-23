import struct

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

def s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

ALIGNMENT = 32

tensors_spec = [
    ("tiny.q4_0", [64], 2, 2 * 18),   # 64 elements = 2 Q4_0 blocks = 36 bytes
    ("tiny.f32", [8], 0, 8 * 4),      # 8 f32 values = 32 bytes
]

header = bytearray()
header += b"GGUF"
header += struct.pack("<I", 3)
header += struct.pack("<Q", len(tensors_spec))
header += struct.pack("<Q", 1)

header += s("general.alignment")
header += struct.pack("<I", GGUF_TYPE_UINT32)
header += struct.pack("<I", ALIGNMENT)

offset = 0
dir_entries = []
for name, dims, ggml_type, byte_len in tensors_spec:
    dir_entries.append((name, dims, ggml_type, offset))
    offset += byte_len
    if offset % ALIGNMENT != 0:
        offset += ALIGNMENT - (offset % ALIGNMENT)

for name, dims, ggml_type, off in dir_entries:
    header += s(name)
    header += struct.pack("<I", len(dims))
    for d in dims:
        header += struct.pack("<Q", d)
    header += struct.pack("<I", ggml_type)
    header += struct.pack("<Q", off)

pad = (-len(header)) % ALIGNMENT
header += b"\x00" * pad
data_section_start = len(header)

out = bytearray(header)
for (name, dims, ggml_type, byte_len), (_, _, _, off) in zip(tensors_spec, dir_entries):
    abs_off = data_section_start + off
    while len(out) < abs_off + byte_len:
        out.append(0)
    if ggml_type == 2:  # Q4_0: write a REAL scale + nibbles so dequant output is meaningful
        # block 0: scale=1.0 (f16 0x3C00), all nibbles 0x9A -> 2.0 / 1.0 pattern
        block0 = bytes([0x00, 0x3C]) + bytes([0x9A] * 16)
        # block 1: scale=0.5 (f16 0x3800), all nibbles 0x9A -> 1.0 / 0.5 pattern
        block1 = bytes([0x00, 0x38]) + bytes([0x9A] * 16)
        pattern = block0 + block1
    else:
        pattern = bytes([(i * 7 + 3) % 256 for i in range(byte_len)])
    out[abs_off:abs_off + byte_len] = pattern

with open("/home/claude/test_model_v2.gguf", "wb") as f:
    f.write(out)

print("wrote", len(out), "bytes, data section starts at", data_section_start)
