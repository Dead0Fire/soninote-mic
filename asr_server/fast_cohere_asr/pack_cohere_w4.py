"""Pack Cohere-Transcribe-2.0 Decoder into W4A16 (group_size=128) + W8 lm_head + FP16 cross KV projections."""
import json, os, struct, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

MODEL_DIR = Path(os.environ.get("COHERE_MODEL_DIR", str(Path.home() / "models" / "cohere-transcribe-2.0")))
OUT = Path(os.environ.get("COHERE_OUT_BIN", str(Path.home() / "fast-cohere-asr" / "cohere2_dec_w4.bin")))
GS = 128
HEADER_SIZE = 65536

t0 = time.time()
f = safe_open(str(MODEL_DIR / "model.safetensors"), framework="pt", device="cpu")
def get(k): return f.get_tensor(k)

meta = {"tensors": {}}
blobs = []
offset = HEADER_SIZE

def align64(n): return (n + 63) & ~63

def push(key, arr: np.ndarray, dtype_str: str):
    global offset
    raw = arr.tobytes()
    meta["tensors"][key] = {"offset": offset, "shape": list(arr.shape), "dtype": dtype_str, "nbytes": len(raw)}
    blobs.append(raw)
    pad = align64(len(raw)) - len(raw)
    if pad: blobs.append(b"\x00" * pad)
    offset += len(raw) + pad

def add_fp16(key, t: torch.Tensor):
    push(key, t.to(torch.float16).contiguous().numpy(), "f16")

def add_w8(key, t: torch.Tensor):
    w = t.to(torch.float32)
    sc = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / sc[:, None]).clamp(-127, 127).to(torch.int8).contiguous().numpy()
    push(key + ".q", q, "i8")
    push(key + ".s", sc.to(torch.float16).contiguous().numpy(), "f16")

def add_w4(key, t: torch.Tensor):
    w = t.to(torch.float32)
    N, K = w.shape
    assert K % GS == 0, f"{key}: K={K}"
    wg = w.view(N, K // GS, GS)
    sc = wg.abs().amax(dim=2).clamp(min=1e-8) / 7.0
    q = torch.round(wg / sc[:, :, None]).clamp(-7, 7).to(torch.int32) + 8
    q = q.view(N, K // 2, 2)
    packed = (q[:, :, 0] | (q[:, :, 1] << 4)).to(torch.uint8).contiguous().numpy()
    push(key + ".q4", packed, "u4")
    push(key + ".s", sc.to(torch.float16).contiguous().numpy(), "f16")

p = "transf_decoder._decoder"
emb = get(f"{p}.embedding.token_embedding.weight")
add_fp16("embed", emb)
add_w8("lm_head", emb)
add_fp16("enc_bridge", get(f"{p}.encoder_bridge.weight"))
add_fp16("final_norm", get(f"{p}.final_norm.weight"))

for i in range(8):
    lp = f"{p}.layers.{i}"
    add_fp16(f"L{i}.self_norm", get(f"{lp}.self_norm.weight"))
    add_fp16(f"L{i}.self_q_norm", get(f"{lp}.self_attention.q_norm.weight"))
    add_fp16(f"L{i}.self_k_norm", get(f"{lp}.self_attention.k_norm.weight"))
    qkv = torch.cat([
        get(f"{lp}.self_attention.q_proj.weight"),
        get(f"{lp}.self_attention.k_proj.weight"),
        get(f"{lp}.self_attention.v_proj.weight"),
    ], dim=0)
    add_w4(f"L{i}.self_qkv", qkv)
    add_w4(f"L{i}.self_o", get(f"{lp}.self_attention.o_proj.weight"))

    add_fp16(f"L{i}.cross_norm", get(f"{lp}.cross_norm.weight"))
    add_fp16(f"L{i}.cross_q_norm", get(f"{lp}.cross_attention.q_norm.weight"))
    add_fp16(f"L{i}.cross_k_norm", get(f"{lp}.cross_attention.k_norm.weight"))
    add_w4(f"L{i}.cross_q", get(f"{lp}.cross_attention.q_proj.weight"))
    add_fp16(f"L{i}.cross_k", get(f"{lp}.cross_attention.k_proj.weight"))
    add_fp16(f"L{i}.cross_v", get(f"{lp}.cross_attention.v_proj.weight"))
    add_w4(f"L{i}.cross_o", get(f"{lp}.cross_attention.o_proj.weight"))

    add_fp16(f"L{i}.ffn_norm", get(f"{lp}.ffn_norm.weight"))
    gu = torch.cat([
        get(f"{lp}.ffn.gate_proj.weight"),
        get(f"{lp}.ffn.up_proj.weight"),
    ], dim=0)
    add_w4(f"L{i}.ffn_gu", gu)
    add_w4(f"L{i}.ffn_down", get(f"{lp}.ffn.down_proj.weight"))

hdr = json.dumps(meta).encode("utf-8")
assert len(hdr) <= HEADER_SIZE - 8
with open(OUT, "wb") as out_f:
    out_f.write(b"FC2W")
    out_f.write(struct.pack("<I", len(hdr)))
    out_f.write(hdr)
    out_f.write(b"\x00" * (HEADER_SIZE - 8 - len(hdr)))
    for b in blobs:
        out_f.write(b)

print(f"Packed Cohere-2.0 Decoder W4 ({len(meta['tensors'])} tensors) -> {OUT} ({offset/1e6:.1f} MB) in {time.time()-t0:.2f}s")
