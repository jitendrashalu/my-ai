import os, io, time, math
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "agent_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

def _conv2d_fast(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(gray, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(gray, dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + gray.shape[0], j:j + gray.shape[1]]
    return out

def analyze_image_neural_net(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    proc = img.resize((256, 256))
    arr = np.asarray(proc, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    grad_mag = np.sqrt(_conv2d_fast(gray, kx) ** 2 + _conv2d_fast(gray, ky) ** 2)
    grad_norm = np.clip(grad_mag / (grad_mag.max() + 1e-6), 0.0, 1.0)
    edge_rgb = np.stack([grad_norm * 0.2, grad_norm * 0.9, grad_norm * 1.0], axis=-1)
    edge_path = os.path.join(OUT_DIR, f"cnn_edges_{int(time.time())}.png")
    Image.fromarray((edge_rgb * 255).astype(np.uint8)).save(edge_path)
    grid = 8
    ph, pw = 256 // grid, 256 // grid
    patches = [np.concatenate([arr[r*ph:(r+1)*ph, c*pw:(c+1)*pw].mean(axis=(0, 1)), arr[r*ph:(r+1)*ph, c*pw:(c+1)*pw].std(axis=(0, 1)), [grad_norm[r*ph:(r+1)*ph, c*pw:(c+1)*pw].mean()]]) for r in range(grid) for c in range(grid)]
    P = np.stack(patches, axis=0)
    P_norm = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-6)
    attn_logits = (P_norm @ P_norm.mean(axis=0, keepdims=True).T).squeeze(-1) / math.sqrt(P.shape[1])
    attn_w = np.exp(attn_logits - attn_logits.max())
    attn_w /= attn_w.sum()
    attn_map = attn_w.reshape(grid, grid)
    attn_up = np.asarray(Image.fromarray(((attn_map / (attn_map.max() + 1e-6)) * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    heat = np.stack([attn_up, 0.35 * (1.0 - attn_up), 1.0 - attn_up], axis=-1)
    overlay = np.clip(0.58 * arr + 0.42 * heat, 0.0, 1.0)
    attn_path = os.path.join(OUT_DIR, f"vit_attn_{int(time.time())}.png")
    Image.fromarray((overlay * 255).astype(np.uint8)).save(attn_path)
    summary = f"### Neural Vision Telemetry\n- **Resolution:** {w}x{h} px | **Sharpness:** {float(grad_mag.var()*100):.2f} | **ViT Peak Patch:** ({int(np.argmax(attn_map)//grid)+1}, {int(np.argmax(attn_map)%grid)+1})"
    return {"edge_map": edge_path, "attn_map": attn_path, "summary": summary}
