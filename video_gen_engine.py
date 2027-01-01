import os, re, time, concurrent.futures
import numpy as np
from PIL import Image
from frontier_image_router import generate_cloudflare_flux

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VID_DIR = os.path.join(BASE_DIR, "agent_outputs")
os.makedirs(VID_DIR, exist_ok=True)

def generate_ai_video(prompt: str) -> tuple[bool, str]:
    clean = re.sub(r"^(please\s+|can you\s+|could you\s+)?(make|mske|mak|create|generate|render|build)\s+(a\s+|an\s+)?(video|vid|vdo|vedio|reel|clip|animation|movie)\s*(of\s+|about\s+|on\s+)?", "", (prompt or "").strip(), flags=re.I).strip()
    subj = clean or (prompt or "cinematic scene").strip()
    scenes = [
        f"Wide establishing shot of {subj}, cinematic lighting, 4k ultra detailed",
        f"Dynamic medium action shot of {subj}, dramatic motion, sharp focus",
        f"Close-up detailed angle of {subj}, vivid colors, film look",
        f"Epic finale panoramic view of {subj}, golden lighting, masterpiece"
    ]
    ts = int(time.time())
    frame_paths = [os.path.join(VID_DIR, f"vframe_{ts}_{i}.png") for i in range(4)]
    results = []
    for i in range(3):
        results.append(generate_cloudflare_flux(scenes[i], frame_paths[i]))
        time.sleep(2.5)
    results.append(results[-1])
    valid_imgs = []
    for i, (ok, _) in enumerate(results):
        if ok and os.path.exists(frame_paths[i]):
            valid_imgs.append(Image.open(frame_paths[i]).convert("RGB").resize((640, 360)))
    if not valid_imgs:
        return False, results[0][1] if results else "Cloudflare image generator returned no frames."
    while len(valid_imgs) < 4:
        valid_imgs.append(valid_imgs[-1])
    arrays = [np.asarray(im, dtype=np.float32) for im in valid_imgs]
    pil_frames = []
    for idx in range(len(arrays)):
        curr = arrays[idx]
        nxt = arrays[(idx + 1) % len(arrays)]
        for f in range(18):
            zoom = 1.0 + (0.06 * (f / 18.0))
            zh, zw = int(360 / zoom), int(640 / zoom)
            y0, x0 = (360 - zh) // 2, (640 - zw) // 2
            cropped = Image.fromarray(curr[y0:y0+zh, x0:x0+zw].astype(np.uint8)).resize((640, 360), Image.BILINEAR)
            frame_arr = np.asarray(cropped, dtype=np.float32)
            if f >= 12:
                alpha = (f - 12) / 6.0
                frame_arr = (1.0 - alpha) * frame_arr + alpha * nxt
            pil_frames.append(Image.fromarray(np.clip(frame_arr, 0, 255).astype(np.uint8)))
    out_mp4 = os.path.join(VID_DIR, f"myai_video_{ts}.mp4")
    import subprocess, shutil
    ff = shutil.which("ffmpeg")
    if ff:
        w, h = 640, 352
        cmd = [ff, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "15", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4]
        p_ff = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for pf in pil_frames:
            p_ff.stdin.write(np.asarray(pf.resize((w, h))).tobytes())
        p_ff.stdin.close()
        p_ff.wait(timeout=30)
        if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 2048:
            return True, out_mp4
    out_webp = os.path.join(VID_DIR, f"myai_video_{ts}.webp")
    pil_frames[0].save(out_webp, save_all=True, append_images=pil_frames[1:], duration=65, loop=0)
    return True, out_webp

def generate_wan22_image_to_video(image_bytes: bytes, motion_prompt: str = "cinematic camera motion") -> tuple[bool, str]:
    import base64
    ts = int(time.time())
    out_mp4 = os.path.join(VID_DIR, f"wan22_i2v_{ts}.mp4")
    tok = os.getenv("HF_TOKEN", "").strip()
    if not tok:
        try:
            import streamlit as st
            tok = str(st.secrets.get("HF_TOKEN", "")).strip()
        except Exception:
            pass
    if tok:
        b64_img = base64.b64encode(image_bytes).decode("utf-8")
        for mdl in ("Wan-AI/Wan2.2-I2V-A14B", "Wan-AI/Wan2.2-I2V-14B"):
            url = f"https://router.huggingface.co/hf-inference/models/{mdl}"
            payload = {"inputs": b64_img, "parameters": {"prompt": motion_prompt}}
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    vdata = resp.read()
                if len(vdata) > 10000:
                    open(out_mp4, "wb").write(vdata)
                    return True, out_mp4
            except Exception:
                continue
    import io as _io
    im = Image.open(_io.BytesIO(image_bytes)).convert("RGB").resize((640, 360))
    arr = np.asarray(im, dtype=np.float32)
    frames = []
    for f in range(24):
        z = 1.0 + (0.08 * (f / 24.0))
        zh, zw = int(360 / z), int(640 / z)
        y0, x0 = (360 - zh) // 2, (640 - zw) // 2
        cr = Image.fromarray(arr[y0:y0+zh, x0:x0+zw].astype(np.uint8)).resize((640, 360), Image.BILINEAR)
        frames.append(cr)
    try:
        import imageio.v2 as iio
        w2 = iio.get_writer(out_mp4, fps=15, codec="libx264", pixelformat="yuv420p")
        for fr in frames: w2.append_data(np.asarray(fr))
        w2.close()
        return True, out_mp4
    except Exception:
        out_webp = os.path.join(VID_DIR, f"wan22_i2v_{ts}.webp")
        frames[0].save(out_webp, save_all=True, append_images=frames[1:], duration=60, loop=0)
        return True, out_webp