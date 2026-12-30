import os, re, time, concurrent.futures
import numpy as np
from PIL import Image
from frontier_image_router import generate_cloudflare_flux

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VID_DIR = os.path.join(BASE_DIR, "agent_outputs")
os.makedirs(VID_DIR, exist_ok=True)

def generate_ai_video(prompt: str) -> tuple[bool, str]:
    clean = re.sub(r"^(please\s+|can you\s+|could you\s+)?(make|create|generate|render|build)\s+(a\s+|an\s+)?(video|vid|vdo|vedio|reel|clip|animation|movie)\s*(of\s+|about\s+|on\s+)?", "", (prompt or "").strip(), flags=re.I).strip()
    subj = clean or (prompt or "cinematic scene").strip()
    scenes = [
        f"Wide establishing shot of {subj}, cinematic lighting, 4k ultra detailed",
        f"Dynamic medium action shot of {subj}, dramatic motion, sharp focus",
        f"Close-up detailed angle of {subj}, vivid colors, film grain",
        f"Epic finale panoramic view of {subj}, golden hour lighting, masterpiece"
    ]
    ts = int(time.time())
    frame_paths = [os.path.join(VID_DIR, f"vframe_{ts}_{i}.png") for i in range(4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(generate_cloudflare_flux, scenes[i], frame_paths[i]) for i in range(4)]
        results = [f.result() for f in futs]
    valid_imgs = []
    for i, (ok, _) in enumerate(results):
        if ok and os.path.exists(frame_paths[i]):
            valid_imgs.append(Image.open(frame_paths[i]).convert("RGB").resize((768, 432)))
    if not valid_imgs:
        return False, results[0][1] if results else "Video frame generation failed."
    while len(valid_imgs) < 4:
        valid_imgs.append(valid_imgs[-1])
    try:
        import cv2
        out_mp4 = os.path.join(VID_DIR, f"myai_video_{ts}.mp4")
        fps = 24
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (768, 432))
        arrays = [np.asarray(im, dtype=np.float32) for im in valid_imgs]
        for idx in range(len(arrays)):
            curr = arrays[idx]
            nxt = arrays[(idx + 1) % len(arrays)]
            for f in range(36):
                zoom = 1.0 + (0.06 * (f / 36.0))
                zh, zw = int(432 / zoom), int(768 / zoom)
                y0, x0 = (432 - zh) // 2, (768 - zw) // 2
                cropped = Image.fromarray(curr[y0:y0+zh, x0:x0+zw].astype(np.uint8)).resize((768, 432), Image.BILINEAR)
                frame_arr = np.asarray(cropped, dtype=np.float32)
                if f >= 24:
                    alpha = (f - 24) / 12.0
                    frame_arr = (1.0 - alpha) * frame_arr + alpha * nxt
                bgr = cv2.cvtColor(np.clip(frame_arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                writer.write(bgr)
        writer.release()
        return True, out_mp4
    except Exception as e:
        return False, f"Video encoder error: {e}"
