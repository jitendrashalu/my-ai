import os
import json
import urllib.request
import urllib.parse
import streamlit as st

def generate_aitoolkit_yaml(trigger_word: str, dataset_dir: str = "./dataset", steps: int = 1000, lr: float = 1e-4) -> str:
    return f"""job: extension
config:
  name: "{trigger_word}_flux_lora"
  process:
    - type: "sd_trainer"
      training_folder: "output"
      device: "cuda:0"
      trigger_word: "{trigger_word}"
      network:
        type: "lora"
        linear: 16
        linear_alpha: 16
      save:
        dtype: float16
        save_every: 250
      datasets:
        - folder_path: "{dataset_dir}"
          caption_ext: "txt"
          resolution: [512, 768, 1024]
      train:
        batch_size: 1
        steps: {steps}
        gradient_accumulation_steps: 1
        train_unet: true
        train_text_encoder: false
        lr: {lr}
        optimizer: "adamw8bit"
        dtype: "bf16"
      model:
        name_or_path: "black-forest-labs/FLUX.1-dev"
        is_flux: true
        quantize: true
"""

def generate_kohyass_toml(trigger_word: str, dataset_dir: str = "./dataset", epochs: int = 10) -> str:
    return f"""[general]
enable_bucket = true
resolution = "1024,1024"
train_data_dir = "{dataset_dir}"
output_dir = "./output/{trigger_word}_kohya"
output_name = "{trigger_word}_lora"

[training_arguments]
max_train_epochs = {epochs}
train_batch_size = 1
learning_rate = 1e-4
lr_scheduler = "cosine"
optimizer_type = "AdamW8bit"
mixed_precision = "bf16"
network_module = "networks.lora"
network_dim = 16
network_alpha = 16
save_every_n_epochs = 2
"""

def generate_onetrainer_json(trigger_word: str, dataset_dir: str = "./dataset", epochs: int = 20) -> str:
    cfg = {
        "training_method": "LORA",
        "model_type": "FLUX_DEV_1",
        "base_model_name": "black-forest-labs/FLUX.1-dev",
        "concept_file_name": dataset_dir,
        "output_model_destination": f"output/{trigger_word}_onetrainer.safetensors",
        "epochs": epochs,
        "batch_size": 1,
        "learning_rate": 0.0001,
        "optimizer": {"optimizer": "ADAMW_8BIT"},
        "lora_rank": 16,
        "lora_alpha": 16,
        "train_dtype": "BFLOAT_16",
    }
    return json.dumps(cfg, indent=2)

def search_civitai_models(query: str, limit: int = 5) -> list[dict]:
    q = urllib.parse.quote(query.strip() or "flux")
    url = f"https://civitai.com{q}&limit={limit}&sort=Most%20Downloaded"
    req = urllib.request.Request(url, headers={"User-Agent": "MyAI-Studio/1.0"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = []
    for item in data.get("items", []):
        versions = item.get("modelVersions", [])
        dl_url = versions[0].get("downloadUrl", "") if versions else ""
        base_model = versions[0].get("baseModel", "Unknown") if versions else "Unknown"
        results.append({
            "name": item.get("name", "Unnamed"),
            "type": item.get("type", "Model"),
            "base": base_model,
            "download_url": dl_url,
            "page_url": f"https://civitai.com{item.get('id', '')}",
        })
    return results

def run_replicate_prediction(prompt: str, model_version: str = "black-forest-labs/flux-schnell") -> str:
    token = os.environ.get("REPLICATE_API_TOKEN", "").strip()
    if not token:
        return "MISSING_TOKEN: Set REPLICATE_API_TOKEN in environment or sidebar to run Replicate cloud models."
    url = f"https://replicate.com{model_version}/predictions"
    payload = json.dumps({"input": {"prompt": prompt}}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Prefer": "wait",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out = data.get("output")
    if isinstance(out, list) and out:
        return out[0]
    return str(out or data.get("error", "Prediction queued."))

def get_alibaba_zimage_snippet(prompt: str) -> str:
    lines = [
        "# Alibaba Tongyi-MAI / Z-Image-Turbo (6B Distilled Fast Image Generator)",
        "import torch",
        "from diffusers import DiffusionPipeline",
        "",
        'pipe = DiffusionPipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16)',
        'pipe.to("cuda")',
        f'image = pipe(prompt="{prompt}", num_inference_steps=8, guidance_scale=0.0).images[0]',
        'image.save("z_image_output.png")',
    ]
    return "\n".join(lines)

def render_ai_studio_panel():
    with st.expander("??? AI Studio (LoRA, Civitai, Replicate, Z-Image)", expanded=False):
        tab = st.selectbox(
            "Select Tool",
            [
                "LoRA Trainers (AI-Toolkit / Kohya_ss / OneTrainer)",
                "Civitai Model & LoRA Search",
                "Replicate Cloud API",
                "Alibaba Z-Image (Tongyi-MAI)",
            ],
            key="ai_studio_tool_tab",
        )

        if "LoRA Trainers" in tab:
            trainer = st.radio("Trainer", ["AI-Toolkit (YAML)", "Kohya_ss (TOML)", "OneTrainer (JSON)"], horizontal=True, key="lora_trainer_pick")
            trig = st.text_input("Trigger Word", value="ohwx_style", key="lora_trig")
            steps = st.number_input("Steps / Epochs", min_value=5, max_value=10000, value=1000, key="lora_steps")
            if st.button("Generate Training Config", key="btn_gen_lora_cfg", use_container_width=True):
                if "AI-Toolkit" in trainer:
                    cfg_txt = generate_aitoolkit_yaml(trig, steps=int(steps))
                    fname = f"{trig}_aitoolkit.yaml"
                elif "Kohya_ss" in trainer:
                    cfg_txt = generate_kohyass_toml(trig, epochs=max(1, int(steps) // 100))
                    fname = f"{trig}_kohyass.toml"
                else:
                    cfg_txt = generate_onetrainer_json(trig, epochs=max(1, int(steps) // 50))
                    fname = f"{trig}_onetrainer.json"
                pathlib.Path(fname).write_text(cfg_txt, encoding="utf-8")
                st.success(f"Saved {fname} in project folder!")
                st.code(cfg_txt, language="yaml")

        elif "Civitai" in tab:
            cq = st.text_input("Search Civitai (LoRA / Checkpoint)", value="flux realism", key="civitai_q")
            if st.button("Search Civitai", key="btn_civitai_go", use_container_width=True):
                try:
                    hits = search_civitai_models(cq, limit=4)
                    for h in hits:
                        st.markdown(f"**{h['name']}** ({h['type']} ? {h['base']})")
                        st.caption(f"[Model Page]({h['page_url']}) | [Direct Download]({h['download_url']})")
                except Exception as e:
                    st.error(f"Civitai error: {e}")

        elif "Replicate" in tab:
            rep_key = st.text_input("Replicate API Token (r8_...)", type="password", key="rep_tok_in")
            if rep_key:
                os.environ["REPLICATE_API_TOKEN"] = rep_key.strip()
            rep_model = st.text_input("Model ID", value="black-forest-labs/flux-schnell", key="rep_mod_in")
            rep_prompt = st.text_input("Prompt", value="A cinematic elephant in misty jungle", key="rep_pr_in")
            if st.button("Run on Replicate", key="btn_rep_run", use_container_width=True):
                res = run_replicate_prediction(rep_prompt, rep_model)
                if res.startswith("http"):
                    st.image(res, use_container_width=True)
                else:
                    st.info(res)

        elif "Z-Image" in tab:
            z_prompt = st.text_input("Z-Image Prompt", value="Ultra-detailed elephant in misty jungle, 8k", key="zimg_pr")
            st.caption("Alibaba Tongyi-MAI/Z-Image-Turbo (6B single-stream DiT, 8-step fast generation)")
            st.code(get_alibaba_zimage_snippet(z_prompt), language="python")
