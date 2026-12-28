import json
import urllib.request
import urllib.parse
import streamlit as st

HF_API_BASE = "https://huggingface.co"

def fetch_tulu3_sft_samples(offset: int = 0, length: int = 10) -> list[dict]:
    """Fetches instruction-following SFT pairs from allenai/tulu-3-sft-mixture via HF Datasets Server or local datasets library."""
    try:
        from datasets import load_dataset
        ds = load_dataset("allenai/tulu-3-sft-mixture", split="train", streaming=True)
        samples = []
        for i, row in enumerate(ds):
            if i < offset:
                continue
            if len(samples) >= length:
                break
            samples.append({
                "id": row.get("id", f"tulu3_{i}"),
                "source": row.get("source", "tulu-3-sft-mixture"),
                "messages": row.get("messages", []),
            })
        return samples
    except Exception:
        # Lightweight zero-install REST fallback via Hugging Face Datasets Server API
        url = f"{HF_API_BASE}/rows?dataset=allenai%2Ftulu-3-sft-mixture&config=default&split=train&offset={offset}&length={length}"
        req = urllib.request.Request(url, headers={"User-Agent": "MyAI-DatasetHub/1.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [r["row"] for r in data.get("rows", [])]

def fetch_imagenet1k_samples(offset: int = 0, length: int = 8) -> list[dict]:
    """Fetches ImageNet-1k vision samples & 1000-class metadata (uses public enriched mirror if ILSVRC token is not set)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)
        items = []
        for i, row in enumerate(ds):
            if i < offset:
                continue
            if len(items) >= length:
                break
            items.append({
                "label": str(row.get("label", "")),
                "image": row.get("image"),
                "caption": f"ImageNet-1k Class {row.get('label', '')}",
            })
        return items
    except Exception:
        # Fallback to public enriched ImageNet-1k viewer endpoint (no gated token required for browsing)
        url = f"{HF_API_BASE}/rows?dataset=visual-layer%2Fimagenet-1k-vl-enriched&config=default&split=validation&offset={offset}&length={length}"
        req = urllib.request.Request(url, headers={"User-Agent": "MyAI-DatasetHub/1.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = []
        for r in data.get("rows", []):
            row = r.get("row", {})
            img_info = row.get("image", {})
            out.append({
                "label": str(row.get("label", "Unknown")),
                "image_url": img_info.get("src", "") if isinstance(img_info, dict) else "",
                "caption": row.get("caption_enriched", ""),
            })
        return out

def export_tulu3_sft_jsonl(count: int = 100, out_file: str = "tulu3_sft_subset.jsonl") -> int:
    rows = fetch_tulu3_sft_samples(offset=0, length=min(count, 100))
    with open(out_file, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)

def render_hf_datasets_panel():
    with st.expander("?? Datasets: T?lu-3 SFT & ImageNet-1k", expanded=False):
        ds_choice = st.selectbox(
            "Select Dataset",
            ["allenai/tulu-3-sft-mixture (939k SFT)", "ILSVRC/imagenet-1k (1,000 Vision Classes)"],
            key="hf_ds_select",
        )
        offset = st.number_input("Sample Offset", min_value=0, max_value=50000, value=0, step=5, key="hf_ds_offset")

        if "tulu-3" in ds_choice:
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Preview SFT", key="btn_tulu_prev", use_container_width=True):
                    try:
                        samples = fetch_tulu3_sft_samples(offset=int(offset), length=3)
                        for s in samples:
                            st.caption(f"Source: {s.get('source', 'tulu-3')}")
                            for m in s.get("messages", [])[:2]:
                                st.markdown(f"**{m.get('role','').title()}:** {str(m.get('content',''))[:180]}...")
                    except Exception as e:
                        st.error(f"Stream error: {e}")
            with c2:
                if st.button("Save JSONL", key="btn_tulu_save", use_container_width=True):
                    n = export_tulu3_sft_jsonl(100)
                    st.success(f"Saved {n} SFT pairs to tulu3_sft_subset.jsonl")
        else:
            if st.button("Preview ImageNet-1k", key="btn_imgnet_prev", use_container_width=True):
                try:
                    items = fetch_imagenet1k_samples(offset=int(offset), length=3)
                    for it in items:
                        st.markdown(f"**Class:** {it['label']}")
                        if it.get("image") is not None:
                            st.image(it["image"], caption=it.get("caption", ""), use_container_width=True)
                        elif it.get("image_url"):
                            st.image(it["image_url"], caption=it.get("caption", ""), use_container_width=True)
                except Exception as e:
                    st.error(f"ImageNet stream error: {e}")
