import json
import sqlite3
from datetime import datetime, timezone
import streamlit as st

RLHF_DB = "rlhf_feedback.db"

def init_rlhf_db():
    with sqlite3.connect(RLHF_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback_pairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                rating INTEGER NOT NULL,
                better_response TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)

def log_human_feedback(prompt: str, response: str, rating: int, better_response: str = ""):
    init_rlhf_db()
    user = st.session_state.get("current_user")
    uid = str(user["id"]) if user else "guest"
    with sqlite3.connect(RLHF_DB) as conn:
        conn.execute(
            "INSERT INTO feedback_pairs (user_id, prompt, response, rating, better_response, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (uid, prompt, response, rating, better_response, datetime.now(timezone.utc).isoformat()),
        )

def get_rlhf_policy_hint() -> str:
    """Injects learned human preference patterns into the system prompt for immediate online alignment."""
    init_rlhf_db()
    with sqlite3.connect(RLHF_DB) as conn:
        good = conn.execute("SELECT prompt, response FROM feedback_pairs WHERE rating = 1 ORDER BY id DESC LIMIT 3").fetchall()
        bad = conn.execute("SELECT prompt, better_response FROM feedback_pairs WHERE rating = -1 AND better_response != '' ORDER BY id DESC LIMIT 3").fetchall()
    hints = []
    if bad:
        hints.append("Human-corrected preferred style examples: " + " | ".join(f"Q: {p[:80]} -> Preferred: {b[:140]}" for p, b in bad))
    if good:
        hints.append("Highly rated response patterns: " + " | ".join(f"Q: {p[:80]} -> Good: {r[:120]}" for p, r in good))
    return "\n".join(hints)

def export_dpo_dataset(out_path: str = "rlhf_dpo_dataset.jsonl") -> int:
    """Exports preference pairs in standard HuggingFace TRL DPO format (prompt, chosen, rejected)."""
    init_rlhf_db()
    with sqlite3.connect(RLHF_DB) as conn:
        rows = conn.execute(
            "SELECT prompt, response, rating, better_response FROM feedback_pairs ORDER BY id ASC"
        ).fetchall()
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for prompt, response, rating, better in rows:
            if rating == -1 and better.strip():
                record = {"prompt": prompt, "chosen": better.strip(), "rejected": response}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
            elif rating == 1:
                record = {"prompt": prompt, "chosen": response, "rejected": ""}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count

def render_feedback_bar(msg_idx: int, prompt: str, response: str):
    init_rlhf_db()
    fb_key = f"rlhf_voted_{msg_idx}"
    if st.session_state.get(fb_key):
        st.caption(f"? RLHF Feedback recorded ({st.session_state[fb_key]})")
        return

    c1, c2, c3 = st.columns([1, 1, 8])
    with c1:
        if st.button("??", key=f"up_{msg_idx}", help="Good response (Reward +1)"):
            log_human_feedback(prompt, response, 1)
            st.session_state[fb_key] = "+1 Reward"
            st.rerun()
    with c2:
        if st.button("??", key=f"dn_{msg_idx}", help="Needs improvement (Reward -1)"):
            st.session_state[f"rlhf_edit_{msg_idx}"] = True
            st.rerun()

    if st.session_state.get(f"rlhf_edit_{msg_idx}"):
        better = st.text_area("Provide the ideal response (creates a DPO chosen/rejected training pair):", key=f"better_{msg_idx}", height=90)
        if st.button("Submit RLHF Correction", key=f"sub_fb_{msg_idx}", type="primary"):
            log_human_feedback(prompt, response, -1, better)
            st.session_state[fb_key] = "-1 Reward + DPO Pair Saved"
            st.session_state[f"rlhf_edit_{msg_idx}"] = False
            st.rerun()
