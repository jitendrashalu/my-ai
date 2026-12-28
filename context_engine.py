import re
from collections import OrderedDict

_CTX_CACHE = OrderedDict()

_IMG_VERBS = ('generate', 'create', 'make', 'draw', 'paint', 'render', 'show me', 'pic', 'picture', 'img', 'image', 'photo', 'wallpaper', 'sketch', '360', 'full view', 'all side', 'all sides', 'side view', 'front view', 'back view')
_FOLLOWUP_CUES = ('should be', 'with number', 'train number', 'number plate', 'plate', 'full view', '360', 'all side', 'all sides', 'see that', 'same ', 'that ', 'this ', 'change ', 'make it', 'add ', 'remove ', 'side view', 'rear view', 'front view', 'top view', 'different angle')

def _extract_visual_subject(text: str) -> str:
    s = re.sub(r'^(please|can you|could you|hey my ai|my ai|i wann|i want to|want to|see)\s+', '', text.strip(), flags=re.I)
    s = re.sub(r'^(generate|create|make|draw|paint|render|show me)\s+(an?\s+)?(image|img|pic|picture|photo|wallpaper|sketch|illustration)?\s*(of\s+|ot\s+)?', '', s, flags=re.I)
    s = re.sub(r'(img|pic|picture|image|photo|make it img ot his|make it img of this)', '', s, flags=re.I)
    return re.sub(r'\s+', ' ', s).strip(' ,.-')

def resolve_chat_and_image_context(prompt: str, history: list) -> tuple[bool, str]:
    p_clean = prompt.strip()
    p_low = p_clean.lower()
    hist = history or []
    recent_users = [str(m.get('content', '')).strip() for m in hist[:-1] if m.get('role') == 'user' and m.get('content')]
    recent_asst = [str(m.get('content', '')).strip() for m in hist[:-1] if m.get('role') == 'assistant' and m.get('content')]

    # Check if recent turns in this same chat were image requests
    last_visual_subj = ''
    for u_msg in reversed(recent_users[-5:]):
        ul = u_msg.lower()
        if any(k in ul for k in _IMG_VERBS):
            cand = _extract_visual_subject(u_msg)
            if len(cand) > 2:
                last_visual_subj = cand
                break

    # Also check if assistant just generated an image in the previous turn
    prev_was_img = bool(recent_asst and ('generated' in recent_asst[-1].lower() and 'image' in recent_asst[-1].lower()))

    is_explicit_img = any(k in p_low for k in ('generate image', 'create image', 'make image', 'make img', 'create pic', 'make pic', 'draw ', 'paint ', 'render ', 'img of', 'pic of', 'picture of', 'photo of', 'full view', '360 view', 'all side'))
    is_followup_edit = (bool(last_visual_subj) or prev_was_img) and (any(c in p_low for c in _FOLLOWUP_CUES) or len(p_clean.split()) <= 8)

    if not (is_explicit_img or is_followup_edit):
        return False, p_clean

    curr_subj = _extract_visual_subject(p_clean)
    # Merge prior subject + details (like license plates, train numbers, or 360 angles) when current turn is a refinement
    if last_visual_subj and (is_followup_edit or len(curr_subj.split()) <= 5):
        # Avoid duplicating words already in last_visual_subj
        if curr_subj.lower() in last_visual_subj.lower():
            merged = last_visual_subj
        elif last_visual_subj.lower() in curr_subj.lower():
            merged = curr_subj
        else:
            merged = f'{last_visual_subj}, {curr_subj}' if curr_subj else last_visual_subj
    else:
        merged = curr_subj or last_visual_subj or p_clean

    # Expand 360 / all-sides requests into a multi-angle turnaround sheet so FLUX shows every side
    if any(w in p_low for w in ('360', 'all side', 'all sides', 'every side')):
        merged = f'360-degree multi-angle turnaround view showing front, side, rear, and three-quarter perspectives of {merged}'

    cache_key = merged.lower()
    _CTX_CACHE[cache_key] = merged
    if len(_CTX_CACHE) > 256:
        _CTX_CACHE.popitem(last=False)

    final_flux_prompt = f'{merged}, highly detailed, sharp focus, realistic lighting, crisp visible text and numbers'
    return True, final_flux_prompt
