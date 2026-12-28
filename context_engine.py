import re
from collections import OrderedDict

_CTX_CACHE = OrderedDict()

_TYPO_MAP = {
    'helts': 'health', 'helt': 'health', 'benifita': 'benefits', 'benifit': 'benefits',
    'intemicy': 'intimacy', 'precutions': 'precautions', 'sexul': 'sexual',
    'advitrisiment': 'advertisement', 'advirtisiment': 'advertisement', 'addvitrisment': 'advertisement',
    'bantra': 'Bandra', 'cacr': 'car', 'sapret': 'separate', 'dary': 'dairy', 'shopm': 'shop',
    'nomber': 'number', 'condum': 'condom', 'igg': 'img'
}

def normalize_user_text(text: str) -> str:
    words = text.split()
    out = []
    for w in words:
        core = re.sub(r'[^A-Za-z0-9]', '', w).lower()
        if core in _TYPO_MAP:
            rep = _TYPO_MAP[core]
            out.append(rep.upper() if w.isupper() and len(w) > 2 else rep)
        else:
            out.append(w)
    return ' '.join(out)

_EDU_HEALTH_CUES = ('health', 'benefit', 'precaution', 'intimacy', 'hygiene', 'safety', 'what is', 'how to', 'explain', 'why ', 'symptom', 'disease', 'medicine', 'guide', 'tips', 'advice', 'code', 'python', 'write ', 'email', 'schedule')
_IMG_VERBS = ('generate', 'create', 'make', 'draw', 'paint', 'render', 'show me', 'pic', 'picture', 'img', 'image', 'photo', 'wallpaper', 'sketch', 'poster', 'banner', 'advertisement', '360', 'full view', 'all side', 'all sides')
_FOLLOWUP_CUES = ('should be', 'with number', 'train number', 'number plate', 'plate', 'full view', '360', 'all side', 'all sides', 'see that', 'same ', 'that ', 'this ', 'change ', 'make it', 'add ', 'remove ', 'side view', 'rear view', 'front view', 'separate', 'only car')

def _extract_visual_subject(text: str) -> str:
    s = normalize_user_text(text)
    s = re.sub(r'^(please|can you|could you|hey my ai|my ai|i wann|i want to|i want|want to|see)\s+', '', s.strip(), flags=re.I)
    s = re.sub(r'^(generate|create|make|draw|paint|render|show me)\s+(an?\s+)?(image|img|pic|picture|photo|wallpaper|sketch|illustration)?\s*(of\s+|ot\s+)?', '', s, flags=re.I)
    s = re.sub(r'(img|pic|picture|image|photo|make it img of this)', '', s, flags=re.I)
    return re.sub(r'\s+', ' ', s).strip(' ,.-')

def resolve_chat_and_image_context(prompt: str, history: list) -> tuple[bool, str]:
    p_norm = normalize_user_text(prompt.strip())
    p_low = p_norm.lower()
    hist = history or []

    # Always route educational / health / text questions to normal LLM chat (never false-refuse)
    if any(k in p_low for k in _EDU_HEALTH_CUES) and not any(v in p_low for v in ('poster', 'banner', 'advertisement', 'img', 'image', 'pic', 'picture', 'photo', 'draw', 'paint', 'render')):
        return False, p_norm

    recent_users = [normalize_user_text(str(m.get('content', '')).strip()) for m in hist[:-1] if m.get('role') == 'user' and m.get('content')]
    last_visual_subj = ''
    for u_msg in reversed(recent_users[-4:]):
        ul = u_msg.lower()
        if any(k in ul for k in _IMG_VERBS) and not any(e in ul for e in _EDU_HEALTH_CUES):
            cand = _extract_visual_subject(u_msg)
            if len(cand) > 2:
                last_visual_subj = cand
                break

    is_explicit_img = any(k in p_low for k in ('generate image', 'create image', 'make image', 'make img', 'create pic', 'make pic', 'draw ', 'paint ', 'render ', 'img of', 'pic of', 'picture of', 'photo of', 'poster', 'banner', 'advertisement', 'full view', '360 view', 'all side')) or bool(re.search(r'(img|pic|picture|image|photo)', p_low))
    is_followup_edit = bool(last_visual_subj) and any(c in p_low for c in _FOLLOWUP_CUES)

    if not (is_explicit_img or is_followup_edit):
        return False, p_norm

    curr_subj = _extract_visual_subject(p_norm)
    if 'separate' in p_low or 'only car' in p_low:
        merged = f'isolated single {curr_subj or last_visual_subj}, clean background, no other vehicles'
    elif last_visual_subj and is_followup_edit:
        merged = last_visual_subj if curr_subj.lower() in last_visual_subj.lower() else (f'{last_visual_subj}, {curr_subj}' if curr_subj else last_visual_subj)
    else:
        merged = curr_subj or last_visual_subj or p_norm

    if any(w in p_low for w in ('360', 'all side', 'all sides', 'every side')):
        merged = f'360-degree multi-angle turnaround view showing front, side, rear, and three-quarter views of {merged}'

    _CTX_CACHE[merged.lower()] = merged
    if len(_CTX_CACHE) > 256:
        _CTX_CACHE.popitem(last=False)

    return True, f'{merged}, highly detailed, sharp focus, professional graphic design and lighting'[:480]
