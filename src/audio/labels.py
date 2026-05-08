from typing import Dict, List

# Maps YAMNet display_name substrings to behavioral categories.
# India-specific sounds are included under their closest AudioSet category.
CATEGORY_MAP: Dict[str, List[str]] = {
    "high_impact": [
        "Gunshot", "Gun", "Explosion", "Blast", "Glass", "Alarm", "Siren",
        "Scream", "Smoke detector", "Fire alarm", "Fireworks", "Cracker",
    ],
    "social": [
        "Laughter", "Applause", "Cheering", "Crying", "Sobbing", "Crowd",
        "Clapping", "Singing", "Chanting",
    ],
    "interactive": [
        "Doorbell", "Knock", "Dog", "Cat", "Bark", "Meow", "Phone",
        "Bell", "Whistle", "Horn",
    ],
    "ambient": [
        "Music", "Rain", "Thunder", "Wind", "Traffic", "Engine", "Noise",
        "Background", "Silence", "Breathing", "Drum", "Tabla", "Dhol",
    ],
}

# CC text labels, including India-regional content categories.
CC_TEXT_MAP: Dict[str, str] = {
    "Gunshot": "[gunshot]",
    "Gun": "[gunshot]",
    "Explosion": "[explosion]",
    "Blast": "[explosion]",
    "Glass": "[glass breaking]",
    "Alarm": "[alarm]",
    "Siren": "[siren]",
    "Scream": "[scream]",
    "Smoke detector": "[alarm]",
    "Fire alarm": "[alarm]",
    "Fireworks": "[firecrackers]",
    "Cracker": "[firecrackers]",
    "Laughter": "[laughter]",
    "Applause": "[applause]",
    "Cheering": "[cheering]",
    "Clapping": "[applause]",
    "Crying": "[crying]",
    "Sobbing": "[crying]",
    "Crowd": "[crowd noise]",
    "Singing": "[singing]",
    "Chanting": "[chanting]",
    "Doorbell": "[doorbell]",
    "Knock": "[knocking]",
    "Dog": "[dog barking]",
    "Bark": "[dog barking]",
    "Cat": "[cat meowing]",
    "Meow": "[cat meowing]",
    "Bell": "[bell]",
    "Whistle": "[whistle]",
    "Horn": "[horn]",
    "Music": "[music]",
    "Drum": "[drums]",
    "Tabla": "[tabla]",
    "Dhol": "[dhol]",
}


def get_category(label: str) -> str:
    lower = label.lower()
    for category, keywords in CATEGORY_MAP.items():
        if any(kw.lower() in lower for kw in keywords):
            return category
    return "ambient"


def get_cc_text(label: str) -> str:
    for key, text in CC_TEXT_MAP.items():
        if key.lower() in label.lower():
            return text
    clean = label.lower().split(",")[0].strip()
    return f"[{clean}]"
