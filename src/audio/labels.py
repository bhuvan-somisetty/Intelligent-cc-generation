"""AudioSet label utilities for the CC suggestion pipeline."""

from __future__ import annotations

# YAMNet class names that represent speech — always suppressed.
SPEECH_LABELS: frozenset[str] = frozenset({
    "Speech",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Child speech, kid speaking",
    "Conversation",
    "Narration, monologue",
    "Babbling",
    "Speech synthesizer",
    "Shout",
    "Bellow",
    "Whoop",
    "Yell",
    "Children shouting",
    "Screaming",
    "Whispering",
    "Laughter",
    "Baby laughter",
    "Giggling",
    "Snicker",
    "Breathing",
    "Wheeze",
    "Snoring",
    "Cough",
    "Sneeze",
    "Gasp",
    "Sigh",
})

# Maps YAMNet display names to human-readable CC labels.
# Includes India-specific sounds absent from generic AudioSet mappings.
LABEL_MAP: dict[str, str] = {
    "Gunshot, gunfire": "[gunshot]",
    "Machine gun": "[gunshot]",
    "Explosion": "[explosion]",
    "Blowing up": "[explosion]",
    "Fire alarm": "[alarm]",
    "Alarm": "[alarm]",
    "Smoke detector, smoke alarm": "[alarm]",
    "Car alarm": "[alarm]",
    "Siren": "[siren]",
    "Civil defense siren": "[siren]",
    "Ambulance (siren)": "[siren]",
    "Police car (siren)": "[siren]",
    "Glass": "[glass breaking]",
    "Breaking": "[glass breaking]",
    "Applause": "[applause]",
    "Crowd": "[crowd noise]",
    "Cheering": "[cheering]",
    "Baby cry, infant cry": "[baby crying]",
    "Crying, sobbing": "[crying]",
    "Dog": "[dog barking]",
    "Bark": "[dog barking]",
    "Cat": "[cat meowing]",
    "Meow": "[cat meowing]",
    # India-specific: Diwali crackers map from AudioSet "Fireworks"
    "Fireworks": "[firecrackers]",
    # India-specific classical/folk percussion
    "Tabla": "[tabla]",
    "Dhol": "[dhol]",
    "Temple bells": "[temple bells]",
    "Knock": "[knocking]",
    "Telephone": "[phone ringing]",
    "Bell": "[bell]",
    "Thunder": "[thunder]",
    "Rain": "[rain]",
    "Wind": "[wind]",
    "Traffic noise, roadway noise": "[traffic]",
    "Honk": "[honking]",
    "Music": "[music]",
    "Musical instrument": "[music]",
}

# High-impact events: audio confidence alone is usually sufficient.
HIGH_IMPACT: frozenset[str] = frozenset({
    "[gunshot]",
    "[explosion]",
    "[alarm]",
    "[siren]",
    "[glass breaking]",
})

# Ambient events: require strong visual confirmation to avoid overcaptioning.
AMBIENT: frozenset[str] = frozenset({
    "[music]",
    "[rain]",
    "[wind]",
    "[traffic]",
})


def to_cc_label(yamnet_class: str) -> str | None:
    """Return a CC label string for *yamnet_class*, or ``None`` for speech.

    Falls back to ``[<lowercased class name>]`` for unmapped non-speech events.
    Matching is case-insensitive and uses substring search so partial YAMNet
    class names (e.g. "Bark" matching "Dog bark") resolve correctly.
    """
    if yamnet_class in SPEECH_LABELS:
        return None
    lower = yamnet_class.lower()
    for key, label in LABEL_MAP.items():
        if key.lower() in lower or lower in key.lower():
            return label
    return f"[{lower}]"
