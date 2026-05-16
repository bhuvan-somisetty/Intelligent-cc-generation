"""Multi-language caption localization for Indian regional content.

PlanetRead produces educational videos in over a dozen Indian languages.
The CC pipeline currently outputs English labels like ``[alarm]`` regardless
of the language the viewer reads.  This module fixes that.

Every detected CC event can be localized into any of eight Indian regional
languages — Hindi, Telugu, Tamil, Kannada, Bengali, Marathi, Gujarati, or
Punjabi — with contextual scene descriptions and display durations calibrated
to the reading speed of that language's script and the viewer's literacy level.

Reading speed calibration
~~~~~~~~~~~~~~~~~~~~~~~~~
BBC and FCC standards are written for adult English readers at 200–250 WPM.
Those numbers do not apply to Indian scripts.

This module goes further than word-level calibration.  For Indic scripts,
display duration is derived from *syllabic reading units* (aksharas) rather
than whitespace-delimited words.  A Telugu word like ``హర్షధ్వానాలు`` spans
five syllables — counting it as one "word" would underestimate its reading load
by 5×.  Aksharas are counted by detecting Unicode vowel nuclei (independent
vowels + dependent vowel signs / matras) in the localized label text, covering
all seven Indic script blocks used by this module.

Dravidian scripts (Telugu, Tamil, Kannada) have more syllabic complexity per
unit than Devanagari — Tamil in particular, with its consonant cluster
ligatures.  The per-script syllables-per-minute (SPM) rates in this module
reflect that.  Using a single shared display time systematically disadvantages
learners reading in their own language.

Accessibility reporting
~~~~~~~~~~~~~~~~~~~~~~~
``batch_localize_with_report`` returns a ``LocalizationReport`` alongside the
captions.  The report includes a Reading Complexity Index (RCI): a 0–100 score
measuring how accessible each caption is for a LOW_LITERACY viewer regardless
of the target literacy tier.  RCI = 100 means even the weakest reader has
enough time.  RCI < 60 flags content for review.

No ML dependencies.  All localization is deterministic and verifiable by
native speakers.
"""

from __future__ import annotations

import dataclasses
import enum
import re


# ---------------------------------------------------------------------------
# Supported languages
# ---------------------------------------------------------------------------

#: Languages supported by this module.  Keys are BCP-47 language codes.
SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "te": "తెలుగు (Telugu)",
    "ta": "தமிழ் (Tamil)",
    "kn": "ಕನ್ನಡ (Kannada)",
    "bn": "বাংলা (Bengali)",
    "mr": "मराठी (Marathi)",
    "gu": "ગુજરાતી (Gujarati)",
    "pa": "ਪੰਜਾਬੀ (Punjabi)",
}


# ---------------------------------------------------------------------------
# Literacy levels and reading speeds
# ---------------------------------------------------------------------------

class LiteracyLevel(enum.Enum):
    """Reading speed tier for the target viewer cohort.

    PlanetRead's primary audience is ``LOW_LITERACY``.  Use ``STANDARD``
    for general-purpose deployments and ``EXPERT`` only when you know the
    viewer population reads fluently in the target script.
    """

    LOW_LITERACY = "low"
    STANDARD = "standard"
    EXPERT = "expert"


# Reading speed in syllables per minute (SPM) for Indic scripts, words per
# minute (WPM) for English (which uses whitespace-token counting).
# Dravidian scripts (Telugu, Tamil, Kannada) have lower rates because their
# syllabic orthographies require more processing per reading unit than
# Indic abugidas like Devanagari.  Tamil is the most orthographically
# complex, with extensive consonant cluster ligatures.
_SPM: dict[str, dict[LiteracyLevel, float]] = {
    "en": {LiteracyLevel.LOW_LITERACY: 130, LiteracyLevel.STANDARD: 200, LiteracyLevel.EXPERT: 250},
    "hi": {LiteracyLevel.LOW_LITERACY: 150, LiteracyLevel.STANDARD: 240, LiteracyLevel.EXPERT: 320},
    "mr": {LiteracyLevel.LOW_LITERACY: 145, LiteracyLevel.STANDARD: 235, LiteracyLevel.EXPERT: 310},
    "te": {LiteracyLevel.LOW_LITERACY: 110, LiteracyLevel.STANDARD: 180, LiteracyLevel.EXPERT: 250},
    "ta": {LiteracyLevel.LOW_LITERACY: 100, LiteracyLevel.STANDARD: 165, LiteracyLevel.EXPERT: 240},
    "kn": {LiteracyLevel.LOW_LITERACY: 110, LiteracyLevel.STANDARD: 180, LiteracyLevel.EXPERT: 250},
    "bn": {LiteracyLevel.LOW_LITERACY: 130, LiteracyLevel.STANDARD: 200, LiteracyLevel.EXPERT: 280},
    "gu": {LiteracyLevel.LOW_LITERACY: 145, LiteracyLevel.STANDARD: 235, LiteracyLevel.EXPERT: 310},
    "pa": {LiteracyLevel.LOW_LITERACY: 135, LiteracyLevel.STANDARD: 210, LiteracyLevel.EXPERT: 290},
}

_MIN_DISPLAY_S: float = 1.5
_MAX_DISPLAY_S: float = 6.0

# RCI threshold below which a caption is flagged as potentially inaccessible
# for low-literacy viewers.
RCI_WARN_THRESHOLD: float = 60.0


# ---------------------------------------------------------------------------
# Unicode vowel nucleus ranges for akshara counting
# ---------------------------------------------------------------------------

# Each tuple is (range_start_codepoint, range_end_codepoint) covering:
#   - Independent vowel letters  (standalone syllable nuclei)
#   - Dependent vowel signs       (matras, one per syllable)
# Viramas (vowel killers) are intentionally excluded — they mark the ABSENCE
# of a vowel nucleus, so they should not be counted.
_AKSHARA_VOWELS: list[tuple[int, int]] = [
    # Devanagari (hi, mr)
    (0x0904, 0x0914),  # independent vowels
    (0x093E, 0x094C),  # dependent vowel signs (matras)
    (0x094E, 0x094F),  # extended matras
    # Bengali (bn)
    (0x0985, 0x0994),
    (0x09BE, 0x09CC),
    # Gurmukhi (pa)
    (0x0A05, 0x0A14),
    (0x0A3E, 0x0A4C),
    # Gujarati (gu)
    (0x0A85, 0x0A94),
    (0x0ABE, 0x0ACC),
    # Tamil (ta)
    (0x0B85, 0x0B94),
    (0x0BBE, 0x0BCC),
    # Telugu (te)
    (0x0C05, 0x0C14),
    (0x0C3E, 0x0C4C),
    (0x0C55, 0x0C56),  # length marks (each marks a syllable weight change)
    # Kannada (kn)
    (0x0C85, 0x0C94),
    (0x0CBE, 0x0CCC),
    (0x0CD5, 0x0CD6),
]


# ---------------------------------------------------------------------------
# Label translation table
# ---------------------------------------------------------------------------

# _LABELS[lang_code][english_label] = localized_label
# All 25 known CC labels are covered for all 8 Indian languages.
_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "[gunshot]":       "[gunshot]",
        "[explosion]":     "[explosion]",
        "[alarm]":         "[alarm]",
        "[siren]":         "[siren]",
        "[glass breaking]": "[glass breaking]",
        "[applause]":      "[applause]",
        "[crowd noise]":   "[crowd noise]",
        "[cheering]":      "[cheering]",
        "[baby crying]":   "[baby crying]",
        "[crying]":        "[crying]",
        "[dog barking]":   "[dog barking]",
        "[cat meowing]":   "[cat meowing]",
        "[firecrackers]":  "[firecrackers]",
        "[tabla]":         "[tabla]",
        "[dhol]":          "[dhol]",
        "[temple bells]":  "[temple bells]",
        "[knocking]":      "[knocking]",
        "[phone ringing]": "[phone ringing]",
        "[bell]":          "[bell]",
        "[thunder]":       "[thunder]",
        "[rain]":          "[rain]",
        "[wind]":          "[wind]",
        "[traffic]":       "[traffic]",
        "[honking]":       "[honking]",
        "[music]":         "[music]",
    },
    "hi": {
        "[gunshot]":       "[बंदूक की गोली]",
        "[explosion]":     "[विस्फोट]",
        "[alarm]":         "[अलार्म]",
        "[siren]":         "[सायरन]",
        "[glass breaking]": "[शीशे का टूटना]",
        "[applause]":      "[तालियाँ]",
        "[crowd noise]":   "[भीड़ का शोर]",
        "[cheering]":      "[जयकार]",
        "[baby crying]":   "[बच्चे का रोना]",
        "[crying]":        "[रोना]",
        "[dog barking]":   "[कुत्ते का भौंकना]",
        "[cat meowing]":   "[बिल्ली की म्याऊँ]",
        "[firecrackers]":  "[पटाखे]",
        "[tabla]":         "[तबला]",
        "[dhol]":          "[ढोल]",
        "[temple bells]":  "[मंदिर की घंटियाँ]",
        "[knocking]":      "[दस्तक]",
        "[phone ringing]": "[फ़ोन की घंटी]",
        "[bell]":          "[घंटी]",
        "[thunder]":       "[गर्जना]",
        "[rain]":          "[बारिश]",
        "[wind]":          "[हवा]",
        "[traffic]":       "[यातायात का शोर]",
        "[honking]":       "[हॉर्न]",
        "[music]":         "[संगीत]",
    },
    "te": {
        "[gunshot]":       "[తుపాకీ కాల్పు]",
        "[explosion]":     "[పేలుడు]",
        "[alarm]":         "[అలారం]",
        "[siren]":         "[సైరన్]",
        "[glass breaking]": "[అద్దం పగలడం]",
        "[applause]":      "[చప్పట్లు]",
        "[crowd noise]":   "[గుంపు అల్లరి]",
        "[cheering]":      "[హర్షధ్వానాలు]",
        "[baby crying]":   "[శిశువు ఏడుపు]",
        "[crying]":        "[ఏడుపు]",
        "[dog barking]":   "[కుక్క అరుపు]",
        "[cat meowing]":   "[పిల్లి అరుపు]",
        "[firecrackers]":  "[పటాకులు]",
        "[tabla]":         "[తబల]",
        "[dhol]":          "[ఢోలు]",
        "[temple bells]":  "[గుడి గంటలు]",
        "[knocking]":      "[తలుపు తట్టడం]",
        "[phone ringing]": "[ఫోన్ మ్రోగడం]",
        "[bell]":          "[గంట]",
        "[thunder]":       "[ఉరుము]",
        "[rain]":          "[వర్షం]",
        "[wind]":          "[గాలి]",
        "[traffic]":       "[వాహన శబ్దం]",
        "[honking]":       "[హారన్]",
        "[music]":         "[సంగీతం]",
    },
    "ta": {
        "[gunshot]":       "[துப்பாக்கிச் சத்தம்]",
        "[explosion]":     "[வெடிப்பு]",
        "[alarm]":         "[அலாரம்]",
        "[siren]":         "[சைரன்]",
        "[glass breaking]": "[கண்ணாடி உடைவு]",
        "[applause]":      "[கைதட்டல்]",
        "[crowd noise]":   "[கூட்ட சத்தம்]",
        "[cheering]":      "[ஆரவாரம்]",
        "[baby crying]":   "[குழந்தை அழுகை]",
        "[crying]":        "[அழுகை]",
        "[dog barking]":   "[நாய் குரைத்தல்]",
        "[cat meowing]":   "[பூனை சத்தம்]",
        "[firecrackers]":  "[பட்டாசு]",
        "[tabla]":         "[தபலா]",
        "[dhol]":          "[தோல்]",
        "[temple bells]":  "[கோயில் மணி]",
        "[knocking]":      "[கதவு தட்டல்]",
        "[phone ringing]": "[தொலைபேசி ஒலி]",
        "[bell]":          "[மணி]",
        "[thunder]":       "[இடி]",
        "[rain]":          "[மழை]",
        "[wind]":          "[காற்று]",
        "[traffic]":       "[வாகன சத்தம்]",
        "[honking]":       "[ஹார்ன்]",
        "[music]":         "[இசை]",
    },
    "kn": {
        "[gunshot]":       "[ಬಂದೂಕಿನ ಶಬ್ದ]",
        "[explosion]":     "[ಸ್ಫೋಟ]",
        "[alarm]":         "[ಅಲಾರಂ]",
        "[siren]":         "[ಸೈರನ್]",
        "[glass breaking]": "[ಗಾಜು ಒಡೆಯುವ ಶಬ್ದ]",
        "[applause]":      "[ಚಪ್ಪಾಳೆ]",
        "[crowd noise]":   "[ಗುಂಪಿನ ಗದ್ದಲ]",
        "[cheering]":      "[ಜಯಕಾರ]",
        "[baby crying]":   "[ಮಗು ಅಳುವ ಶಬ್ದ]",
        "[crying]":        "[ಅಳು]",
        "[dog barking]":   "[ನಾಯಿ ಬೊಗಳುವಿಕೆ]",
        "[cat meowing]":   "[ಬೆಕ್ಕಿನ ಶಬ್ದ]",
        "[firecrackers]":  "[ಪಟಾಕಿ]",
        "[tabla]":         "[ತಬಲಾ]",
        "[dhol]":          "[ಡೋಲು]",
        "[temple bells]":  "[ದೇವಸ್ಥಾನದ ಗಂಟೆ]",
        "[knocking]":      "[ಬಾಗಿಲು ತಟ್ಟುವಿಕೆ]",
        "[phone ringing]": "[ಫೋನ್ ರಿಂಗ್]",
        "[bell]":          "[ಗಂಟೆ]",
        "[thunder]":       "[ಗುಡುಗು]",
        "[rain]":          "[ಮಳೆ]",
        "[wind]":          "[ಗಾಳಿ]",
        "[traffic]":       "[ವಾಹನ ಸಂಚಾರ ಶಬ್ದ]",
        "[honking]":       "[ಹಾರ್ನ್]",
        "[music]":         "[ಸಂಗೀತ]",
    },
    "bn": {
        "[gunshot]":       "[বন্দুকের গুলি]",
        "[explosion]":     "[বিস্ফোরণ]",
        "[alarm]":         "[অ্যালার্ম]",
        "[siren]":         "[সাইরেন]",
        "[glass breaking]": "[কাচ ভাঙার শব্দ]",
        "[applause]":      "[হাততালি]",
        "[crowd noise]":   "[ভিড়ের কোলাহল]",
        "[cheering]":      "[উল্লাসধ্বনি]",
        "[baby crying]":   "[শিশুর কান্না]",
        "[crying]":        "[কান্না]",
        "[dog barking]":   "[কুকুরের ঘেউ ঘেউ]",
        "[cat meowing]":   "[বিড়ালের ডাক]",
        "[firecrackers]":  "[আতশবাজি]",
        "[tabla]":         "[তবলা]",
        "[dhol]":          "[ঢোল]",
        "[temple bells]":  "[মন্দিরের ঘণ্টা]",
        "[knocking]":      "[দরজায় কড়া নাড়া]",
        "[phone ringing]": "[ফোনের আওয়াজ]",
        "[bell]":          "[ঘণ্টা]",
        "[thunder]":       "[বজ্রপাত]",
        "[rain]":          "[বৃষ্টি]",
        "[wind]":          "[বাতাস]",
        "[traffic]":       "[যানজটের শব্দ]",
        "[honking]":       "[হর্ন]",
        "[music]":         "[সংগীত]",
    },
    "mr": {
        "[gunshot]":       "[बंदुकीचा आवाज]",
        "[explosion]":     "[स्फोट]",
        "[alarm]":         "[अलार्म]",
        "[siren]":         "[सायरन]",
        "[glass breaking]": "[काच फुटणे]",
        "[applause]":      "[टाळ्या]",
        "[crowd noise]":   "[गर्दीचा आवाज]",
        "[cheering]":      "[जयजयकार]",
        "[baby crying]":   "[बाळाचा रडण्याचा आवाज]",
        "[crying]":        "[रडणे]",
        "[dog barking]":   "[कुत्र्याचे भुंकणे]",
        "[cat meowing]":   "[मांजराचे म्याऊ]",
        "[firecrackers]":  "[फटाके]",
        "[tabla]":         "[तबला]",
        "[dhol]":          "[ढोल]",
        "[temple bells]":  "[देवळाच्या घंटा]",
        "[knocking]":      "[दरवाजा ठोठावणे]",
        "[phone ringing]": "[फोनची घंटी]",
        "[bell]":          "[घंटी]",
        "[thunder]":       "[विजांचा कडकडाट]",
        "[rain]":          "[पाऊस]",
        "[wind]":          "[वारा]",
        "[traffic]":       "[रहदारीचा आवाज]",
        "[honking]":       "[हॉर्न]",
        "[music]":         "[संगीत]",
    },
    "gu": {
        "[gunshot]":       "[બંદૂકનો અવાજ]",
        "[explosion]":     "[વિસ્ફોટ]",
        "[alarm]":         "[અલાર્મ]",
        "[siren]":         "[સાઇરન]",
        "[glass breaking]": "[કાચ તૂટવો]",
        "[applause]":      "[તાળીઓ]",
        "[crowd noise]":   "[ટોળાંનો અવાજ]",
        "[cheering]":      "[ઉત્સાહ ઘોષ]",
        "[baby crying]":   "[બાળકનું રડવું]",
        "[crying]":        "[રડવું]",
        "[dog barking]":   "[કૂતરાનો ભ્રૌ ભ્રૌ]",
        "[cat meowing]":   "[બિલાડીનો અવાજ]",
        "[firecrackers]":  "[ફટાકડા]",
        "[tabla]":         "[તબલા]",
        "[dhol]":          "[ઢોલ]",
        "[temple bells]":  "[મંદિરની ઘંટી]",
        "[knocking]":      "[દ્વાર ખટખટવું]",
        "[phone ringing]": "[ફોનની ઘંટી]",
        "[bell]":          "[ઘંટી]",
        "[thunder]":       "[ગર્જના]",
        "[rain]":          "[વરસાદ]",
        "[wind]":          "[પવન]",
        "[traffic]":       "[વાહન ઘોંઘાટ]",
        "[honking]":       "[હૉર્ન]",
        "[music]":         "[સંગીત]",
    },
    "pa": {
        "[gunshot]":       "[ਬੰਦੂਕ ਦੀ ਆਵਾਜ਼]",
        "[explosion]":     "[ਧਮਾਕਾ]",
        "[alarm]":         "[ਅਲਾਰਮ]",
        "[siren]":         "[ਸਾਇਰਨ]",
        "[glass breaking]": "[ਸ਼ੀਸ਼ੇ ਦਾ ਟੁੱਟਣਾ]",
        "[applause]":      "[ਤਾੜੀਆਂ]",
        "[crowd noise]":   "[ਭੀੜ ਦਾ ਰੌਲਾ]",
        "[cheering]":      "[ਜਯਕਾਰਾ]",
        "[baby crying]":   "[ਬੱਚੇ ਦਾ ਰੋਣਾ]",
        "[crying]":        "[ਰੋਣਾ]",
        "[dog barking]":   "[ਕੁੱਤੇ ਦਾ ਭੌਂਕਣਾ]",
        "[cat meowing]":   "[ਬਿੱਲੀ ਦੀ ਮਿਆਉਂ]",
        "[firecrackers]":  "[ਪਟਾਖੇ]",
        "[tabla]":         "[ਤਬਲਾ]",
        "[dhol]":          "[ਢੋਲ]",
        "[temple bells]":  "[ਮੰਦਰ ਦੀਆਂ ਘੰਟੀਆਂ]",
        "[knocking]":      "[ਦਰਵਾਜ਼ੇ ਤੇ ਦਸਤਕ]",
        "[phone ringing]": "[ਫ਼ੋਨ ਦੀ ਘੰਟੀ]",
        "[bell]":          "[ਘੰਟੀ]",
        "[thunder]":       "[ਕੜਕ]",
        "[rain]":          "[ਮੀਂਹ]",
        "[wind]":          "[ਹਵਾ]",
        "[traffic]":       "[ਟ੍ਰੈਫਿਕ ਦਾ ਸ਼ੋਰ]",
        "[honking]":       "[ਹਾਰਨ]",
        "[music]":         "[ਸੰਗੀਤ]",
    },
}

# Unicode block start/end for each script, used to detect which script a
# localized label is written in (for reading speed calculation).
_SCRIPT_BLOCKS: list[tuple[str, str]] = [
    ("ऀ", "ॿ"),  # Devanagari  (hi, mr)
    ("ঀ", "৿"),  # Bengali     (bn)
    ("਀", "੿"),  # Gurmukhi    (pa)
    ("઀", "૿"),  # Gujarati    (gu)
    ("஀", "௿"),  # Tamil       (ta)
    ("ఀ", "౿"),  # Telugu      (te)
    ("ಀ", "೿"),  # Kannada     (kn)
]


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class CaptionSignal:
    """Minimal CC event to be localized.

    Compatible with the ``CCDecision`` dataclass from ``src/fusion/engine.py``.
    """

    label: str
    start_s: float
    end_s: float
    combined_score: float = 1.0


@dataclasses.dataclass
class LocalizedCaption:
    """A caption localized into the requested language."""

    # Original English label.
    label_en: str
    # Translated label in the target language.
    label_local: str
    # BCP-47 code of the target language.
    language: str
    # Human-readable language name.
    language_name: str
    # Original event start (seconds).
    start_s: float
    # End time adjusted for the target language's reading speed.
    end_s: float
    # Fusion engine confidence score passed through unchanged.
    combined_score: float
    # Syllabic reading units in the localized label.
    akshara_count: int = 0
    # Reading Complexity Index: 0–100, measures accessibility for LOW_LITERACY viewers.
    rci: float = 100.0


@dataclasses.dataclass
class LocalizationReport:
    """Accessibility summary for a batch of localized captions.

    The Reading Complexity Index (RCI) is the core metric.  Each caption's
    RCI measures whether its display duration is sufficient for a LOW_LITERACY
    viewer, regardless of the literacy tier the content was localized for.

    RCI = min(100, 100 * display_duration / low_literacy_required_duration)

    A content batch with mean_rci < 80 should be reviewed for accessibility.
    """

    language: str
    language_name: str
    literacy_level: LiteracyLevel
    total_captions: int
    # Captions where duration was extended beyond the original event.
    extended_count: int
    # % of captions with a translated label (vs English fallback).
    coverage_pct: float
    mean_rci: float
    min_rci: float
    # Captions with RCI below RCI_WARN_THRESHOLD (default 60).
    under_threshold_count: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def localize(
    signal: CaptionSignal,
    language: str = "hi",
    literacy_level: LiteracyLevel = LiteracyLevel.LOW_LITERACY,
) -> LocalizedCaption:
    """Localize one caption signal into *language*.

    Parameters
    ----------
    signal:
        Detected and accepted CC event.
    language:
        BCP-47 language code.  Must be one of the keys in
        ``SUPPORTED_LANGUAGES``.  Falls back to ``"en"`` for unknown codes.
    literacy_level:
        Reading speed tier.  Defaults to ``LOW_LITERACY`` — appropriate for
        PlanetRead's primary learner cohort.

    Returns
    -------
    LocalizedCaption
        Caption with translated label, syllabic reading unit count,
        literacy-adjusted display duration, and RCI accessibility score.
    """
    lang = language if language in SUPPORTED_LANGUAGES else "en"
    label_en = signal.label
    label_local = _translate(label_en, lang)
    ak = _akshara_count(label_local)
    end_s = _adjusted_end(signal, label_local, lang, literacy_level)
    rci = _rci(signal.start_s, end_s, label_local, lang)

    return LocalizedCaption(
        label_en=label_en,
        label_local=label_local,
        language=lang,
        language_name=SUPPORTED_LANGUAGES[lang],
        start_s=signal.start_s,
        end_s=end_s,
        combined_score=signal.combined_score,
        akshara_count=ak,
        rci=rci,
    )


def batch_localize(
    signals: list[CaptionSignal],
    language: str = "hi",
    literacy_level: LiteracyLevel = LiteracyLevel.LOW_LITERACY,
) -> list[LocalizedCaption]:
    """Localize a list of caption signals, preserving order."""
    return [localize(s, language, literacy_level) for s in signals]


def batch_localize_with_report(
    signals: list[CaptionSignal],
    language: str = "hi",
    literacy_level: LiteracyLevel = LiteracyLevel.LOW_LITERACY,
) -> tuple[list[LocalizedCaption], LocalizationReport]:
    """Localize signals and return an accessibility report alongside them.

    Returns
    -------
    captions:
        Localized captions in input order.
    report:
        Aggregate accessibility statistics for the batch.
    """
    lang = language if language in SUPPORTED_LANGUAGES else "en"
    captions = batch_localize(signals, lang, literacy_level)

    if not captions:
        report = LocalizationReport(
            language=lang,
            language_name=SUPPORTED_LANGUAGES[lang],
            literacy_level=literacy_level,
            total_captions=0,
            extended_count=0,
            coverage_pct=100.0,
            mean_rci=100.0,
            min_rci=100.0,
            under_threshold_count=0,
        )
        return captions, report

    extended = sum(
        1 for c, s in zip(captions, signals)
        if c.end_s > round(s.start_s + (s.end_s - s.start_s), 3)
    )
    translated = sum(1 for c in captions if c.label_local != c.label_en)
    coverage = 100.0 * translated / len(captions)
    rcis = [c.rci for c in captions]
    mean_rci = sum(rcis) / len(rcis)
    min_rci = min(rcis)
    under = sum(1 for r in rcis if r < RCI_WARN_THRESHOLD)

    report = LocalizationReport(
        language=lang,
        language_name=SUPPORTED_LANGUAGES[lang],
        literacy_level=literacy_level,
        total_captions=len(captions),
        extended_count=extended,
        coverage_pct=round(coverage, 1),
        mean_rci=round(mean_rci, 1),
        min_rci=round(min_rci, 1),
        under_threshold_count=under,
    )
    return captions, report


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _translate(label_en: str, lang: str) -> str:
    """Return the localized label for *label_en* in *lang*.

    Falls back to the English label for unknown labels so nothing is dropped.
    """
    lang_map = _LABELS.get(lang, _LABELS["en"])
    return lang_map.get(label_en, label_en)


def _word_count(text: str) -> int:
    """Count tokens in *text* after stripping square brackets."""
    stripped = re.sub(r"[\[\]]", "", text).strip()
    return len(stripped.split()) if stripped else 0


def _akshara_count(text: str) -> int:
    """Count syllabic reading units (aksharas) in *text*.

    For Indic scripts, counts Unicode vowel nuclei — independent vowels and
    dependent vowel signs (matras) — as a proxy for syllable count.  A single
    Dravidian word often spans 3–5 aksharas; counting it as one "word" would
    significantly underestimate reading load.

    Falls back to word count for Latin-script text.
    """
    if _dominant_script(text) is None:
        return max(_word_count(text), 1)
    stripped = re.sub(r"[\[\]]", "", text).strip()
    count = sum(
        1 for ch in stripped
        if any(lo <= ord(ch) <= hi for lo, hi in _AKSHARA_VOWELS)
    )
    return max(count, 1)


def _dominant_script(text: str) -> str | None:
    """Return the BCP-47 code of the dominant non-Latin script in *text*, or None."""
    _script_to_lang = {
        ("ऀ", "ॿ"): "hi",
        ("ঀ", "৿"): "bn",
        ("਀", "੿"): "pa",
        ("઀", "૿"): "gu",
        ("஀", "௿"): "ta",
        ("ఀ", "౿"): "te",
        ("ಀ", "೿"): "kn",
    }
    counts: dict[str, int] = {}
    for ch in text:
        for (start, end), lang_code in _script_to_lang.items():
            if start <= ch <= end:
                counts[lang_code] = counts.get(lang_code, 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else None


def _reading_duration(label: str, lang: str, level: LiteracyLevel) -> float:
    """Compute display duration from syllabic reading units and script speed.

    The dominant script detected in *label* determines the SPM rate, not the
    *lang* parameter — so even if a label falls back to the English string,
    it uses English reading speed, not an Indian script rate.
    """
    script_lang = _dominant_script(label) or "en"
    spm = _SPM.get(script_lang, _SPM["en"])[level]
    units_per_second = spm / 60.0
    units = _akshara_count(label) if script_lang != "en" else max(_word_count(label), 1)
    raw_s = units / units_per_second
    return max(_MIN_DISPLAY_S, min(_MAX_DISPLAY_S, raw_s))


def _adjusted_end(
    signal: CaptionSignal,
    label_local: str,
    lang: str,
    level: LiteracyLevel,
) -> float:
    """Return end time that respects both the original duration and reading speed."""
    original_dur = signal.end_s - signal.start_s
    reading_dur = _reading_duration(label_local, lang, level)
    return round(signal.start_s + max(original_dur, reading_dur), 3)


def _rci(start_s: float, end_s: float, label_local: str, lang: str) -> float:
    """Compute the Reading Complexity Index for a localized caption.

    RCI measures how accessible the caption is for a LOW_LITERACY viewer.
    It compares the actual display duration against what a low-literacy reader
    needs for this label in this language.

    RCI = min(100, 100 * display_duration / low_literacy_required_duration)

    A caption that exactly meets low-literacy requirements scores 100.
    A caption calibrated for EXPERT viewers may score below 100 for the same
    content — flagging that a low-literacy learner would not have enough time.
    """
    display_dur = end_s - start_s
    required = _reading_duration(label_local, lang, LiteracyLevel.LOW_LITERACY)
    return round(min(100.0, 100.0 * display_dur / required), 1)
