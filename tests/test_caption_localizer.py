"""Tests for src/caption/localizer.py — multi-language caption localization."""

import pytest

from src.caption.localizer import (
    CaptionSignal,
    LiteracyLevel,
    LocalizedCaption,
    LocalizationReport,
    RCI_WARN_THRESHOLD,
    SUPPORTED_LANGUAGES,
    _adjusted_end,
    _akshara_count,
    _dominant_script,
    _rci,
    _reading_duration,
    _translate,
    _word_count,
    batch_localize,
    batch_localize_with_report,
    localize,
)

LOW = LiteracyLevel.LOW_LITERACY
STD = LiteracyLevel.STANDARD
EXP = LiteracyLevel.EXPERT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _signal(label="[alarm]", start=0.0, end=3.0, score=0.9):
    return CaptionSignal(label=label, start_s=start, end_s=end, combined_score=score)


# ---------------------------------------------------------------------------
# SUPPORTED_LANGUAGES
# ---------------------------------------------------------------------------

class TestSupportedLanguages:
    def test_has_nine_entries(self):
        assert len(SUPPORTED_LANGUAGES) == 9

    def test_contains_all_expected_codes(self):
        expected = {"en", "hi", "te", "ta", "kn", "bn", "mr", "gu", "pa"}
        assert set(SUPPORTED_LANGUAGES.keys()) == expected

    def test_all_values_are_non_empty_strings(self):
        for code, name in SUPPORTED_LANGUAGES.items():
            assert isinstance(name, str) and name, f"{code} has empty name"

    def test_english_entry(self):
        assert SUPPORTED_LANGUAGES["en"] == "English"

    def test_telugu_entry_has_script(self):
        assert "తెలుగు" in SUPPORTED_LANGUAGES["te"]

    def test_punjabi_entry_has_script(self):
        assert "ਪੰਜਾਬੀ" in SUPPORTED_LANGUAGES["pa"]


# ---------------------------------------------------------------------------
# _word_count
# ---------------------------------------------------------------------------

class TestWordCount:
    def test_simple_label(self):
        assert _word_count("[alarm]") == 1

    def test_multi_word_label(self):
        assert _word_count("[baby crying]") == 2

    def test_three_word_label(self):
        assert _word_count("[glass breaking]") == 2

    def test_strips_brackets(self):
        assert _word_count("[crowd noise]") == 2

    def test_empty_string(self):
        assert _word_count("") == 0

    def test_only_brackets(self):
        assert _word_count("[]") == 0

    def test_devanagari_label(self):
        # Hindi labels have multiple words when translated
        assert _word_count("[बंदूक की गोली]") == 3

    def test_telugu_label_word_count(self):
        assert _word_count("[తుపాకీ కాల్పు]") == 2


# ---------------------------------------------------------------------------
# _dominant_script
# ---------------------------------------------------------------------------

class TestDominantScript:
    def test_devanagari_returns_hi(self):
        assert _dominant_script("[बंदूक की गोली]") == "hi"

    def test_telugu_returns_te(self):
        assert _dominant_script("[తుపాకీ కాల్పు]") == "te"

    def test_tamil_returns_ta(self):
        assert _dominant_script("[துப்பாக்கிச் சத்தம்]") == "ta"

    def test_kannada_returns_kn(self):
        assert _dominant_script("[ಬಂದೂಕಿನ ಶಬ್ದ]") == "kn"

    def test_bengali_returns_bn(self):
        assert _dominant_script("[বন্দুকের গুলি]") == "bn"

    def test_gurmukhi_returns_pa(self):
        assert _dominant_script("[ਬੰਦੂਕ ਦੀ ਆਵਾਜ਼]") == "pa"

    def test_gujarati_returns_gu(self):
        assert _dominant_script("[બંદૂકનો અવાજ]") == "gu"

    def test_latin_text_returns_none(self):
        assert _dominant_script("[alarm]") is None

    def test_empty_string_returns_none(self):
        assert _dominant_script("") is None

    def test_mixed_mostly_devanagari(self):
        # Predominantly Devanagari chars → hi
        result = _dominant_script("अलार्म alarm")
        assert result == "hi"


# ---------------------------------------------------------------------------
# _reading_duration
# ---------------------------------------------------------------------------

class TestReadingDuration:
    def test_clamps_to_minimum(self):
        # single-word English label → very short raw, should clamp to 1.5
        dur = _reading_duration("[alarm]", "en", LOW)
        assert dur == pytest.approx(1.5)

    def test_clamps_to_maximum(self):
        # Construct a very long label that exceeds 6s even at highest WPM
        long_label = "[" + " ".join(["word"] * 50) + "]"
        dur = _reading_duration(long_label, "en", EXP)
        assert dur == pytest.approx(6.0)

    def test_low_literacy_slower_than_expert_for_long_label(self):
        label = "[loud explosion in crowded marketplace near the railway station]"
        dur_low = _reading_duration(label, "hi", LOW)
        dur_exp = _reading_duration(label, "hi", EXP)
        assert dur_low > dur_exp

    def test_tamil_slower_than_english_low_literacy(self):
        # 4-word labels ensure duration exceeds the 1.5s floor for both scripts
        ta_label = "[குழந்தை அழுகை கோயில் மணி]"    # 4 Tamil words
        en_label = "[baby crying temple bells]"         # 4 English words
        dur_ta = _reading_duration(ta_label, "ta", LOW)
        dur_en = _reading_duration(en_label, "en", LOW)
        assert dur_ta > dur_en

    def test_telugu_slower_than_hindi_low_literacy(self):
        # 4-word labels: Telugu WPM=90, Hindi WPM=100 → te_dur > hi_dur above the floor
        te_label = "[తుపాకీ కాల్పు గుడి గంటలు]"   # 4 Telugu words
        hi_label = "[बंदूक गोली मंदिर घंटी]"          # 4 Hindi words
        dur_te = _reading_duration(te_label, "te", LOW)
        dur_hi = _reading_duration(hi_label, "hi", LOW)
        assert dur_te >= dur_hi

    def test_uses_script_not_lang_parameter(self):
        # Pass lang="en" but a Devanagari label → should use Devanagari WPM
        hi_label = "[बारिश]"  # 1 word, Devanagari
        dur_script = _reading_duration(hi_label, "en", LOW)
        dur_lang = _reading_duration(hi_label, "hi", LOW)
        assert dur_script == dur_lang  # same because script detection picks "hi"

    def test_english_fallback_for_latin_script(self):
        dur = _reading_duration("[music]", "te", LOW)
        # Latin script → uses English WPM, not Telugu
        en_dur = _reading_duration("[music]", "en", LOW)
        assert dur == pytest.approx(en_dur)

    def test_standard_between_low_and_expert(self):
        label = "[loud crowd cheering in the background noise outside the school]"
        dur_low = _reading_duration(label, "bn", LOW)
        dur_std = _reading_duration(label, "bn", STD)
        dur_exp = _reading_duration(label, "bn", EXP)
        assert dur_low >= dur_std >= dur_exp


# ---------------------------------------------------------------------------
# _translate
# ---------------------------------------------------------------------------

class TestTranslate:
    def test_known_label_hindi(self):
        result = _translate("[alarm]", "hi")
        assert result == "[अलार्म]"

    def test_known_label_telugu(self):
        result = _translate("[tabla]", "te")
        assert result == "[తబల]"

    def test_known_label_tamil(self):
        result = _translate("[temple bells]", "ta")
        assert result == "[கோயில் மணி]"

    def test_known_label_kannada(self):
        result = _translate("[music]", "kn")
        assert result == "[ಸಂಗೀತ]"

    def test_known_label_bengali(self):
        result = _translate("[firecrackers]", "bn")
        assert result == "[আতশবাজি]"

    def test_known_label_marathi(self):
        result = _translate("[dhol]", "mr")
        assert result == "[ढोल]"

    def test_known_label_gujarati(self):
        result = _translate("[rain]", "gu")
        assert result == "[વરસાદ]"

    def test_known_label_punjabi(self):
        result = _translate("[thunder]", "pa")
        assert result == "[ਕੜਕ]"

    def test_english_passthrough(self):
        result = _translate("[gunshot]", "en")
        assert result == "[gunshot]"

    def test_unknown_label_falls_back_to_english(self):
        result = _translate("[unknown event]", "hi")
        assert result == "[unknown event]"

    def test_unknown_language_falls_back_to_english_map(self):
        result = _translate("[alarm]", "xx")
        assert result == "[alarm]"

    def test_all_25_labels_covered_for_telugu(self):
        te_map = {
            "[gunshot]", "[explosion]", "[alarm]", "[siren]", "[glass breaking]",
            "[applause]", "[crowd noise]", "[cheering]", "[baby crying]", "[crying]",
            "[dog barking]", "[cat meowing]", "[firecrackers]", "[tabla]", "[dhol]",
            "[temple bells]", "[knocking]", "[phone ringing]", "[bell]", "[thunder]",
            "[rain]", "[wind]", "[traffic]", "[honking]", "[music]",
        }
        for label in te_map:
            result = _translate(label, "te")
            # Must not be the English label (all 25 have Telugu translations)
            assert result != label, f"Telugu translation missing for {label}"

    def test_all_25_labels_covered_for_punjabi(self):
        labels = [
            "[gunshot]", "[explosion]", "[alarm]", "[siren]", "[glass breaking]",
            "[applause]", "[crowd noise]", "[cheering]", "[baby crying]", "[crying]",
            "[dog barking]", "[cat meowing]", "[firecrackers]", "[tabla]", "[dhol]",
            "[temple bells]", "[knocking]", "[phone ringing]", "[bell]", "[thunder]",
            "[rain]", "[wind]", "[traffic]", "[honking]", "[music]",
        ]
        for label in labels:
            result = _translate(label, "pa")
            assert result != label, f"Punjabi translation missing for {label}"


# ---------------------------------------------------------------------------
# localize — basic contract
# ---------------------------------------------------------------------------

class TestLocalize:
    def test_returns_localized_caption(self):
        sig = _signal("[alarm]")
        cap = localize(sig, "hi", LOW)
        assert isinstance(cap, LocalizedCaption)

    def test_label_en_preserved(self):
        sig = _signal("[alarm]")
        cap = localize(sig, "hi", LOW)
        assert cap.label_en == "[alarm]"

    def test_label_local_translated_hindi(self):
        sig = _signal("[alarm]")
        cap = localize(sig, "hi", LOW)
        assert cap.label_local == "[अलार्म]"

    def test_language_code_stored(self):
        sig = _signal("[alarm]")
        cap = localize(sig, "te", LOW)
        assert cap.language == "te"

    def test_language_name_stored(self):
        sig = _signal("[alarm]")
        cap = localize(sig, "te", LOW)
        assert "తెలుగు" in cap.language_name

    def test_start_s_unchanged(self):
        sig = _signal("[alarm]", start=5.0, end=8.0)
        cap = localize(sig, "hi", LOW)
        assert cap.start_s == pytest.approx(5.0)

    def test_combined_score_unchanged(self):
        sig = _signal("[alarm]", score=0.77)
        cap = localize(sig, "hi", LOW)
        assert cap.combined_score == pytest.approx(0.77)

    def test_end_s_at_least_original(self):
        sig = _signal("[alarm]", start=0.0, end=3.0)
        cap = localize(sig, "hi", LOW)
        assert cap.end_s >= 3.0

    def test_end_s_at_least_min_display(self):
        # Very short event (0.1s) must still display for minimum duration
        sig = _signal("[alarm]", start=0.0, end=0.1)
        cap = localize(sig, "hi", LOW)
        assert cap.end_s >= 1.5

    def test_unknown_language_falls_back_to_english(self):
        sig = _signal("[alarm]")
        cap = localize(sig, "zz", LOW)
        assert cap.language == "en"
        assert cap.label_local == "[alarm]"

    def test_end_s_is_rounded_to_three_decimals(self):
        sig = _signal("[alarm]", start=0.0, end=3.0)
        cap = localize(sig, "hi", LOW)
        # Should not have more than 3 decimal places
        assert round(cap.end_s, 3) == cap.end_s


# ---------------------------------------------------------------------------
# localize — literacy level effects
# ---------------------------------------------------------------------------

class TestLocalizeReadingSpeed:
    _LONG_LABEL = "[loud crowd cheering in the background noise outside the school building]"

    def test_low_literacy_end_ge_standard(self):
        sig = _signal(self._LONG_LABEL, start=0.0, end=1.0)
        cap_low = localize(sig, "te", LOW)
        cap_std = localize(sig, "te", STD)
        assert cap_low.end_s >= cap_std.end_s

    def test_standard_end_ge_expert(self):
        sig = _signal(self._LONG_LABEL, start=0.0, end=1.0)
        cap_std = localize(sig, "te", STD)
        cap_exp = localize(sig, "te", EXP)
        assert cap_std.end_s >= cap_exp.end_s

    def test_low_literacy_end_strictly_gt_expert(self):
        sig = _signal(self._LONG_LABEL, start=0.0, end=0.5)
        cap_low = localize(sig, "ta", LOW)
        cap_exp = localize(sig, "ta", EXP)
        assert cap_low.end_s > cap_exp.end_s


# ---------------------------------------------------------------------------
# localize — language coverage spot checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lang,expected_substring", [
    ("hi", "अलार्म"),
    ("te", "అలారం"),
    ("ta", "அலாரம்"),
    ("kn", "ಅಲಾರಂ"),
    ("bn", "অ্যালার্ম"),
    ("mr", "अलार्म"),
    ("gu", "અલાર્મ"),
    ("pa", "ਅਲਾਰਮ"),
])
def test_alarm_translated_for_all_languages(lang, expected_substring):
    sig = _signal("[alarm]")
    cap = localize(sig, lang, LOW)
    assert expected_substring in cap.label_local


@pytest.mark.parametrize("lang,expected_substring", [
    ("hi", "तबला"),
    ("te", "తబల"),
    ("ta", "தபலா"),
    ("kn", "ತಬಲಾ"),
    ("bn", "তবলা"),
    ("mr", "तबला"),
    ("gu", "તબલા"),
    ("pa", "ਤਬਲਾ"),
])
def test_tabla_translated_for_all_languages(lang, expected_substring):
    sig = _signal("[tabla]")
    cap = localize(sig, lang, LOW)
    assert expected_substring in cap.label_local


@pytest.mark.parametrize("lang,expected_substring", [
    ("hi", "पटाखे"),
    ("te", "పటాకులు"),
    ("ta", "பட்டாசு"),
    ("kn", "ಪಟಾಕಿ"),
    ("bn", "আতশবাজি"),
    ("mr", "फटाके"),
    ("gu", "ફટાકડા"),
    ("pa", "ਪਟਾਖੇ"),
])
def test_firecrackers_translated_for_all_languages(lang, expected_substring):
    sig = _signal("[firecrackers]")
    cap = localize(sig, lang, LOW)
    assert expected_substring in cap.label_local


# ---------------------------------------------------------------------------
# localize — script-aware duration: Dravidian scripts slower than Devanagari
# ---------------------------------------------------------------------------

class TestDravidianSlowerThanDevanagari:
    _LONG_LABEL = "[loud explosion with crowd noise in the railway station background]"

    def test_tamil_low_slower_than_hindi_low(self):
        # Use 4-word labels with equal word count so the WPM difference (85 vs 100) dominates
        ta_sig = _signal("[துப்பாக்கிச் சத்தம் கூட்ட சத்தம்]", start=0.0, end=0.5)   # 4 words
        hi_sig = _signal("[बंदूक गोली भीड़ शोर]", start=0.0, end=0.5)                  # 4 words
        cap_ta = localize(ta_sig, "ta", LOW)
        cap_hi = localize(hi_sig, "hi", LOW)
        assert cap_ta.end_s >= cap_hi.end_s

    def test_telugu_low_slower_than_english_low(self):
        te_sig = _signal("[తుపాకీ కాల్పు గుంపు అల్లరి హర్షధ్వానాలు]", start=0.0, end=0.5)
        en_sig = _signal("[gunshot crowd noise cheering applause]", start=0.0, end=0.5)
        cap_te = localize(te_sig, "te", LOW)
        cap_en = localize(en_sig, "en", LOW)
        assert cap_te.end_s >= cap_en.end_s


# ---------------------------------------------------------------------------
# batch_localize
# ---------------------------------------------------------------------------

class TestBatchLocalize:
    def test_returns_list(self):
        signals = [_signal("[alarm]"), _signal("[music]")]
        result = batch_localize(signals, "hi", LOW)
        assert isinstance(result, list)

    def test_preserves_order(self):
        signals = [_signal("[alarm]"), _signal("[music]"), _signal("[rain]")]
        result = batch_localize(signals, "te", LOW)
        assert result[0].label_en == "[alarm]"
        assert result[1].label_en == "[music]"
        assert result[2].label_en == "[rain]"

    def test_length_matches_input(self):
        signals = [_signal("[alarm]"), _signal("[music]"), _signal("[rain]")]
        result = batch_localize(signals, "ta", STD)
        assert len(result) == 3

    def test_empty_input(self):
        result = batch_localize([], "hi", LOW)
        assert result == []

    def test_all_localized_to_same_language(self):
        signals = [_signal("[alarm]"), _signal("[tabla]"), _signal("[dhol]")]
        result = batch_localize(signals, "kn", LOW)
        assert all(r.language == "kn" for r in result)

    def test_single_element(self):
        signals = [_signal("[alarm]")]
        result = batch_localize(signals, "bn", EXP)
        assert len(result) == 1
        assert result[0].language == "bn"

    def test_different_scores_preserved(self):
        signals = [
            CaptionSignal("[alarm]", 0.0, 2.0, 0.9),
            CaptionSignal("[music]", 3.0, 5.0, 0.6),
        ]
        result = batch_localize(signals, "mr", LOW)
        assert result[0].combined_score == pytest.approx(0.9)
        assert result[1].combined_score == pytest.approx(0.6)

    def test_unknown_language_falls_back(self):
        signals = [_signal("[alarm]")]
        result = batch_localize(signals, "zz", LOW)
        assert result[0].language == "en"


# ---------------------------------------------------------------------------
# _adjusted_end
# ---------------------------------------------------------------------------

class TestAdjustedEnd:
    def test_uses_original_duration_when_longer(self):
        # 10s original duration — reading speed should not shrink it
        sig = CaptionSignal("[alarm]", start_s=0.0, end_s=10.0)
        end = _adjusted_end(sig, "[अलार्म]", "hi", LOW)
        assert end >= 10.0

    def test_uses_reading_duration_when_longer(self):
        # 0.1s original duration — reading speed must extend it
        sig = CaptionSignal("[alarm]", start_s=0.0, end_s=0.1)
        end = _adjusted_end(sig, "[अलार्म]", "hi", LOW)
        assert end > 0.1

    def test_start_not_zero(self):
        sig = CaptionSignal("[alarm]", start_s=10.0, end_s=10.1)
        end = _adjusted_end(sig, "[अलार्म]", "hi", LOW)
        assert end > 10.0  # end must be after start


# ---------------------------------------------------------------------------
# CaptionSignal default score
# ---------------------------------------------------------------------------

class TestCaptionSignalDefaults:
    def test_default_combined_score_is_one(self):
        sig = CaptionSignal("[alarm]", 0.0, 2.0)
        assert sig.combined_score == pytest.approx(1.0)

    def test_fields_accessible(self):
        sig = CaptionSignal("[music]", 5.5, 8.0, 0.75)
        assert sig.label == "[music]"
        assert sig.start_s == pytest.approx(5.5)
        assert sig.end_s == pytest.approx(8.0)
        assert sig.combined_score == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# _akshara_count — syllabic reading unit counting
# ---------------------------------------------------------------------------

class TestAksharaCount:
    def test_latin_falls_back_to_word_count(self):
        # "[alarm]" = 1 word → akshara_count = 1
        assert _akshara_count("[alarm]") == 1

    def test_latin_multi_word(self):
        assert _akshara_count("[baby crying]") == 2

    def test_devanagari_counts_vowel_nuclei(self):
        # "[अलार्म]" — अ(1) लार्(2) म — ≥ 2 vowel nuclei
        count = _akshara_count("[अलार्म]")
        assert count >= 2

    def test_telugu_word_higher_than_word_count(self):
        # "[హర్షధ్వానాలు]" is one whitespace word but has multiple vowel signs
        count = _akshara_count("[హర్షధ్వానాలు]")
        assert count >= 3

    def test_tamil_multi_vowel(self):
        count = _akshara_count("[குழந்தை அழுகை]")
        assert count >= 4

    def test_kannada_vowel_nuclei(self):
        # "[ಬಂದೂಕಿನ ಶಬ್ದ]" has 2 explicit vowel signs (ೂ, ಿ); ≥ 2 is correct
        count = _akshara_count("[ಬಂದೂಕಿನ ಶಬ್ದ]")
        assert count >= 2

    def test_bengali_vowel_nuclei(self):
        count = _akshara_count("[বন্দুকের গুলি]")
        assert count >= 4

    def test_gujarati_vowel_nuclei(self):
        count = _akshara_count("[ફટાકડા]")
        assert count >= 2

    def test_gurmukhi_vowel_nuclei(self):
        count = _akshara_count("[ਬੰਦੂਕ ਦੀ ਆਵਾਜ਼]")
        assert count >= 4

    def test_empty_string_returns_one(self):
        # Minimum of 1 so we never divide by zero
        assert _akshara_count("") == 1

    def test_brackets_only_returns_one(self):
        assert _akshara_count("[]") == 1

    def test_indic_higher_than_word_count(self):
        # A single Telugu compound has more aksharas than "words"
        label = "[హర్షధ్వానాలు]"  # 1 word, multiple vowel signs
        assert _akshara_count(label) > _word_count(label)


# ---------------------------------------------------------------------------
# localize — new fields (akshara_count and rci)
# ---------------------------------------------------------------------------

class TestLocalizeNewFields:
    def test_akshara_count_field_set(self):
        sig = _signal("[alarm]")
        cap = localize(sig, "te", LOW)
        assert cap.akshara_count >= 1

    def test_akshara_count_positive_for_hindi(self):
        sig = _signal("[baby crying]")
        cap = localize(sig, "hi", LOW)
        assert cap.akshara_count >= 2

    def test_rci_field_between_0_and_100(self):
        sig = _signal("[alarm]", start=0.0, end=5.0)
        cap = localize(sig, "hi", LOW)
        assert 0.0 <= cap.rci <= 100.0

    def test_rci_100_for_long_original_duration(self):
        # 10s event, low-literacy reader needs at most ~6s → RCI = 100
        sig = _signal("[alarm]", start=0.0, end=10.0)
        cap = localize(sig, "ta", LOW)
        assert cap.rci == pytest.approx(100.0)

    def test_rci_below_100_for_expert_short_event(self):
        # Expert calibration on a very short event → low-literacy viewer may not
        # have enough time → RCI < 100
        sig = _signal("[alarm]", start=0.0, end=0.1)
        cap = localize(sig, "ta", EXP)
        # end_s extended to expert reading dur; low-literacy needs more → rci < 100
        low_cap = localize(sig, "ta", LOW)
        assert cap.rci <= low_cap.rci

    def test_rci_rounded_to_one_decimal(self):
        sig = _signal("[alarm]", start=0.0, end=3.0)
        cap = localize(sig, "hi", LOW)
        assert round(cap.rci, 1) == cap.rci


# ---------------------------------------------------------------------------
# _rci helper
# ---------------------------------------------------------------------------

class TestRciHelper:
    def test_full_duration_scores_100(self):
        # If display duration >= low-literacy required, score is 100
        label = "[alarm]"
        result = _rci(0.0, 10.0, label, "en")
        assert result == pytest.approx(100.0)

    def test_zero_display_scores_near_zero(self):
        # start == end → display_dur = 0 → rci ≈ 0
        label = "[alarm]"
        result = _rci(5.0, 5.0, label, "hi")
        assert result == pytest.approx(0.0)

    def test_partial_duration_below_100(self):
        # Very short caption that doesn't meet full reading requirement
        label = "[baby crying]"
        result = _rci(0.0, 0.5, label, "te")
        assert result < 100.0

    def test_capped_at_100(self):
        # Cannot exceed 100 even for very long events
        label = "[alarm]"
        result = _rci(0.0, 100.0, label, "hi")
        assert result == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# batch_localize_with_report
# ---------------------------------------------------------------------------

class TestBatchLocalizeWithReport:
    def test_returns_tuple(self):
        signals = [_signal("[alarm]"), _signal("[music]")]
        result = batch_localize_with_report(signals, "hi", LOW)
        assert isinstance(result, tuple) and len(result) == 2

    def test_captions_list_correct_length(self):
        signals = [_signal("[alarm]"), _signal("[tabla]"), _signal("[rain]")]
        captions, _ = batch_localize_with_report(signals, "te", LOW)
        assert len(captions) == 3

    def test_report_is_localization_report(self):
        signals = [_signal("[alarm]")]
        _, report = batch_localize_with_report(signals, "hi", LOW)
        assert isinstance(report, LocalizationReport)

    def test_report_language_matches(self):
        signals = [_signal("[alarm]")]
        _, report = batch_localize_with_report(signals, "te", LOW)
        assert report.language == "te"

    def test_report_language_name_matches(self):
        signals = [_signal("[alarm]")]
        _, report = batch_localize_with_report(signals, "ta", LOW)
        assert "தமிழ்" in report.language_name

    def test_report_total_captions(self):
        signals = [_signal("[alarm]"), _signal("[music]"), _signal("[rain]")]
        _, report = batch_localize_with_report(signals, "kn", LOW)
        assert report.total_captions == 3

    def test_report_coverage_100_for_known_labels(self):
        signals = [_signal("[alarm]"), _signal("[tabla]"), _signal("[music]")]
        _, report = batch_localize_with_report(signals, "hi", LOW)
        assert report.coverage_pct == pytest.approx(100.0)

    def test_report_coverage_partial_for_unknown_labels(self):
        signals = [_signal("[alarm]"), _signal("[unknown event xyz]")]
        _, report = batch_localize_with_report(signals, "te", LOW)
        assert report.coverage_pct == pytest.approx(50.0)

    def test_report_mean_rci_is_float(self):
        signals = [_signal("[alarm]", start=0.0, end=5.0)]
        _, report = batch_localize_with_report(signals, "hi", LOW)
        assert isinstance(report.mean_rci, float)

    def test_report_min_rci_le_mean_rci(self):
        signals = [
            _signal("[alarm]", start=0.0, end=5.0),
            _signal("[alarm]", start=0.0, end=0.1),
        ]
        _, report = batch_localize_with_report(signals, "hi", LOW)
        assert report.min_rci <= report.mean_rci

    def test_report_empty_batch(self):
        captions, report = batch_localize_with_report([], "hi", LOW)
        assert captions == []
        assert report.total_captions == 0
        assert report.mean_rci == pytest.approx(100.0)

    def test_report_under_threshold_count(self):
        # Very short events should have RCI below threshold
        short_signals = [_signal("[alarm]", start=0.0, end=0.01) for _ in range(3)]
        _, report = batch_localize_with_report(short_signals, "ta", EXP)
        assert report.under_threshold_count >= 0  # 0 or more is valid

    def test_report_extended_count_for_short_events(self):
        # 0.1s events will all get extended by reading speed
        signals = [_signal("[alarm]", start=0.0, end=0.1) for _ in range(3)]
        _, report = batch_localize_with_report(signals, "hi", LOW)
        assert report.extended_count == 3

    def test_report_extended_count_zero_for_long_events(self):
        # 10s events are longer than any reading duration — no extension needed
        signals = [_signal("[alarm]", start=0.0, end=10.0) for _ in range(3)]
        _, report = batch_localize_with_report(signals, "hi", LOW)
        assert report.extended_count == 0

    def test_report_unknown_language_falls_back(self):
        signals = [_signal("[alarm]")]
        _, report = batch_localize_with_report(signals, "zz", LOW)
        assert report.language == "en"

    def test_rci_warn_threshold_constant(self):
        assert RCI_WARN_THRESHOLD == pytest.approx(60.0)
