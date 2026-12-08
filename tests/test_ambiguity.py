"""D7 Stage 7f: ambiguity groups, forced romanization, sense scoring, data planning, the amb_test file.

Pure Python except the last test, which imports finetune.stage7f (no network) to check its configs agree.
"""

import math

import pytest

from data.config import load_config
from data.hinglish.ambiguity import (ForcedRomanizer, balance, check_amb_test, find_targets, form_index,
                                     form_pattern, load_groups, plan_sense, read_amb_test, score_sentence,
                                     summarize)
from data.hinglish.romanize import build_sampler, seeded_rng
from data.normalize import normalize
from eval.translit_eval import word_key

ACFG = load_config("configs/ambiguity.yaml")
GEN = load_config("configs/hinglish_data.yaml")["generator"]
B = ACFG["build"]
GROUPS = load_groups(ACFG)
REG = load_groups(ACFG, "regression_groups")
ALL = {**GROUPS, **REG}


def test_groups_load_and_forms_are_unique():
    assert {"pita", "kam", "hal", "kaha", "chita"} <= set(GROUPS) and {"main", "ki"} <= set(REG)
    idx = form_index(ALL)                                  # raises if a form is in two groups
    assert idx[word_key("कहां")] == ("kaha", "कहाँ") and idx[word_key("पीता")] == ("pita", "पीता")
    assert all(len(g.senses) == 2 and set(g.gloss) == set(g.senses) for g in ALL.values())


def test_form_pattern_matches_whole_words_only():
    pat, exact = form_pattern(GROUPS)
    assert find_targets("वह रोज़ शराब पीता है।", pat, exact) == [("pita", "पीता")]
    assert find_targets("उसका काम कम है", pat, exact) == [("kam", "काम"), ("kam", "कम")]
    assert find_targets("तुम कहां हो?", pat, exact) == [("kaha", "कहाँ")]
    assert find_targets("चिता।", pat, exact) == [("chita", "चिता")]
    assert find_targets("कमरा साफ़ करो, पिताजी आए, पहले हलवा", pat, exact) == []   # inside longer words


def test_forced_romanizer_uses_the_group_spelling():
    lex = build_sampler({normalize("पीता"): {"peeta": 5}})
    always = ForcedRomanizer(lex, GEN, GROUPS, 1.0).sentence("वह शराब पीता है", seeded_rng(1, "x"), level="clean")
    never = ForcedRomanizer(lex, GEN, GROUPS, 0.0).sentence("वह शराब पीता है", seeded_rng(1, "x"), level="clean")
    assert "pita" in always.rom.split() and "peeta" in never.rom.split()
    r = ForcedRomanizer(lex, GEN, GROUPS, 0.7)
    share = sum("pita" in r.sentence("पीता", seeded_rng(2, i), level="clean").rom.split() for i in range(2000)) / 2000
    assert 0.65 < share < 0.75
    assert ForcedRomanizer(lex, GEN, {}, 1.0).sentence("पीता", seeded_rng(3), level="clean").rom == "peeta"


def test_score_sentence_counts_the_sense_at_the_ambiguous_word():
    rom, ref = "wo pita hai, isliye uska liver kharab hai", "वह पीता है, इसलिए उसका लिवर खराब है"
    assert score_sentence(rom, ref, ref, GROUPS) == [{"group": "pita", "sense": "पीता", "position": 1, "correct": True}]
    assert [x["correct"] for x in score_sentence(rom, ref, "वह पिता है, इसलिए उसका लिवर खराब है", GROUPS)] == [False]
    other_words_wrong = score_sentence(rom, ref, "वो पीता हे, इसलिये उसका लीवर खराब है", GROUPS)
    assert [x["correct"] for x in other_words_wrong] == [True]
    variant = score_sentence("tum kaha ho", "तुम कहाँ हो", "तुम कहां हो", GROUPS)
    assert variant == [{"group": "kaha", "sense": "कहाँ", "position": 1, "correct": True}]
    assert score_sentence("tum kahan ho", "तुम कहाँ हो", "तुम कहाँ हो", GROUPS) == []   # not the group spelling
    assert score_sentence("a b c", "क ख", "क ख", GROUPS) is None                     # not aligned


def test_summarize_macro_and_micro():
    scored = [[{"group": "pita", "sense": "पिता", "position": 0, "correct": True}],
              [{"group": "pita", "sense": "पीता", "position": 0, "correct": False}],
              [{"group": "pita", "sense": "पीता", "position": 0, "correct": True}], None]
    out = summarize(scored, {"pita": GROUPS["pita"]})
    assert (out["sentences"], out["unaligned"], out["occurrences"], out["errors"]) == (4, 1, 3, 1)
    senses = out["groups"]["pita"]["senses"]
    assert senses["पिता"]["acc"] == 1.0 and senses["पीता"]["acc"] == 0.5 and senses["पीता"]["gloss"] == "drinks"
    assert out["macro"] == 0.75 and out["micro"] == round(2 / 3, 4)
    assert summarize(scored, {"kam": GROUPS["kam"]})["macro"] is None


def test_plan_sense_dev_cap_repeats_and_drop():
    big = [f"s{i}" for i in range(10000)]
    p = plan_sense(big, B)
    assert p["dev"] == big[:B["dev_per_sense"]] and len(p["train"]) == B["cap_per_sense"]
    assert all(r == 0 for _, r in p["train"]) and not {s for s, _ in p["train"]} & set(p["dev"])
    small = [f"s{i}" for i in range(500)]
    p = plan_sense(small, B)
    uniq = 500 - B["dev_per_sense"]
    assert p["repeats"] == min(B["repeat_max"], math.ceil(B["min_per_sense"] / uniq))
    assert len(p["train"]) == min(B["min_per_sense"], uniq * p["repeats"])
    assert {r for _, r in p["train"]} == set(range(p["repeats"]))
    few = [f"s{i}" for i in range(150)]                      # usable, but too few to give amb_dev examples
    assert plan_sense(few, B)["dev"] == [] and not plan_sense(few, B)["dropped"]
    assert plan_sense(few[:B["min_usable_per_sense"] - 1], B)["dropped"]


def test_balance_trims_the_larger_sense():
    out = balance({"a": list(range(1000)), "b": list(range(300))}, 2.0)
    assert out["a"] == list(range(600)) and out["b"] == list(range(300))
    assert balance({"a": [1, 2], "b": [3, 4, 5]}, 2.0) == {"a": [1, 2], "b": [3, 4, 5]}


def test_amb_test_file_is_consistent():
    rows = read_amb_test(ACFG["data"]["amb_test"])
    assert check_amb_test(rows, ALL) == []
    assert len({r["rom"] for r in rows}) == len(rows)
    for rom, g in GROUPS.items():
        for s in g.senses:
            mine = [r for r in rows if r["group"] == rom and r["sense"] == s]
            assert len(mine) >= 6 and {r["clue"] for r in mine} >= {"before", "after"}, (rom, s)
    by_rom = {r["rom"]: r for r in rows}
    assert {s["rom"] for pair in ACFG["showcase"] for s in pair} <= set(by_rom)
    for pair in ACFG["showcase"]:                            # minimal pairs: one Roman word, two different words
        a, b = (by_rom[s["rom"]] for s in pair)
        assert len(pair) == 2 and a["group"] == b["group"] in GROUPS and a["sense"] != b["sense"], pair
        assert all(s["meaning"] for s in pair)
    assert 15 <= len(ACFG["showcase"]) <= 24                # 20 at release + 4 added after it
    roms = [s["rom"] for pair in ACFG["showcase"] for s in pair]
    assert len(roms) == len(set(roms))
    bad = [{"line": 1, "rom": "wo pita hai", "dev": "वह पिता है", "group": "pita", "sense": "पीता", "clue": "after"}]
    assert check_amb_test(bad, ALL) and check_amb_test([{**bad[0], "dev": "वह पीता"}], ALL)


def test_stage7f_configs_agree():
    import finetune.stage7f as f
    base, amb = load_config("configs/sft.yaml"), load_config("configs/sft_amb.yaml")
    assert amb["data"]["path"] == f.OUT_PATH == ACFG["data"]["out_path"]
    assert {**amb, "data": {**amb["data"], "path": base["data"]["path"]}} == base
    assert ACFG["train"]["init"] == "run:main/best"


@pytest.mark.parametrize("init, expected", [("run:main", "d7/main/final/model.pt"),
                                            ("run:main/best", "d7/main/best/model.pt")])
def test_sft_init_path(init, expected, monkeypatch):
    from finetune import sft
    seen = {}

    def fake_download(repo, path, *a, **k):
        seen["path"] = path
        raise RuntimeError("stop")

    monkeypatch.setattr(sft.hub, "download", fake_download)
    with pytest.raises(RuntimeError, match="stop"):
        sft.build_model(init, "B", None, load_config("configs/sft.yaml"), None, 0)
    assert seen["path"] == expected
