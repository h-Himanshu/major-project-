from src.data.prepare_stage1 import add_bio_tags


def test_bio_tags():
    tokens, tags = add_bio_tags(
        "म बजार जान्छ",
        [{"start": 2, "end": 3, "type": "agreement"}],
    )
    assert tokens == ["म", "बजार", "जान्छ"]
    assert tags == ["O", "O", "B-ERR"]


def test_missing_word_tag():
    _, tags = add_bio_tags(
        "म जान्छ",
        [{"start": 1, "end": 2, "type": "missing_word"}],
    )
    assert tags == ["O", "B-MISS"]
