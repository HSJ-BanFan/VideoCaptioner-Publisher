import pytest

from videocaptioner.core.split.split_by_llm import _validate_split_result


def test_boundary_punctuation_is_allowed_without_rewriting_words():
    assert _validate_split_result(
        "the flowers are muted you can use your existing palette",
        ["the flowers are muted.", "you can use your existing palette."], 42, 28,
    )[0]


@pytest.mark.parametrize("source,changed", [
    ("use 1.5 pixels", "use 15 pixels"),
    ("do not change a lot", "do change a lot"),
    ("do not change a lot", "do not change alot"),
    ("don't change it", "dont change it"),
    ("use Unity textures", "use Unreal textures"),
    ("visit twitch.tv/", "visit twitch tv"),
    ("use v1.3.2", "use v132"),
    ("use -1.5 pixels", "use 1.5 pixels"),
    ("set opacity to 50%", "set opacity to 50"),
    ("use ratio 1:10", "use ratio 1 10"),
    ("read A/B", "read A B"),
])
def test_punctuation_tolerance_preserves_lexical_content(source, changed):
    assert not _validate_split_result(source, [changed], 42, 28)[0]


def test_chinese_punctuation_at_breaks_is_allowed():
    assert _validate_split_result("花朵需要柔和一些你可以使用现有调色盘", ["花朵需要柔和一些。", "你可以使用现有调色盘。"], 42, 28)[0]
