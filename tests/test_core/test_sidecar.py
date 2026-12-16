from pathlib import Path

import pytest

from videocaptioner.cli.commands import subtitle
from videocaptioner.core.sidecar import find_cover_file, find_metadata_file, preserve_sidecars


@pytest.mark.parametrize('stem', [
    'talk_to_build_an_app', 'talk_no_more_bugs', 'talk_is_old', 'talk_my_cut',
    'how_to', 'clip_no_audio', 'episode_no_001', 'talk_pt_001', 'talk_ch_001',
    'video_as', 'video_or', 'video_so', 'video_am', 'video_an', 'video_be', 'video_hi',
    'video.en-US-Latn-orig', 'video.en-words', 'video.zh-Hans-words',
])
def test_title_words_never_select_prefix_metadata(tmp_path, stem):
    for prefix in {'talk', 'how', 'clip', 'episode', 'video'}:
        (tmp_path / f'{prefix}.info.json').write_text('{}', encoding='utf-8')
    path = tmp_path / f'{stem}.srt'
    assert find_metadata_file(path, subtitle=True) is None
    exact = path.with_suffix('.info.json')
    exact.write_text('{}', encoding='utf-8')
    assert find_metadata_file(path, subtitle=True) == exact


@pytest.mark.parametrize('code', subtitle._LANG_MAP)
def test_all_generated_target_languages_select_base_metadata(tmp_path, code):
    metadata = tmp_path / 'video.info.json'
    metadata.write_text('{}', encoding='utf-8')
    assert find_metadata_file(tmp_path / f'video_{code}.srt', subtitle=True) == metadata


@pytest.mark.parametrize('suffix', ['.es-419.vtt', '.zh-Hans-CN.srt', '_en-US.srt', '_ja.srt'])
def test_bounded_language_subtags_select_base_metadata(tmp_path, suffix):
    metadata = tmp_path / 'video.info.json'
    metadata.write_text('{}', encoding='utf-8')
    assert find_metadata_file(tmp_path / f'video{suffix}', subtitle=True) == metadata


@pytest.mark.parametrize('stem,other', [('CLIP', 'clip'), ('straße', 'strasse')])
def test_cover_requires_exact_stem(tmp_path, monkeypatch, stem, other):
    names = {f'{stem}.JPG', f'{other}.jpg'}
    monkeypatch.setattr(Path, 'iterdir', lambda path: iter(path / name for name in names))
    monkeypatch.setattr(Path, 'is_file', lambda path: path.name in names)
    assert find_cover_file(tmp_path / f'{stem}.mp4') == tmp_path / f'{stem}.JPG'
    names.remove(f'{stem}.JPG')
    assert find_cover_file(tmp_path / f'{stem}.mp4') is None


def test_same_stem_lowercase_cover_suffix_wins(tmp_path, monkeypatch):
    names = {'CLIP.JPG', 'CLIP.jpg'}
    monkeypatch.setattr(Path, 'iterdir', lambda path: iter(path / name for name in names))
    monkeypatch.setattr(Path, 'is_file', lambda path: path.name in names)
    assert find_cover_file(tmp_path / 'CLIP.mp4') == tmp_path / 'CLIP.jpg'


@pytest.mark.parametrize('error', [PermissionError, OSError])
@pytest.mark.parametrize('extension', ['.jpg', '.JPG', None])
def test_unlistable_cover_directory_uses_direct_probes(tmp_path, monkeypatch, error, extension):
    cover = tmp_path / f'clip{extension}' if extension else None
    if cover:
        cover.write_bytes(b'cover')

    def denied(path):
        raise error('Offline directory listing denied')

    monkeypatch.setattr(Path, 'iterdir', denied)
    found = find_cover_file(tmp_path / 'clip.mp4')
    assert (found.read_bytes() if found else None) == (b'cover' if cover else None)
    metadata = tmp_path / 'input.info.json'
    metadata.write_text('{}', encoding='utf-8')
    preserve_sidecars(tmp_path / 'output.mp4', metadata, cover)
    assert (tmp_path / 'output.info.json').read_bytes() == metadata.read_bytes()


def test_inaccessible_cover_probes_return_none(tmp_path, monkeypatch):
    def denied(path, *args, **kwargs):
        raise PermissionError('Offline access denied')

    monkeypatch.setattr(Path, 'iterdir', denied)
    monkeypatch.setattr(Path, 'stat', denied)
    assert find_cover_file(tmp_path / 'clip.mp4') is None



@pytest.mark.parametrize("extension", [".JPG", ".JPEG", ".PNG", ".WEBP", ".jPeG"])
def test_cover_discovery_uses_actual_case_sensitive_entries(tmp_path, case_sensitive_covers, extension):
    video = tmp_path / "clip.mp4"
    cover = video.with_suffix(extension)
    cover.write_bytes(b"cover")
    assert find_cover_file(video) == cover
    assert find_cover_file(video).name == cover.name



def test_cover_priority_and_regular_files_even_on_windows(tmp_path, monkeypatch):
    names = {"clip.JPG", "clip.jpg", "clip.JPEG", "clip.PNG", "clip.WEBP", "clip.webp"}
    monkeypatch.setattr(Path, "iterdir", lambda path: iter(path / name for name in sorted(names, reverse=True)))
    monkeypatch.setattr(Path, "is_file", lambda path: path.name in names and path.name != "clip.jpg")
    assert find_cover_file(tmp_path / "clip.mp4").name == "clip.JPG"
    monkeypatch.setattr(Path, "is_file", lambda path: path.name in names)
    assert find_cover_file(tmp_path / "clip.mp4").name == "clip.jpg"
    names.difference_update({"clip.JPG", "clip.jpg"})
    assert find_cover_file(tmp_path / "clip.mp4").name == "clip.JPEG"
    names.remove("clip.JPEG")
    assert find_cover_file(tmp_path / "clip.mp4").name == "clip.PNG"
    names.remove("clip.PNG")
    assert find_cover_file(tmp_path / "clip.mp4").name == "clip.webp"



@pytest.mark.parametrize("suffix", [
    ".zh_CN.vtt", ".en_US.srt", ".EN.vtt", ".zh-Hans.srt", ".pt-BR.srt",
    ".ja.srt", ".ko.srt", ".zh.srt", "_optimized.srt", "_asr.srt", "_source.srt",
    "_processed.srt", "_localized.srt", "_dub_synced.srt", "_zh-Hans.srt", ".en-orig.vtt",
])
def test_real_language_and_generated_subtitle_metadata(tmp_path, suffix):
    metadata = tmp_path / "talk.info.json"
    metadata.write_text("{}", encoding="utf-8")
    path = tmp_path / f"talk{suffix}"
    assert find_metadata_file(path, subtitle=True) == metadata
    assert subtitle._find_auto_metadata_file(path) == metadata



@pytest.mark.parametrize("suffix", ["raw", "cut", "old", "v1", "new", "fix"])
def test_arbitrary_subtitle_suffix_does_not_select_other_video_metadata(tmp_path, suffix):
    (tmp_path / "talk.info.json").write_text("{}", encoding="utf-8")
    path = tmp_path / f"talk.{suffix}.srt"
    assert find_metadata_file(path, subtitle=True) is None
    exact = path.with_suffix(".info.json")
    exact.write_text("{}", encoding="utf-8")
    assert find_metadata_file(path, subtitle=True) == exact



def test_cover_discovery_ignores_image_directories(tmp_path, case_sensitive_covers):
    video = tmp_path / "clip.mp4"
    video.with_suffix(".JPG").mkdir()
    cover = video.with_suffix(".PNG")
    cover.write_bytes(b"cover")
    assert find_cover_file(video).name == "clip.PNG"
