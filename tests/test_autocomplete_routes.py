import os
import pytest

from core.autocomplete_routes import (
    MAX_UPLOAD_BYTES,
    TAG_LIST_PRESETS,
    delete_autocomplete_file,
    find_pysssss_autocomplete_file,
    get_autocomplete_dir,
    list_autocomplete_files,
    sanitize_tag_filename,
    save_autocomplete_file,
    validate_download_url,
)

REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))


def test_presets_have_expected_upstream_urls():
    assert "danbooru" in TAG_LIST_PRESETS
    assert "e621" in TAG_LIST_PRESETS
    assert TAG_LIST_PRESETS["danbooru"]["filename"] == "danbooru.csv"
    assert TAG_LIST_PRESETS["e621"]["filename"] == "e621.csv"
    assert (
        TAG_LIST_PRESETS["danbooru"]["url"]
        == "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/danbooru.csv"
    )
    assert (
        TAG_LIST_PRESETS["e621"]["url"]
        == "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/e621.csv"
    )


def test_sanitize_tag_filename():
    assert sanitize_tag_filename("danbooru.csv") == "danbooru.csv"
    assert sanitize_tag_filename("my_tags.txt") == "my_tags.txt"
    assert sanitize_tag_filename("../../etc/passwd") == "passwd.csv"
    assert sanitize_tag_filename("nested/dir/e621.csv") == "e621.csv"
    assert sanitize_tag_filename("weird name!@#.json") == "weird_name.csv"
    assert sanitize_tag_filename("") == "custom.csv"
    assert sanitize_tag_filename("   ...   ") == "custom.csv"


def test_validate_download_url():
    valid = "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/e621.csv"
    assert validate_download_url(valid) == valid
    assert validate_download_url("http://example.com/tags.csv") == "http://example.com/tags.csv"

    for bad_url in [
        "",
        "file:///etc/passwd",
        "ftp://example.com/tags.csv",
        "javascript:alert(1)",
        "http://localhost:8188/tags.csv",
        "http://127.0.0.1/tags.csv",
        "http://0.0.0.0/tags.csv",
        "http://[::1]/tags.csv",
        "http://169.254.169.254/latest/meta-data/",
    ]:
        with pytest.raises(ValueError):
            validate_download_url(bad_url)


def test_save_list_and_delete_autocomplete_files(tmp_path):
    ac_dir = get_autocomplete_dir(str(tmp_path))
    assert list_autocomplete_files(ac_dir) == []

    sample_csv = b"masterpiece,0,100000,\nbest_quality,0,90000,high_quality\n\nfully_clothed,0,50000,\n"
    info = save_autocomplete_file(ac_dir, "sample_tags.csv", sample_csv)
    assert info["name"] == "sample_tags.csv"
    assert info["size_bytes"] == len(sample_csv)
    assert info["tag_count"] == 3

    listed = list_autocomplete_files(ac_dir)
    assert len(listed) == 1
    assert listed[0]["name"] == "sample_tags.csv"
    assert listed[0]["tag_count"] == 3
    assert listed[0]["size_bytes"] == len(sample_csv)

    # Non-csv/txt files placed manually should not be listed
    with open(os.path.join(ac_dir, "ignore.json"), "wb") as f:
        f.write(b"{}")
    assert len(list_autocomplete_files(ac_dir)) == 1

    # Delete works and returns False on missing file
    assert delete_autocomplete_file(ac_dir, "sample_tags.csv") is True
    assert delete_autocomplete_file(ac_dir, "sample_tags.csv") is False
    assert list_autocomplete_files(ac_dir) == []


def test_save_rejects_empty_and_oversized(tmp_path):
    ac_dir = get_autocomplete_dir(str(tmp_path))
    with pytest.raises(ValueError):
        save_autocomplete_file(ac_dir, "empty.csv", b"")
    with pytest.raises(ValueError):
        save_autocomplete_file(ac_dir, "huge.csv", b"a" * (MAX_UPLOAD_BYTES + 1))


def test_find_pysssss_autocomplete_file(tmp_path):
    pack_root = tmp_path / "Ultimate Refiner"
    pack_root.mkdir()
    assert find_pysssss_autocomplete_file(str(pack_root)) is None

    pysssss_user = tmp_path / "ComfyUI-Custom-Scripts" / "user"
    pysssss_user.mkdir(parents=True)
    word_file = pysssss_user / "autocomplete.txt"
    word_file.write_text("masterpiece,0,10000,\n", encoding="utf-8")

    found = find_pysssss_autocomplete_file(str(pack_root))
    assert found is not None
    assert os.path.realpath(found) == os.path.realpath(str(word_file))


def test_repo_bundles_no_csv_and_gitignores_user_data():
    gitignore_path = os.path.join(REPO_ROOT, ".gitignore")
    with open(gitignore_path, "r", encoding="utf-8") as f:
        gitignore_text = f.read()
    assert "user_data/" in gitignore_text

    # Confirm no .csv files are bundled inside the tracked repository folders
    for sub in ("core", "nodes", "web", "tests"):
        sub_dir = os.path.join(REPO_ROOT, sub)
        if not os.path.isdir(sub_dir):
            continue
        for root, _, files in os.walk(sub_dir):
            for fname in files:
                assert not fname.lower().endswith(".csv"), f"Unexpected bundled CSV: {os.path.join(root, fname)}"


def test_tag_autocomplete_js_guards_and_singleton():
    ac_js = os.path.join(REPO_ROOT, "web", "js", "tag_autocomplete_ui.js")
    ka_js = os.path.join(REPO_ROOT, "web", "js", "kromoss_artist_autocomplete.js")
    with open(ac_js, "r", encoding="utf-8") as f:
        ac_src = f.read()
    with open(ka_js, "r", encoding="utf-8") as f:
        ka_src = f.read()

    assert "yieldToCustomScripts: false" in ac_src
    assert "if (!window.__urTagAutocomplete)" in ac_src
    assert "urSkipTagAc" in ac_src
    assert "nodeCreated(node)" in ac_src
    assert "loadedGraphNode(node)" in ac_src
    assert "focusin" in ac_src
    assert 'ta.dataset.urSkipTagAc = "1"' in ka_src
