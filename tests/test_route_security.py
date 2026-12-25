import mimetypes
import os
import socket
import sys
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core import autocomplete_routes as ac
from core.template_routes import attach_web_extension_routes, attach_workflow_template_routes


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/tags.csv",
        "javascript:alert(1)",
        "http://127.0.0.1/tags.csv",
        "http://127.0.0.1:8188/api/system_stats",
        "http://localhost/tags.csv",
        "http://sub.localhost/tags.csv",
        "http://foo.internal/tags.csv",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/tags.csv",
        "http://172.16.0.1/tags.csv",
        "http://192.168.1.50/tags.csv",
        "http://[::1]/tags.csv",
        "http://[::ffff:127.0.0.1]/tags.csv",
        "http://0.0.0.0/tags.csv",
    ],
)
def test_validate_download_url_blocks_ssrf_targets(bad_url):
    with pytest.raises(ValueError):
        ac.validate_download_url(bad_url)


def test_validate_download_url_blocks_dns_rebinding_private_ip(monkeypatch):
    def fake_getaddrinfo(host, port, proto=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("10.20.30.40", port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(ValueError, match="restricted non-public IP"):
        ac.validate_download_url("https://rebind.attacker.example/tags.csv")


def test_validate_download_url_allows_public_ip(monkeypatch):
    def fake_getaddrinfo(host, port, proto=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    url = "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/e621.csv"
    assert ac.validate_download_url(url) == url
    assert ac.validate_download_url("https://93.184.216.34/tags.csv") == "https://93.184.216.34/tags.csv"


def test_safe_redirect_handler_blocks_ssrf_redirect():
    handler = ac._SafeRedirectHandler()
    req = urllib.request.Request("https://93.184.216.34/tags.csv")
    with pytest.raises(ValueError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:8188/free")


def test_count_nonempty_lines_caches_and_invalidates(tmp_path):
    p = tmp_path / "tags.csv"
    p.write_text("fox,0,100,\n\nwolf,0,90,\n", encoding="utf-8")
    ac._LINE_COUNT_CACHE.clear()

    assert ac._count_nonempty_lines(str(p)) == 2
    assert len(ac._LINE_COUNT_CACHE) == 1

    # Update content and bump mtime/size -> cache invalidates cleanly
    p.write_text("fox,0,100,\nwolf,0,90,\ndragon,0,80,\n", encoding="utf-8")
    assert ac._count_nonempty_lines(str(p)) == 3
    # Old entry for same realpath should be pruned
    assert len(ac._LINE_COUNT_CACHE) == 1


def test_save_autocomplete_file_atomic_write_no_temp_leftovers(tmp_path):
    info = ac.save_autocomplete_file(str(tmp_path), "my_tags.csv", b"fox,0,10,\nwolf,0,5,\n")
    assert info["name"] == "my_tags.csv"
    assert info["tag_count"] == 2
    files = os.listdir(tmp_path)
    assert files == ["my_tags.csv"]


def test_template_routes_constrained_regex_does_not_shadow_other_packs(tmp_path):
    aiohttp_web = pytest.importorskip("aiohttp.web")

    wf_dir = tmp_path / "example_workflows"
    wf_dir.mkdir()
    (wf_dir / "1_Starter.json").write_text('{"nodes": []}', encoding="utf-8")

    routes = aiohttp_web.RouteTableDef()
    app = aiohttp_web.Application()
    ok = attach_workflow_template_routes(routes, app, "Hydra's Refiner Nodes", str(wf_dir))
    assert ok is True
    app.add_routes(routes)

    # Verify registered route pattern is strictly scoped to module name (never greedy {module})
    res = list(app.router.resources())[0]
    pattern_str = getattr(res, "_pattern", None).pattern if getattr(res, "_pattern", None) else str(res)
    assert "Hydra" in pattern_str

    # Check matching against real aiohttp router resource
    assert res._match("/workflow_templates/Hydra's Refiner Nodes/1_Starter.json") is not None
    assert res._match("/workflow_templates/Hydra%27s%20Refiner%20Nodes/1_Starter.json") is not None
    assert res._match("/workflow_templates/SomeOtherPack/1_Starter.json") is None


def test_web_extension_routes_space_apostrophe_safe_and_scoped(tmp_path):
    aiohttp_web = pytest.importorskip("aiohttp.web")

    web_dir = tmp_path / "web"
    (web_dir / "js" / "modals").mkdir(parents=True)
    (web_dir / "js" / "modals" / "inpaint_studio_modal.mjs").write_text("export const x = 1;", encoding="utf-8")

    routes = aiohttp_web.RouteTableDef()
    app = aiohttp_web.Application()
    ok = attach_web_extension_routes(routes, app, "Ultimate Refiner", str(web_dir))
    assert ok is True
    app.add_routes(routes)

    res = list(app.router.resources())[0]
    assert res._match("/extensions/Ultimate Refiner/js/modals/inpaint_studio_modal.mjs") is not None
    assert res._match("/extensions/Ultimate%20Refiner/js/modals/inpaint_studio_modal.mjs") is not None
    assert res._match("/extensions/OtherPack/js/modals/inpaint_studio_modal.mjs") is None


def test_regional_prompter_has_no_duplicate_workflow_template_route():
    rp_path = os.path.join(ROOT, "nodes", "regional_prompter_node.py")
    with open(rp_path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "/workflow_templates/" not in src


def test_init_registers_mjs_mime_and_uses_package_guard():
    init_path = os.path.join(ROOT, "__init__.py")
    with open(init_path, "r", encoding="utf-8") as f:
        src = f.read()
    assert 'if __package__:' in src
    assert 'mimetypes.add_type("application/javascript", ".mjs")' in src

    # Ensure mimetypes actually maps .mjs to a JavaScript MIME type once registered
    mimetypes.add_type("application/javascript", ".mjs")
    mime, _ = mimetypes.guess_type("inpaint_studio_modal.mjs")
    assert mime in ("application/javascript", "text/javascript")
