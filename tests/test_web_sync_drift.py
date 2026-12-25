import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.presets import SETTING_OVERVIEWS
from core.web_sync import build_web_ui_js


def test_mega_enhancer_ui_matches_web_sync_byte_for_byte():
    js_path = os.path.join(ROOT, "web", "js", "mega_enhancer_ui.js")
    assert os.path.isfile(js_path)
    with open(js_path, "r", encoding="utf-8") as f:
        on_disk = f.read()
    expected = build_web_ui_js()
    assert on_disk == expected, (
        "web/js/mega_enhancer_ui.js drifted from core/web_sync.py! "
        "Re-run core.web_sync.sync_web_ui_js()."
    )


def test_mega_enhancer_ui_phase6_invariants():
    js_path = os.path.join(ROOT, "web", "js", "mega_enhancer_ui.js")
    with open(js_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Dead duplicated ALL_PRESET_DATA & legacy Canvas2D guide drawer removed
    assert "ALL_PRESET_DATA" not in src
    assert 'addDOMWidget(' in src and '"reference_guide_drawer"' in src
    assert "fitNodeHeightSafely" in src
    assert "onRemoved" in src
    # onConfigure restores locks without mutating loaded boolean toggles
    assert 'applyArchitectureWidgetLocks(this, archW ? archW.value : (isDiTNode ? "Anima" : "SDXL"), false)' in src
    # Full Bypass guide description synced with core/presets.py (0 hooks on partial & base)
    assert "0 hooks on partial passes & base" in SETTING_OVERVIEWS["highres_bbox_reduction"]
    assert "Full Bypass: 100% passthrough" in src
    assert "(partial & base)" in src


def test_lazy_modal_split_contracts():
    web_js = os.path.join(ROOT, "web", "js")
    inpaint_stub = os.path.join(web_js, "inpaint_studio_ui.js")
    regional_stub = os.path.join(web_js, "regional_prompter_ui.js")
    inpaint_modal = os.path.join(web_js, "modals", "inpaint_studio_modal.mjs")
    regional_modal = os.path.join(web_js, "modals", "regional_prompter_modal.mjs")

    for p in (inpaint_stub, regional_stub, inpaint_modal, regional_modal):
        assert os.path.isfile(p), f"Missing expected frontend file: {p}"

    # Eager stubs must stay tiny (< 8 KB) and dynamically import lazy .mjs modals
    assert os.path.getsize(inpaint_stub) < 8192
    assert os.path.getsize(regional_stub) < 8192

    with open(inpaint_stub, "r", encoding="utf-8") as f:
        is_src = f.read()
    assert 'import("./modals/inpaint_studio_modal.mjs")' in is_src
    assert "_urInpaintProtoPatched" in is_src

    with open(regional_stub, "r", encoding="utf-8") as f:
        rp_src = f.read()
    assert 'import("./modals/regional_prompter_modal.mjs")' in rp_src
    assert "onRemoved" in rp_src

    # Lazy .mjs modals must NOT register extensions directly (ComfyUI only auto-loads *.js,
    # and double registration would break lazy loading)
    with open(inpaint_modal, "r", encoding="utf-8") as f:
        im_src = f.read()
    assert "app.registerExtension" not in im_src
    assert "export async function openInpaintStudioFromNode" in im_src
    assert "_maskTintDirty" in im_src
    assert "_wsPreviewSeq" in im_src
    assert "maxUndoBytes" in im_src
    assert "_getScratchCanvas" in im_src
    assert "e.stopPropagation()" in im_src
    assert 'setAttribute("role", "dialog")' in im_src
    assert 'setAttribute("aria-modal", "true")' in im_src
    assert "stopImmediatePropagation" in im_src
    assert 'e.key === "Backspace" || e.key === "Delete"' in im_src
    assert '"pointerleave"' in im_src
    assert "!this.panDrag" in im_src
    assert "!this.cropDragMode" in im_src
    assert "this.panning" not in im_src
    assert "this.draggingCrop" not in im_src
    assert "if (e.ctrlKey || e.metaKey || e.altKey) return;" in im_src
    assert '"dragstart"' in im_src
    assert "this._updateStatusBar();" in im_src

    with open(regional_modal, "r", encoding="utf-8") as f:
        rm_src = f.read()
    assert "app.registerExtension" not in rm_src
    assert "export function openRegionalStudioModal" in rm_src
    assert "export function attachInlineStudioWidget" in rm_src
    assert "_checkerTileCache" in rm_src
    assert "isDragging" in rm_src
    assert "updateLayerRowInPlace" in rm_src
    assert "e.stopPropagation()" in rm_src
    assert 'setAttribute("role", "dialog")' in rm_src
    assert 'setAttribute("aria-modal", "true")' in rm_src
    assert "stopImmediatePropagation" in rm_src
    assert 'e.key === "Backspace" || e.key === "Delete"' in rm_src
    assert "if (e.ctrlKey || e.metaKey || e.altKey) return;" in rm_src
    assert '"dragstart"' in rm_src
    assert "user-select: none" in rm_src


def test_all_node_extensions_have_lifecycle_teardown():
    web_js = os.path.join(ROOT, "web", "js")
    for fname in (
        "mega_enhancer_ui.js",
        "regional_prompter_ui.js",
        "smart_detailer_ui.js",
        "smart_loader_ui.js",
        "lora_stacker_ui.js",
        "kromoss_artist_autocomplete.js",
    ):
        with open(os.path.join(web_js, fname), "r", encoding="utf-8") as f:
            src = f.read()
        assert "onRemoved" in src, f"{fname} missing onRemoved lifecycle teardown"
