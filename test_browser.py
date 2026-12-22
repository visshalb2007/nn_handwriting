"""Playwright browser tests for the character playground.

These tests exercise real rendering, pointer drawing, mode switching, lazy
loading, replay checkpoints, weight inspection, evaluation filters, shortcuts,
demo playback and responsive layout in headless Chromium.

Run with:  pytest -q test_browser.py
Requires:  pip install playwright && playwright install chromium
           (or `pip install -r requirements-browser.txt`)
They are separate from the Node/Python core tests; if Playwright or Chromium is
not installed, this module skips cleanly.
"""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parent


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: D401
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


@pytest.fixture(scope="session")
def base_url():
    handler = functools.partial(_QuietHandler, directory=str(ROOT))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # pragma: no cover - environment dependent
            pytest.skip(f"Chromium unavailable for Playwright: {exc}")
        yield browser
        browser.close()


@pytest.fixture
def open_page(browser, base_url):
    contexts = []

    def _open(fragment="digits", viewport=(1440, 1010), **context_opts):
        ctx = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]}, **context_opts)
        contexts.append(ctx)
        page = ctx.new_page()
        errors = []
        requests = []
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("request", lambda r: requests.append(r.url))
        page.goto(f"{base_url}/index.html#{fragment}")
        wait_ready(page)
        return page, errors, requests, ctx

    yield _open
    for ctx in contexts:
        ctx.close()


def wait_ready(page, timeout=20000):
    page.wait_for_function(
        "() => window.__PLAYGROUND__ && window.__PLAYGROUND__.state.session && !window.__PLAYGROUND__.state.ui.loading",
        timeout=timeout,
    )
    page.wait_for_timeout(160)


def wait_mode(page, mode_id, timeout=20000):
    page.wait_for_function(
        "(m) => window.__PLAYGROUND__ && window.__PLAYGROUND__.state.session && "
        "window.__PLAYGROUND__.state.modeId === m && !window.__PLAYGROUND__.state.ui.loading",
        arg=mode_id,
        timeout=timeout,
    )
    page.wait_for_timeout(180)


def ev(page, expression, arg=None):
    return page.evaluate(expression, arg) if arg is not None else page.evaluate(expression)


def ev_async(page, expression, arg=None):
    return page.evaluate(expression, arg) if arg is not None else page.evaluate(expression)


def pad_stroke(page, points):
    box = page.locator("#padCanvas").bounding_box()
    x, y = points[0]
    page.mouse.move(box["x"] + x * box["width"] / 320, box["y"] + y * box["height"] / 320)
    page.mouse.down()
    for x, y in points[1:]:
        page.mouse.move(box["x"] + x * box["width"] / 320, box["y"] + y * box["height"] / 320, steps=4)
    page.mouse.up()


def draw_three(page):
    pad_stroke(page, [(120, 76), (150, 60), (185, 58), (215, 72), (224, 100), (206, 128), (176, 144), (152, 150)])
    pad_stroke(page, [(152, 150), (186, 154), (214, 170), (228, 198), (220, 228), (194, 250), (158, 258), (122, 250), (100, 234)])
    page.wait_for_timeout(180)


def no_errors(errors):
    assert errors == [], "browser errors:\n" + "\n".join(errors[:10])


def canvas_is_not_blank(page, selector):
    return ev(
        page,
        """(sel) => { const c=document.querySelector(sel); const ctx=c.getContext('2d'); const d=ctx.getImageData(0,0,Math.min(c.width,300),Math.min(c.height,200)).data; let non=0; for(let i=3;i<d.length;i+=4) if(d[i]>10) non++; return non; }""",
        selector,
    )


# --------------------------------------------------------------------- tests


def test_boot_digits_identity_lazy_loading_and_no_errors(open_page):
    page, errors, requests, _ = open_page("digits")
    assert page.title() == "Handwritten digits · neural network demo"
    assert page.locator("#pageTitle").inner_text().replace("\n", " ").strip() == "Handwritten digits"
    assert ev(page, "document.getElementById('brandArch').textContent") == "144 → 32 → 16 → 10"
    assert "10 output classes" in ev(page, "modeSubtitle.textContent")
    assert ev(page, "typeof __PLAYGROUND__.state.session.meta.title") == "string"
    assert ev(page, "__PLAYGROUND__.state.session.meta.title") == "Handwritten digits"
    assert ev(page, "__PLAYGROUND__.state.session.meta.architecture.join(',')") == "144,32,16,10"
    assert ev(page, "document.querySelectorAll('.prob-row').length") == 10
    assert ev(page, "[...document.querySelectorAll('.prob-row')].filter(r => !r.hidden).length") == 5
    assert ev(page, "document.querySelectorAll('.mini-cell').length") == 144
    assert ev(page, "predDigit.textContent") == "3"
    assert ev(page, "!predDigit.classList.contains('is-empty')")
    assert ev(page, "parseFloat(confValue.textContent)") > 99.0
    assert "Held-out test sample" in ev(page, "predNote.textContent")
    assert "true 3" in ev(page, "predNote.textContent")
    assert "144 / 32" not in ev(page, "activeLine.textContent")
    assert " / 32 active · " in ev(page, "activeLine.textContent")
    assert canvas_is_not_blank(page, "#networkCanvas") > 500
    assert canvas_is_not_blank(page, "#weightSpark") > 20
    assert canvas_is_not_blank(page, "#lossSpark") > 20
    assert canvas_is_not_blank(page, "#heatmapCanvas") > 100
    assert canvas_is_not_blank(page, "#confusionCanvas") > 100
    assert ev(page, "document.querySelectorAll('.metric').length") == 8
    assert ev(page, "document.querySelectorAll('.sample-card').length") == 24
    assert ev(page, "document.querySelectorAll('.pair-item').length") > 0
    # Lazy loading: only the digits pack is fetched at boot.
    model_requests = [u for u in requests if "/assets/models/" in u]
    assert any(u.endswith("/registry.json") for u in model_requests)
    assert any(u.endswith("/digits.json") for u in model_requests)
    assert not any(u.endswith(("/upper.json", "/lower.json", "/mixed.json")) for u in model_requests)
    no_errors(errors)


def test_mode_switcher_case_selector_identity_and_model_cache(open_page):
    page, errors, requests, _ = open_page("digits")
    page.locator("#groupAlphabet").click()
    wait_mode(page, "upper")
    assert "Handwritten alphabets" in page.title() and "Uppercase" in page.title()
    assert ev(page, "titleAccent.textContent") == "alphabets"
    assert ev(page, "brandArch.textContent") == "400 → 96 → 48 → 26"
    assert "26 output classes" in ev(page, "modeSubtitle.textContent")
    assert "Uppercase A–Z" in ev(page, "modeSubtitle.textContent")
    assert ev(page, "caseWrap.classList.contains('is-open')")
    assert ev(page, "document.querySelector('#caseSwitch [data-mode=upper]').getAttribute('aria-selected')") == "true"
    assert ev(page, "document.querySelectorAll('.mini-cell').length") == 400
    assert ev(page, "document.querySelector('.mini-grid').dataset.side") == "20"
    assert ev(page, "document.querySelectorAll('#heatmapLayerSwitch .seg-btn:not([hidden])').length") == 3
    assert ev(page, "__PLAYGROUND__.state.session.classes.length") == 26
    # Initial alphabet sample is a clear, high-confidence held-out example.
    assert ev(page, "parseFloat(confValue.textContent)") >= 90.0
    assert ev(page, "uncertaintyBadge.hidden") is True
    # Switch to lower.
    page.locator("#caseSwitch [data-mode='lower']").click()
    wait_mode(page, "lower")
    assert "Lowercase" in page.title() and "a–z" in ev(page, "modeSubtitle.textContent")
    assert ev(page, "__PLAYGROUND__.state.session.classes[0]") == "a"
    assert ev(page, "__PLAYGROUND__.state.session.classes.length") == 26
    # Switch to mixed.
    page.locator("#caseSwitch [data-mode='mixed']").click()
    wait_mode(page, "mixed")
    assert "Mixed case" in page.title()
    assert ev(page, "brandArch.textContent") == "400 → 128 → 64 → 52"
    assert "52 output classes" in ev(page, "modeSubtitle.textContent")
    assert ev(page, "__PLAYGROUND__.state.session.classes[0] + __PLAYGROUND__.state.session.classes[26]") == "Aa"
    assert ev(page, "document.querySelectorAll('.prob-row').length") == 52
    assert ev(page, "document.querySelectorAll('#heatmapLayerSwitch .seg-btn:not([hidden])').length") == 3
    assert ev(page, "document.querySelectorAll('.pair-item').length") == 12
    assert ev(page, "document.querySelectorAll('.sample-card').length") == 24
    assert "81.86%" in ev(page, "scoreLine.textContent")
    assert "10,595 misclassified" in ev(page, "scoreLine.textContent")
    # Back to upper: cached, no duplicate fetch.
    page.locator("#caseSwitch [data-mode='upper']").click()
    wait_mode(page, "upper")
    # Back to digits via group tab.
    page.locator("#groupDigits").click()
    wait_mode(page, "digits")
    assert ev(page, "titleAccent.textContent") == "digits"
    assert not ev(page, "caseWrap.classList.contains('is-open')")
    assert "10 output classes" in ev(page, "modeSubtitle.textContent")
    assert "144 → 32 → 16 → 10" in ev(page, "brandArch.textContent")
    for m in ("digits", "upper", "lower", "mixed"):
        assert sum(1 for u in requests if u.endswith(f"/{m}.json")) == 1, f"{m}.json should be fetched exactly once"
    no_errors(errors)


def test_digits_drawing_undo_clear_my_tests_and_reuse(open_page):
    page, errors, _, _ = open_page("digits")
    draw_three(page)
    state = ev(page, "({src:__PLAYGROUND__.state.input.source, strokes:__PLAYGROUND__.pad.strokes.length, pred:predDigit.textContent, conf:parseFloat(confValue.textContent), pad:padMode.textContent, undo:undoBtn.disabled, live:livePrediction.textContent, cells:[...document.querySelectorAll('.mini-cell')].map(c=>c.style.backgroundColor)})")
    assert state["src"] == "drawing" and state["strokes"] == 2
    assert state["pred"] == "3" and state["conf"] > 90.0
    assert state["pad"] == "Your drawing" and state["undo"] is False
    assert "Prediction: 3." in state["live"] and len(set(state["cells"])) > 3
    assert ev(page, "document.querySelectorAll('.prob-row.is-winner .prob-digit')[0].textContent") == "3"
    # Undo once -> still drawing, one stroke, a real prediction; undo twice -> empty.
    page.locator("#undoBtn").click()
    page.wait_for_timeout(160)
    assert ev(page, "__PLAYGROUND__.pad.strokes.length") == 1
    assert ev(page, "__PLAYGROUND__.state.input.source") == "drawing"
    assert ev(page, "!predDigit.classList.contains('is-empty')")
    page.locator("#undoBtn").click()
    page.wait_for_timeout(160)
    assert ev(page, "__PLAYGROUND__.pad.strokes.length") == 0
    assert ev(page, "__PLAYGROUND__.state.input.features") is None
    assert ev(page, "predDigit.classList.contains('is-empty')")
    assert ev(page, "undoBtn.disabled")
    # Draw and Clear -> archived in My Tests.
    draw_three(page)
    page.locator("#clearBtn").click()
    page.wait_for_timeout(200)
    s = ev(page, "({src:__PLAYGROUND__.state.input.source, tests:__PLAYGROUND__.state.myTests.digits.length, cards:document.querySelectorAll('.test-card').length, slots:document.querySelectorAll('.test-slot').length, count:myTestsCount.textContent, txt:document.querySelector('.test-card')?.textContent, live:livePrediction.textContent, pred:predDigit.textContent, pad:padMode.textContent})")
    assert s["src"] == "blank" and s["tests"] == 1 and s["cards"] == 1 and s["slots"] == 5
    assert s["count"] == "1 / 6" and "→" in s["txt"] and "3" in s["txt"]
    assert "Saved drawing to My Tests" in s["live"]
    assert s["pred"] == "–" and s["pad"] == "Waiting for ink"
    assert ev(page, "document.querySelector('.test-thumb').src.startsWith('data:image/png')")
    # Clear again with no drawing does not add an entry.
    page.locator("#clearBtn").click()
    page.wait_for_timeout(120)
    assert ev(page, "__PLAYGROUND__.state.myTests.digits.length") == 1
    # Save a second drawing, then reload it from My Tests.
    draw_three(page)
    page.locator("#clearBtn").click()
    page.wait_for_timeout(150)
    assert ev(page, "__PLAYGROUND__.state.myTests.digits.length") == 2
    page.locator(".test-card").nth(1).click()
    page.wait_for_timeout(200)
    m = ev(page, "({src:__PLAYGROUND__.state.input.source, pad:padMode.textContent, strokes:__PLAYGROUND__.pad.strokes.length, pred:predDigit.textContent, note:predNote.textContent, active:document.querySelectorAll('.test-card.is-active').length, live:livePrediction.textContent})")
    assert m["src"] == "mine" and m["pad"] == "My tests" and m["strokes"] == 2
    assert m["pred"] == "3" and "From My Tests" in m["note"] and m["active"] == 1
    assert "Saved drawing loaded" in m["live"]
    # Clear a reloaded saved drawing without edits: no duplicate.
    page.locator("#clearBtn").click()
    page.wait_for_timeout(150)
    assert ev(page, "__PLAYGROUND__.state.myTests.digits.length") == 2
    # Draw again, switch to alphabet without clearing -> stale input cleared, explicit Reuse drawing offered.
    draw_three(page)
    page.locator("#groupAlphabet").click()
    wait_mode(page, "upper")
    r = ev(page, "({src:__PLAYGROUND__.state.input.source, pred:predDigit.textContent, pad:padMode.textContent, reuseHidden:reuseBtn.hidden, strokes:__PLAYGROUND__.pad.strokes.length, live:livePrediction.textContent, digitsTests:__PLAYGROUND__.state.myTests.digits.length, upperTests:__PLAYGROUND__.state.myTests.upper.length})")
    assert r["src"] == "sample" and r["pad"] == "Held-out sample"
    assert r["reuseHidden"] is False
    assert r["strokes"] == 0 and r["live"] == ""
    assert r["digitsTests"] == 2 and r["upperTests"] == 0
    # Reuse the digit-3 strokes in the uppercase model -> fresh inference, stroke count 2, no archive yet.
    page.locator("#reuseBtn").click()
    page.wait_for_timeout(260)
    u = ev(page, "({src:__PLAYGROUND__.state.input.source, pad:padMode.textContent, strokes:__PLAYGROUND__.pad.strokes.length, pred:predDigit.textContent, conf:parseFloat(confValue.textContent), reuseHidden:reuseBtn.hidden, note:predNote.textContent, live:livePrediction.textContent, editable:__PLAYGROUND__.pad.isEditable})")
    assert u["src"] == "drawing" and u["pad"] == "Your drawing" and u["strokes"] == 2
    assert u["reuseHidden"] is True and u["editable"] is True
    assert "Previous drawing reused" in u["live"] and "Your drawing" in u["note"]
    page.locator("#clearBtn").click()
    page.wait_for_timeout(150)
    assert ev(page, "__PLAYGROUND__.state.myTests.upper.length") == 1
    assert ev(page, "__PLAYGROUND__.state.myTests.digits.length") == 2
    no_errors(errors)


def test_replay_loads_real_checkpoint_parameters_and_live_inference(open_page):
    page, errors, _, _ = open_page("upper")
    # Initial held-out sample.
    init = ev(page, "({id:__PLAYGROUND__.state.input.sampleId, pred:predDigit.textContent, epoch:__PLAYGROUND__.state.epoch, final:__PLAYGROUND__.state.session.finalEpoch})")
    assert init["epoch"] == init["final"] == 28
    assert ev(page, "liveCkptBadge.hidden")
    # Scrub to epoch 0.
    ev(page, "() => { const s=document.getElementById('epochSlider'); s.value='0'; s.dispatchEvent(new Event('input',{bubbles:true})); }")
    page.wait_for_timeout(260)
    r = ev(page, """() => { const P=__PLAYGROUND__, s=P.state, S=s.session, inf=s.inference; const p0=S.getParams(0), pf=S.topParams;
      return {epoch:s.epoch, slider:epochSlider.value, epochTxt:epochCurrent.textContent, liveBadge:!liveCkptBadge.hidden, badgeTxt:liveCkptBadge.textContent,
        pred: inf ? S.classes[inf.pred] : null, refPred: S.classes[S.inferSample(s.input.sampleId, 0).pred],
        maxDiff: inf ? Math.max(...Array.from(inf.probs, (v,c)=>Math.abs(v-S.inferSample(s.input.sampleId,0).probs[c]))) : 99,
        paramsDiffer: p0 !== pf, finalW: S.topParams[0], epoch0W: p0[0], wName: weightName.textContent, wVal: weightValue.textContent,
        wEpoch: P.weights.epoch, hmEpoch: heatmapCanvas.getAttribute('aria-label'), note:predNote.textContent, active:activeLine.textContent,
        stats:[trainLossStat.textContent, evalLossStat.textContent, evalAccStat.textContent], accBadge:accBadge.textContent, replayNote:replayNote.textContent,
        trueTag:trueTag.hidden?null:trueTagValue.textContent, callTag:callTag.hidden?null:callTagValue.textContent}; }""")
    assert r["epoch"] == 0 and r["slider"] == "0" and r["epochTxt"] == "0"
    assert r["liveBadge"] is True and "epoch 0" in r["badgeTxt"]
    assert r["paramsDiffer"] is True and abs(r["finalW"] - r["epoch0W"]) > 1e-4
    assert r["pred"] == r["refPred"] and r["maxDiff"] < 1e-12
    assert "epoch 0 checkpoint" in r["note"] and "incorrect" in r["note"]  # the probe sample is wrong under the init weights
    assert r["callTag"] is not None and r["trueTag"] == "A"
    assert r["wEpoch"] == 0 and "epoch 0" in r["hmEpoch"]
    assert "Earlier epoch loaded" in r["replayNote"] and r["accBadge"].startswith("Val ")
    # Weight readout equals the real checkpoint weight at epoch 0.
    series = ev(page, "() => { const w=__PLAYGROUND__.weights; return {s: w._weightSeries(w.layer, w.selected.col, w.selected.row), t: w._targetInfo().name}; }")
    assert ev(page, "__PLAYGROUND__.weights.getSelection().name") == series["t"]
    assert abs(float(r["wVal"].replace("\u2212", "-").replace("+", "")) - series["s"][0]) < 6e-5
    # Auto-play at 2x from epoch 0 advances using real checkpoints.
    page.locator("#speedControl [data-speed='2']").click()
    page.locator("#replayBtn").click()
    page.wait_for_timeout(700)
    play = ev(page, "({epoch:__PLAYGROUND__.state.epoch, playing:__PLAYGROUND__.replay.playing, pred:predDigit.textContent, src:__PLAYGROUND__.state.input.source})")
    assert play["playing"] is True and play["epoch"] >= 2
    assert ev(page, "__PLAYGROUND__.replay.speed") == 2
    page.locator("#replayBtn").click()
    paused = ev(page, "__PLAYGROUND__.state.epoch")
    page.wait_for_timeout(300)
    assert ev(page, "__PLAYGROUND__.state.epoch") == paused
    # Jump to final epoch: live checkpoint badge hides, prediction returns to final reference.
    ev(page, "() => { const s=document.getElementById('epochSlider'); s.value=s.max; s.dispatchEvent(new Event('input',{bubbles:true})); }")
    page.wait_for_timeout(200)
    assert ev(page, "liveCkptBadge.hidden")
    assert ev(page, "predDigit.textContent") == init["pred"]
    assert ev(page, "__PLAYGROUND__.state.epoch") == 28
    # Digits replay also has checkpoints (epoch 0 differs from final).
    page.locator("#groupDigits").click()
    wait_mode(page, "digits")
    ev(page, "() => { const s=document.getElementById('epochSlider'); s.value='0'; s.dispatchEvent(new Event('input',{bubbles:true})); }")
    page.wait_for_timeout(200)
    assert ev(page, "__PLAYGROUND__.state.epoch") == 0
    assert ev(page, "!liveCkptBadge.hidden")
    assert ev(page, "__PLAYGROUND__.state.session.getParams(0) !== __PLAYGROUND__.state.session.topParams")
    assert ev(page, "__PLAYGROUND__.weights.epoch") == 0
    no_errors(errors)


def test_network_focused_full_zoom_pan_and_hover_inspector(open_page):
    page, errors, _, _ = open_page("mixed")
    # Focused view: top 8 output nodes for 52-class models.
    info = ev(page, "({view:__PLAYGROUND__.network.viewMode, outs:__PLAYGROUND__.network.layout.outputNodes.length, classes:__PLAYGROUND__.state.session.classCount, zoomHidden:networkZoom.hidden, edges:__PLAYGROUND__.network.edges.length, particles:__PLAYGROUND__.network.particles.length, active:activeLine.textContent, aria:networkCanvas.getAttribute('aria-label')})")
    assert info["view"] == "focused" and info["outs"] == 8 and info["classes"] == 52
    assert info["zoomHidden"] is True and info["edges"] > 30 and info["particles"] > 10
    assert " / 128 active · " in info["active"] and " / 64 active" in info["active"]
    assert "Focused network diagram: 400 → 128 → 64 → 52" in info["aria"]
    # Hover an output node in focused view -> inspector shows real activation/bias/incoming/outgoing.
    pos = ev(page, """() => { const n=__PLAYGROUND__.network; const node=n.layout.outputNodes[0]; const tr=n.transform; const r=networkCanvas.getBoundingClientRect(); return {x:r.left+((node.x*tr.scale+tr.tx)/n.view.w)*r.width, y:r.top+((node.y*tr.scale+tr.ty)/n.view.h)*r.height, nodeIndex:node.index}; }""")
    page.mouse.move(pos["x"], pos["y"])
    page.wait_for_timeout(220)
    insp = ev(page, "({hidden:neuronInspector.hidden, text:neuronInspector.textContent.replace(/\\s+/g,' '), hover:__PLAYGROUND__.network.hover, readout:hoverReadout.textContent, cursor:networkCanvas.style.cursor})")
    assert insp["hidden"] is False and insp["hover"]["layer"] == 3 and insp["hover"]["index"] == pos["nodeIndex"]
    assert "activation" in insp["text"] and "bias" in insp["text"] and "Incoming" in insp["text"] and "Outgoing" in insp["text"]
    assert "Softmax output" in insp["text"]
    assert "softmax" in insp["readout"]
    # Full network view: all 52 outputs, zoom controls visible, zoom/pan work.
    page.locator("#networkViewSwitch [data-view='full']").click()
    page.wait_for_timeout(300)
    full = ev(page, "({view:__PLAYGROUND__.network.viewMode, outs:__PLAYGROUND__.network.layout.outputNodes.length, zoomHidden:networkZoom.hidden, label:zoomLabel.textContent, tr:{...__PLAYGROUND__.network.transform}, caption:diagramCaption.textContent, canvasW:networkCanvas.width})")
    assert full["view"] == "full" and full["outs"] == 52 and full["zoomHidden"] is False
    assert "Full network" in full["caption"] and "400 inputs" in full["caption"] and "52 outputs" in full["caption"]
    assert full["tr"]["scale"] < 0.5
    page.locator("#zoomInBtn").click()
    page.wait_for_timeout(160)
    z1 = ev(page, "({...__PLAYGROUND__.network.transform, label:zoomLabel.textContent})")
    assert z1["scale"] > full["tr"]["scale"]
    # wheel zoom
    box = page.locator("#networkCanvas").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(cx, cy)
    page.mouse.wheel(0, -500)
    page.wait_for_timeout(200)
    z2 = ev(page, "({...__PLAYGROUND__.network.transform, label:zoomLabel.textContent})")
    assert z2["scale"] > z1["scale"]
    # drag pan changes translation
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx + 50, cy - 40, steps=4)
    page.mouse.up()
    page.wait_for_timeout(160)
    z3 = ev(page, "({...__PLAYGROUND__.network.transform})")
    assert abs(z3["tx"] - z2["tx"]) + abs(z3["ty"] - z2["ty"]) > 5
    # Fit resets transform.
    page.locator("#zoomResetBtn").click()
    page.wait_for_timeout(160)
    z4 = ev(page, "({...__PLAYGROUND__.network.transform})")
    assert abs(z4["scale"] - full["tr"]["scale"]) < 1e-9 and abs(z4["ty"] - full["tr"]["ty"]) < 1e-6
    # Hover an output in full view after reset.
    pos2 = ev(page, """() => { const n=__PLAYGROUND__.network; const node=n.layout.outputNodes[0]; const tr=n.transform; const r=networkCanvas.getBoundingClientRect(); return {x:r.left+((node.x*tr.scale+tr.tx)/n.view.w)*r.width, y:r.top+((node.y*tr.scale+tr.ty)/n.view.h)*r.height}; }""")
    page.mouse.move(pos2["x"], pos2["y"])
    page.wait_for_timeout(200)
    insp2 = ev(page, "({hidden:neuronInspector.hidden, text:neuronInspector.textContent.replace(/\\s+/g,' ').slice(0,220)})")
    assert insp2["hidden"] is False and "bias" in insp2["text"] and "Incoming" in insp2["text"]
    # Back to focused.
    page.locator("#networkViewSwitch [data-view='focused']").click()
    page.wait_for_timeout(200)
    assert ev(page, "__PLAYGROUND__.network.viewMode") == "focused" and ev(page, "networkZoom.hidden")
    no_errors(errors)


def test_weight_heatmap_layers_tooltip_selection_trajectory_and_analysis(open_page):
    page, errors, _, _ = open_page("upper")
    # Default W3 26x48; dims/header correct.
    h = ev(page, "({layer:__PLAYGROUND__.weights.layer, name:weightName.textContent, aux:heatmapTitleAux.textContent, dims:heatDims.textContent, hm:[heatmapCanvas.width,heatmapCanvas.height], scroll:[heatmapScroll.scrollWidth,heatmapScroll.clientWidth,heatmapScroll.scrollHeight,heatmapScroll.clientHeight], biasTarget:biasTargetLabel.textContent, wval:weightValue.textContent, bias:weightBias.textContent, sel:__PLAYGROUND__.weights.getSelection()})")
    assert h["layer"] == 2 and h["name"] == "H2[0] → A"
    assert "W3" in h["aux"] and "26" in h["aux"] and "48" in h["aux"]
    assert "26 target rows" in h["dims"] and "48 source columns" in h["dims"]
    assert h["scroll"][0] > h["scroll"][1] and h["scroll"][2] > h["scroll"][3]
    assert h["biasTarget"] == "output A · bias"
    # Hover tooltip shows exact weight.
    box = page.locator("#heatmapCanvas").bounding_box()
    page.mouse.move(box["x"] + 45, box["y"] + 28)
    page.wait_for_timeout(200)
    tip = ev(page, "({hidden:heatTooltip.hidden, text:heatTooltip.textContent.replace(/\\s+/g,' ')})")
    assert tip["hidden"] is False and "W3" in tip["text"] and "w = " in tip["text"] and "target bias" in tip["text"]
    # Click a visible cell (row 2, col 3) inside the scrolled viewport.
    pos = ev(page, """() => { const w=__PLAYGROUND__.weights, l=w.heatLayout, r=heatmapCanvas.getBoundingClientRect(); const row=2, col=3; return {x:r.left+(l.labelW+col*l.cell+l.cell/2)*(l.cssW/r.width), y:r.top+(l.labelH+row*l.cell+l.cell/2)*(l.cssH/r.height), row, col}; }""")
    page.mouse.click(pos["x"], pos["y"])
    page.wait_for_timeout(220)
    sel = ev(page, "__PLAYGROUND__.weights.getSelection()")
    assert sel["layer"] == 2 and sel["row"] == 2 and sel["col"] == 3
    assert ev(page, "weightName.textContent") == "H2[3] → C"
    assert ev(page, "biasTargetLabel.textContent") == "output C · bias"
    wval = ev(page, "weightValue.textContent")
    expected = ev(page, "() => { const w=__PLAYGROUND__.weights; return w._weightSeries(w.layer, w.selected.col, w.selected.row)[w.epoch]; }")
    assert abs(float(wval.replace("\u2212", "-").replace("+", "")) - expected) < 6e-5
    # Keyboard arrows on heatmap scroll move the selected cell (and do not scrub epoch).
    epoch_before = ev(page, "__PLAYGROUND__.state.epoch")
    page.locator("#heatmapScroll").focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowDown")
    page.wait_for_timeout(180)
    sel2 = ev(page, "__PLAYGROUND__.weights.getSelection()")
    assert sel2["row"] == 3 and sel2["col"] == 4 and sel2["layer"] == 2
    assert ev(page, "__PLAYGROUND__.state.epoch") == epoch_before
    # Switch layers W2 then W1; matrices grow and stay scrollable; readouts update.
    page.locator("#heatmapLayerSwitch [data-layer='1']").click()
    page.wait_for_timeout(420)
    w2 = ev(page, "({layer:__PLAYGROUND__.weights.layer, aux:heatmapTitleAux.textContent, dims:heatDims.textContent, name:weightName.textContent, hm:[heatmapCanvas.width,heatmapCanvas.height], scroll:[heatmapScroll.scrollWidth,heatmapScroll.clientWidth], biasTarget:biasTargetLabel.textContent})")
    assert w2["layer"] == 1 and "W2" in w2["aux"] and "48" in w2["aux"] and "96" in w2["aux"]
    assert "48 target rows" in w2["dims"] and "96 source columns" in w2["dims"]
    assert w2["name"].startswith("H1[") and "H2[" in w2["name"] and w2["biasTarget"].startswith("H2[")
    page.locator("#heatmapLayerSwitch [data-layer='0']").click()
    page.wait_for_timeout(520)
    w1 = ev(page, "({layer:__PLAYGROUND__.weights.layer, aux:heatmapTitleAux.textContent, dims:heatDims.textContent, name:weightName.textContent, hm:[heatmapCanvas.width,heatmapCanvas.height], scroll:[heatmapScroll.scrollWidth,heatmapScroll.clientWidth,heatmapScroll.scrollHeight,heatmapScroll.clientHeight], biasTarget:biasTargetLabel.textContent})")
    assert w1["layer"] == 0 and "W1" in w1["aux"] and "96" in w1["aux"] and "400" in w1["aux"]
    assert "96 target rows" in w1["dims"] and "400 source columns" in w1["dims"]
    assert w1["name"].startswith("Input[") and "H1[" in w1["name"] and w1["biasTarget"].startswith("H1[")
    assert w1["hm"][0] > 2000 and w1["scroll"][0] > w1["scroll"][1] and w1["scroll"][2] > w1["scroll"][3]
    # Heatmap zoom changes cell size.
    before = ev(page, "__PLAYGROUND__.weights.heatLayout.cell")
    page.locator("#heatZoomIn").click()
    page.wait_for_timeout(200)
    after = ev(page, "__PLAYGROUND__.weights.heatLayout.cell")
    assert after > before
    page.locator("#heatZoomOut").click()
    # Back to W3 for reading.
    page.locator("#heatmapLayerSwitch [data-layer='2']").click()
    page.wait_for_timeout(380)
    # Activation distribution layer switch.
    assert "active" in ev(page, "actLayerStats.textContent") or "classes" in ev(page, "actLayerStats.textContent")
    page.locator("#actLayerSwitch [data-act-layer='3']").click()
    page.wait_for_timeout(180)
    out_stats = ev(page, "actLayerStats.textContent")
    assert "26" in out_stats and "top" in out_stats
    assert canvas_is_not_blank(page, "#activationChart") > 20
    page.locator("#actLayerSwitch [data-act-layer='2']").click()
    page.wait_for_timeout(150)
    assert "/ 48 active" in ev(page, "actLayerStats.textContent")
    # Analysis cards & collapse/expand.
    assert "train" in ev(page, "curveLossTrain.textContent") and "val" in ev(page, "curveLossEval.textContent")
    assert "%" in ev(page, "curveAccTrain.textContent") and "%" in ev(page, "curveAccEval.textContent")
    assert canvas_is_not_blank(page, "#biasSpark") > 20
    assert canvas_is_not_blank(page, "#lossCurveCanvas") > 20
    assert canvas_is_not_blank(page, "#accCurveCanvas") > 20
    page.locator("#analysisToggleBtn").click()
    page.wait_for_timeout(150)
    assert ev(page, "analysisBody.hidden") is True and ev(page, "analysisToggleBtn.textContent") == "Expand"
    page.locator("#analysisToggleBtn").click()
    page.wait_for_timeout(250)
    assert ev(page, "analysisBody.hidden") is False
    assert canvas_is_not_blank(page, "#lossCurveCanvas") > 20
    no_errors(errors)


def test_prediction_top5_expand_margin_uncertainty_and_sample_status(open_page):
    page, errors, _, _ = open_page("lower")
    # Initial sample: top 5 only, expand/collapse all 26.
    init = ev(page, "({conf:parseFloat(confValue.textContent), margin:marginValue.textContent, badgeHidden:uncertaintyBadge.hidden, note:predNote.textContent, trueTag:trueTag.hidden?null:trueTagValue.textContent, callHidden:callTag.hidden, vis:[...document.querySelectorAll('.prob-row')].filter(r=>!r.hidden).length, total:document.querySelectorAll('.prob-row').length, label:probListLabel.textContent, ranks:[...document.querySelectorAll('.prob-row')].filter(r=>!r.hidden).map(r=>r.querySelector('.prob-rank').textContent)})")
    assert init["vis"] == 5 and init["total"] == 26 and init["label"] == "Top 5 predictions"
    assert sorted(init["ranks"]) == ["01", "02", "03", "04", "05"]
    assert "Top-2 gap" in init["margin"] and "pts" in init["margin"]
    gap = ev(page, "(__PLAYGROUND__.state.inference.top2Gap*100)")
    assert abs(float(init["margin"].split()[2]) - gap) < 0.11
    assert init["badgeHidden"] is True
    assert init["trueTag"] is not None and init["note"].count("true") >= 1 and "correct" in init["note"]
    assert init["callHidden"] is True
    page.locator("#toggleAllBtn").click()
    page.wait_for_timeout(200)
    exp = ev(page, "({vis:[...document.querySelectorAll('.prob-row')].filter(r=>!r.hidden).length, label:probListLabel.textContent, btn:toggleAllLabel.textContent, aria:toggleAllBtn.getAttribute('aria-expanded'), note:topKNote.textContent, maxH:getComputedStyle(probList).maxHeight, overflow:getComputedStyle(probList).overflowY})")
    assert exp["vis"] == 26 and exp["label"] == "All 26 classes" and exp["btn"] == "Show top 5 only"
    assert exp["aria"] == "true" and "All 26 classes" in exp["note"]
    assert exp["overflow"] == "auto"
    page.locator("#toggleAllBtn").click()
    page.wait_for_timeout(150)
    assert ev(page, "[...document.querySelectorAll('.prob-row')].filter(r=>!r.hidden).length") == 5
    # Load a low-confidence embedded sample -> uncertainty badge + gap; load a high-confidence error -> callTag + incorrect status.
    low_id = ev(page, "__PLAYGROUND__.state.session.explorer.low_confidence_ids[0]")
    ev_async(page, "(id) => __PLAYGROUND__.loadSample(id, {reason:'explorer', announce:true})", low_id)
    page.wait_for_timeout(260)
    low = ev(page, "({badgeHidden:uncertaintyBadge.hidden, conf:parseFloat(confValue.textContent), margin:marginValue.textContent, note:predNote.textContent, src:__PLAYGROUND__.state.input.source, trueTag:trueTagValue.textContent, live:livePrediction.textContent})")
    assert low["badgeHidden"] is False and (low["conf"] < 60 or "Top-2 gap" in low["margin"])
    sample_low = ev(page, "(id) => { const s=__PLAYGROUND__.state.session.sampleById.get(id); return {label:s.label, pred:s.pred_label, correct:s.correct, conf:s.confidence}; }", low_id)
    assert low["trueTag"] == sample_low["label"]
    assert f"true {sample_low['label']}" in low["note"] and ("incorrect" in low["note"] if not sample_low["correct"] else "correct" in low["note"])
    assert "Loaded held-out sample" in low["live"]
    err_id = ev(page, "__PLAYGROUND__.state.session.explorer.high_confidence_error_ids[0]")
    ev_async(page, "(id) => __PLAYGROUND__.loadSample(id, {reason:'explorer', announce:true})", err_id)
    page.wait_for_timeout(260)
    he = ev(page, "({callHidden:callTag.hidden, call:callTagValue.textContent, trueTag:trueTagValue.textContent, note:predNote.textContent, noteCls:predNote.className, live:livePrediction.textContent})")
    assert he["callHidden"] is False and "incorrect" in he["note"] and "is-error" in he["noteCls"]
    sample_err = ev(page, "(id) => { const s=__PLAYGROUND__.state.session.sampleById.get(id); return {label:s.label, pred:s.pred_label}; }", err_id)
    assert he["trueTag"] == sample_err["label"] and he["call"] == sample_err["pred"]
    assert "Incorrect." in he["live"]
    # Switch back to a digit page: digits has 10 total classes and top 5 default.
    ev_async(page, "() => __PLAYGROUND__.activateMode('digits')")
    wait_mode(page, "digits")
    assert ev(page, "document.querySelectorAll('.prob-row').length") == 10
    assert ev(page, "[...document.querySelectorAll('.prob-row')].filter(r=>!r.hidden).length") == 5
    assert ev(page, "toggleAllLabel.textContent") == "View all 10 classes"
    assert ev(page, "confusionHint.textContent").startswith("Softmax confidence is not guaranteed correctness")
    no_errors(errors)


def test_evaluation_class_chip_pairs_confusion_filters_next_and_random(open_page):
    page, errors, _, _ = open_page("upper")
    # Metrics and panels exist.
    m = ev(page, "({metrics:document.querySelectorAll('.metric').length, first:[...document.querySelectorAll('.metric-value')].map(e=>e.textContent), sub:evaluationSub.textContent, chips:document.querySelectorAll('.char-chip').length, pairs:document.querySelectorAll('.pair-item').length, cards:document.querySelectorAll('.sample-card').length, diag:diagnostics.textContent.includes('High-confidence errors')})")
    assert m["metrics"] == 8 and "95.54%" in m["first"][0] and "94.34%" in m["first"][1]
    assert "31,346 samples" in m["sub"] and "EMNIST ByClass" in m["sub"]
    assert m["chips"] == 27 and m["pairs"] == 12 and m["cards"] == 24 and m["diag"] is True
    # Select class B (data-char=1): per-class metrics and class-specific filtering.
    page.locator("#classChips [data-char='1']").click()
    page.wait_for_timeout(240)
    c = ev(page, "({label:charSelectedLabel.textContent, detail:classDetail.textContent.replace(/\\s+/g,' '), cards:document.querySelectorAll('.sample-card').length, status:filterStatus.textContent.replace(/\\s+/g,' '), activeChip:document.querySelector('.char-chip.is-active').textContent, disabledReset:resetFiltersBtn.disabled})")
    assert c["label"] == "Character B" and "Accuracy" in c["detail"] and "F1-score" in c["detail"] and "Support" in c["detail"]
    assert c["activeChip"] == "B" and c["disabledReset"] is False
    # View errors for B -> only B errors; Next sample follows filter.
    page.locator("#viewErrorsBtn").click()
    page.wait_for_timeout(240)
    fe = ev(page, "({kind:__PLAYGROUND__.evaluation.filter.kind, char:__PLAYGROUND__.evaluation.filter.char, cards:document.querySelectorAll('.sample-card').length, status:filterStatus.textContent.replace(/\\s+/g,' '), errActive:viewErrorsBtn.classList.contains('is-active')})")
    assert fe["kind"] == "error" and fe["char"] == 1 and fe["cards"] > 0 and fe["errActive"] is True
    titles = ev(page, "[...document.querySelectorAll('.sample-card')].map(c=>c.getAttribute('title'))")
    assert all(t.startswith("True B") and "predicted B" not in t for t in titles)
    page.locator(".sample-card").first.click()
    page.wait_for_timeout(240)
    first = ev(page, "({src:__PLAYGROUND__.state.input.source, label:__PLAYGROUND__.state.input.label, pred:__PLAYGROUND__.state.inference.pred, note:predNote.textContent, active:document.querySelectorAll('.sample-card.is-active').length, call:callTag.hidden})")
    assert first["src"] == "sample" and first["label"] == "B" and first["pred"] != 1 and "incorrect" in first["note"] and first["active"] == 1 and first["call"] is False
    page.locator("#nextBtn").click()
    page.wait_for_timeout(240)
    nxt = ev(page, "({label:__PLAYGROUND__.state.input.label, labelIdx:__PLAYGROUND__.state.input.labelIndex, pred:__PLAYGROUND__.state.inference.pred, kind:__PLAYGROUND__.evaluation.filter.kind, char:__PLAYGROUND__.evaluation.filter.char})")
    assert nxt["labelIdx"] == 1 and nxt["pred"] != 1 and nxt["kind"] == "error" and nxt["char"] == 1
    # Reset, then click first confused pair -> cell filter.
    page.locator("#resetFiltersBtn").click()
    page.wait_for_timeout(200)
    pair = ev(page, "() => { const b=document.querySelector('.pair-item'); return {t:Number(b.dataset.true), p:Number(b.dataset.pred), txt:b.textContent.replace(/\\s+/g,' ')}; }")
    page.locator(".pair-item").first.click()
    page.wait_for_timeout(260)
    pc = ev(page, "({cell:__PLAYGROUND__.evaluation.filter.cell, cards:document.querySelectorAll('.sample-card').length, pairActive:document.querySelectorAll('.pair-item.is-active').length, status:filterStatus.textContent.replace(/\\s+/g,' '), titles:[...document.querySelectorAll('.sample-card')].map(c=>c.getAttribute('title')).slice(0,3)})")
    assert pc["cell"] == {"true": pair["t"], "pred": pair["p"]}
    assert pc["pairActive"] == 1 and pc["cards"] > 0
    assert all(t.startswith("True ") for t in pc["titles"])
    # Click a visible diagonal confusion-matrix cell (A -> A) after scrolling matrix to top-left.
    ev(page, "() => { confusionScroll.scrollTop=0; confusionScroll.scrollLeft=0; }")
    page.locator("#confusionScroll").scroll_into_view_if_needed()
    page.wait_for_timeout(220)
    pos = ev(page, """() => { const e=__PLAYGROUND__.evaluation, l=e.cmLayout, r=confusionCanvas.getBoundingClientRect(); return {x:r.left+(l.labelW+0.5*l.cell)*(l.cssW/r.width), y:r.top+(l.labelH+0.5*l.cell)*(l.cssH/r.height)}; }""")
    page.mouse.move(pos["x"], pos["y"])
    page.wait_for_timeout(160)
    assert ev(page, "cmTooltip.hidden") is False and "True" in ev(page, "cmTooltip.textContent")
    page.mouse.click(pos["x"], pos["y"])
    page.wait_for_timeout(280)
    cm = ev(page, "({cell:__PLAYGROUND__.evaluation.filter.cell, char:__PLAYGROUND__.evaluation.filter.char, kind:__PLAYGROUND__.evaluation.filter.kind, cards:document.querySelectorAll('.sample-card').length, titles:[...document.querySelectorAll('.sample-card')].map(c=>c.getAttribute('title')).slice(0,5), detail:charSelectedLabel.textContent})")
    assert cm["cell"] == {"true": 0, "pred": 0} and cm["char"] == 0 and cm["kind"] == "all" and cm["detail"] == "Character A"
    assert cm["cards"] > 0 and all(t.startswith("True A · predicted A") for t in cm["titles"])
    # Filter chips: misclassified, low confidence, high-confidence errors, correct; Random loads from active filter.
    page.locator("#resetFiltersBtn").click()
    page.wait_for_timeout(180)
    page.locator("#filterChips [data-filter='error']").click()
    page.wait_for_timeout(220)
    assert ev(page, "document.querySelectorAll('.sample-card.is-error').length") == ev(page, "document.querySelectorAll('.sample-card').length")
    assert ev(page, "__PLAYGROUND__.evaluation.filter.kind") == "error"
    # low confidence
    page.locator("#filterChips [data-filter='low']").click()
    page.wait_for_timeout(240)
    low = ev(page, "({kind:__PLAYGROUND__.evaluation.filter.kind, cards:document.querySelectorAll('.sample-card').length, allLow:[...document.querySelectorAll('.sample-card')].every(c=>c.title.includes('low confidence'))})")
    assert low["kind"] == "low" and low["cards"] > 0 and low["allLow"] is True
    before = ev(page, "__PLAYGROUND__.state.input.sampleId")
    page.locator("#randomSampleBtn").click()
    page.wait_for_timeout(220)
    rand = ev(page, "({id:__PLAYGROUND__.state.input.sampleId, low:__PLAYGROUND__.state.session.sampleById.get(__PLAYGROUND__.state.input.sampleId).is_low_confidence, src:__PLAYGROUND__.state.input.source})")
    assert rand["src"] == "sample" and rand["low"] is True
    # high-confidence errors
    page.locator("#resetFiltersBtn").click()
    page.wait_for_timeout(180)
    page.locator("#filterChips [data-filter='high_error']").click()
    page.wait_for_timeout(240)
    he = ev(page, "({cards:document.querySelectorAll('.sample-card').length, allHigh:[...document.querySelectorAll('.sample-card')].every(c=>{const id=Number(c.dataset.id); const s=__PLAYGROUND__.state.session.sampleById.get(id); return !s.correct && s.confidence>=0.9;}), page:samplePageLabel.textContent})")
    assert he["cards"] == 24 and he["allHigh"] is True and "Page 1 /" in he["page"]
    # correct filter
    page.locator("#resetFiltersBtn").click()
    page.wait_for_timeout(160)
    page.locator("#filterChips [data-filter='correct']").click()
    page.wait_for_timeout(220)
    assert ev(page, "[...document.querySelectorAll('.sample-card')].every(c=>!c.classList.contains('is-error'))") is True
    # View a mistake header cycles misclassified samples with true/called tags.
    page.locator("#resetFiltersBtn").click()
    page.wait_for_timeout(150)
    page.locator("#mistakeBtn").click()
    page.wait_for_timeout(260)
    mis1 = ev(page, "({src:__PLAYGROUND__.state.input.source, mistake:__PLAYGROUND__.state.input.mistake, id:__PLAYGROUND__.state.input.sampleId, trueTag:trueTagValue.textContent, call:callTag.hidden?null:callTagValue.textContent, note:predNote.textContent, live:livePrediction.textContent.slice(0,80), mode:padMode.textContent})")
    assert mis1["src"] == "sample" and mis1["mistake"] is True and mis1["mode"] == "Misclassified"
    assert mis1["call"] is not None and "true A" in mis1["note"] and "incorrect" in mis1["note"] and "Misclassified sample 1 of" in mis1["live"]
    page.locator("#mistakeBtn").click()
    page.wait_for_timeout(260)
    mis2 = ev(page, "({id:__PLAYGROUND__.state.input.sampleId, pos:__PLAYGROUND__.state.input.mistakePos, live:livePrediction.textContent.slice(0,90)})")
    assert mis2["id"] != mis1["id"] and mis2["pos"] == 1 and "Misclassified sample 2 of" in mis2["live"]
    no_errors(errors)


def test_shortcuts_fullscreen_help_demo_and_demo_track_accuracy(open_page):
    page, errors, _, _ = open_page("digits")
    # N -> next sample (id 13 -> 14), announcement.
    page.keyboard.press("n")
    page.wait_for_timeout(200)
    assert ev(page, "__PLAYGROUND__.state.input.sampleId") == 14
    assert "Held-out sample, true label 4." in ev(page, "livePrediction.textContent")
    # M -> mistake.
    page.keyboard.press("m")
    page.wait_for_timeout(200)
    assert ev(page, "__PLAYGROUND__.state.input.mistake") is True
    assert ev(page, "callTag.hidden") is False
    # Space starts replay from final -> resets to 0; Space pauses; arrows scrub; Ctrl+Z/C work later.
    page.keyboard.press(" ")
    page.wait_for_timeout(80)
    assert ev(page, "__PLAYGROUND__.replay.playing") is True
    ep0 = ev(page, "__PLAYGROUND__.state.epoch")
    assert 0 <= ep0 <= 2  # replay restarted from epoch 0 (or has already ticked once)
    page.wait_for_timeout(500)
    ep = ev(page, "__PLAYGROUND__.state.epoch")
    assert ep >= ep0 + 2 and ep >= 2
    page.keyboard.press(" ")
    page.wait_for_timeout(120)
    assert ev(page, "__PLAYGROUND__.replay.playing") is False
    paused = ev(page, "__PLAYGROUND__.state.epoch")
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(200)
    assert ev(page, "__PLAYGROUND__.state.epoch") == max(0, paused - 1)
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(160)
    assert ev(page, "__PLAYGROUND__.state.epoch") == max(0, paused - 1) + 1
    # ? opens help, Escape closes.
    page.keyboard.press("?")
    page.wait_for_timeout(120)
    assert ev(page, "shortcuts.classList.contains('is-open')") is True
    assert ev(page, "shortcutsBtn.getAttribute('aria-expanded')") == "true"
    rect = ev(page, "(() => { const r=shortcutsPop.getBoundingClientRect(); return {r:r.right, l:r.left, w:r.width, vw:innerWidth}; })()")
    assert rect["l"] >= 0 and rect["r"] <= rect["vw"] and rect["w"] > 200
    page.keyboard.press("Escape")
    page.wait_for_timeout(100)
    assert ev(page, "shortcuts.classList.contains('is-open')") is False
    # F toggles fullscreen.
    page.keyboard.press("f")
    page.wait_for_timeout(250)
    assert ev(page, "fsLabel.textContent") == "Exit full screen"
    page.keyboard.press("f")
    page.wait_for_timeout(250)
    assert ev(page, "fsLabel.textContent") == "Full screen"
    # C clears (and saves), Ctrl+Z undo works after drawing.
    ev(page, "() => { const s=document.getElementById('epochSlider'); s.value=s.max; s.dispatchEvent(new Event('input',{bubbles:true})); }")
    page.wait_for_timeout(180)
    draw_three(page)
    page.keyboard.press("Control+z")
    page.wait_for_timeout(180)
    assert ev(page, "__PLAYGROUND__.pad.strokes.length") == 1
    assert ev(page, "__PLAYGROUND__.state.input.source") == "drawing"
    draw_three(page)  # two more strokes -> 3 total, still predicts 3
    page.keyboard.press("c")
    page.wait_for_timeout(220)
    assert ev(page, "__PLAYGROUND__.state.input.source") == "blank"
    assert ev(page, "__PLAYGROUND__.state.myTests.digits.length") == 1
    # Switch to upper, demo playback runs and Escape stops it without archiving.
    page.locator("#groupAlphabet").click()
    wait_mode(page, "upper")
    page.locator("#demoBtn").click()
    page.wait_for_timeout(1400)
    d = ev(page, "({active:__PLAYGROUND__.demo.active, src:__PLAYGROUND__.state.input.source, label:demoLabel.textContent, glyph:demoGlyph.textContent, pressed:demoBtn.getAttribute('aria-pressed'), pred:predDigit.textContent, strokeCount:__PLAYGROUND__.pad.strokes.flat().length, note:predNote.textContent, undoDisabled:undoBtn.disabled})")
    assert d["active"] is True and d["src"] == "demo" and d["label"] == "Stop demo"
    assert d["glyph"] == "\u25A0" and d["pressed"] == "true"
    assert d["strokeCount"] > 5 and "Pre-recorded demo path" in d["note"] and d["undoDisabled"] is True
    page.keyboard.press("Escape")
    page.wait_for_timeout(160)
    assert ev(page, "__PLAYGROUND__.demo.active") is False and ev(page, "demoLabel.textContent") == "Play demo"
    assert ev(page, "padMode.textContent") == "Demo drawing"
    page.keyboard.press("c")
    page.wait_for_timeout(220)
    assert ev(page, "__PLAYGROUND__.state.myTests.upper.length") == 0, "demo drawings must never be archived"
    # Verify all pre-recorded demo tracks classify as intended with the active models.
    res = ev_async(page, """async () => {
      const { DEMO_TRACKS } = await import('./app/demo-tracks.js');
      const { forward } = await import('./app/nn.js');
      const { preprocessStrokes } = await import('./app/preprocess.js');
      const P = __PLAYGROUND__; const out = {};
      for (const id of ['digits','upper','lower','mixed']) {
        const session = await P.state.store.loadSession(id);
        const ext = session.meta.preprocess.target_extent;
        out[id] = DEMO_TRACKS[id].map(track => {
          const pre = preprocessStrokes(track.strokes, session.side, ext);
          const inf = forward(session.topParams, pre.features, session.layers);
          return { target: track.label, pred: session.classes[inf.pred], conf: inf.confidence };
        });
      }
      return out;
    }""")
    expected_tracks = {"digits": 5, "upper": 4, "lower": 4, "mixed": 4}
    for mode, tracks in res.items():
        assert len(tracks) == expected_tracks[mode], f"{mode} demo track count"
        for t in tracks:
            assert t["target"] == t["pred"], f"{mode} demo {t}"
            assert t["conf"] > 0.6, f"{mode} demo {t}"
    no_errors(errors)


def test_reduced_motion_disables_particles_and_transitions(open_page):
    page, errors, _, _ = open_page("upper", reduced_motion="reduce")
    rm = ev(page, "({media:matchMedia('(prefers-reduced-motion: reduce)').matches, reduced:__PLAYGROUND__.state.ui.reducedMotion, needsParticles:__PLAYGROUND__.network.needsParticles(), tick:__PLAYGROUND__.state.ui.tickHandle, elapsedTransition:getComputedStyle(document.querySelector('.prob-fill')).transitionDuration, particles:__PLAYGROUND__.network.particles.length, edges:__PLAYGROUND__.network.edges.length, pred:predDigit.textContent})")
    assert rm["media"] is True and rm["reduced"] is True
    assert rm["needsParticles"] is False and rm["tick"] is None
    assert rm["particles"] > 0 and rm["edges"] > 0 and rm["pred"] != "–"
    assert float(rm["elapsedTransition"].replace("s", "")) < 0.01
    # Mode switch still works under reduced motion.
    page.locator("#groupDigits").click()
    wait_mode(page, "digits")
    assert ev(page, "__PLAYGROUND__.network.needsParticles()") is False
    assert ev(page, "predDigit.textContent") == "3"
    no_errors(errors)


@pytest.mark.parametrize("width,height", [(360, 800), (390, 844), (768, 1024), (1440, 1010), (1920, 1080), (3840, 2160)])
def test_responsive_layout_no_overflow(open_page, width, height):
    page, errors, _, _ = open_page("mixed", viewport=(width, height))
    info = ev(page, """() => {
      const de=document.documentElement; const bad=[];
      for (const el of document.querySelectorAll('body *')) {
        const cs=getComputedStyle(el);
        if (cs.position==='fixed' || cs.visibility==='hidden' || cs.display==='none') continue;
        const r=el.getBoundingClientRect();
        if (r.width===0 || r.height===0) continue;
        if (el.closest('.heatmap-scroll') || el.closest('.cm-scroll') || el.closest('.diagram-scroll') || el.closest('.tests-strip') || el.closest('.char-chips') || el.closest('.pair-list') || el.closest('.prob-list')) continue;
        if (r.right > de.clientWidth + 1 || r.left < -1) bad.push(el.tagName+'.'+String(el.className).slice(0,32));
      }
      const pad=padCanvas.getBoundingClientRect(), net=diagramScroll.getBoundingClientRect(), out=document.getElementById('predDigit').getBoundingClientRect();
      return {sw:de.scrollWidth, cw:de.clientWidth, bad:bad.slice(0,6), pad:[Math.round(pad.width),Math.round(pad.height)], netTop:Math.round(net.top), padTop:Math.round(pad.top), outTop:Math.round(out.top), diag:[diagramScroll.scrollWidth,diagramScroll.clientWidth], canvasW:Math.round(networkCanvas.getBoundingClientRect().width), cards:document.querySelectorAll('.sample-card').length, pred:predDigit.textContent, analyticCols:getComputedStyle(document.querySelector('.analytics')).gridTemplateColumns.split(' ').length, workbenchCols:getComputedStyle(document.querySelector('.workbench-main')).gridTemplateColumns.split(' ').length};
    }""")
    assert info["sw"] <= info["cw"] + 1, f"horizontal overflow at {width}px: {info}"
    assert info["bad"] == [], f"offending elements at {width}px: {info['bad']}"
    assert info["pad"][0] > 250 and info["pad"][1] > 250
    assert info["pred"] == "A" and info["cards"] == 24
    if width <= 1100:
        # Stacked single column with the canvas first, then diagram, then prediction.
        assert info["workbenchCols"] == 1
        assert info["padTop"] < info["netTop"] < info["outTop"]
    else:
        assert info["workbenchCols"] == 3
    if width <= 720:
        # Network diagram is horizontally scrollable on mobile with a 680px canvas.
        assert info["diag"][0] > info["diag"][1] and info["canvasW"] >= 680
        assert info["analyticCols"] == 1
    no_errors(errors)
