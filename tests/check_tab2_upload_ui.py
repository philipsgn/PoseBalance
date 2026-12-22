"""Run against local Uvicorn on port 8879 with Python Playwright and Edge."""

from uuid import uuid4

from playwright.sync_api import expect, sync_playwright


def check(page):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto("http://127.0.0.1:8879/")
    page.wait_for_load_state("networkidle")
    # Real guest session and both PDF buttons, before any X-ray stubs.
    page.wait_for_function("!!localStorage.getItem('pb_session_token')")
    for selector in ("#t1SummaryPdfBtn", "#btnExportPdf"):
        with page.expect_download() as pending:
            page.locator(selector).evaluate("el=>{el.disabled=false;el.click()}")
        report = pending.value
        assert report.suggested_filename == "PoseBalance.pdf"
        assert report.path().read_bytes().startswith(b"%PDF-")
    launch = page.locator('[data-launch-tab="tab2"]').first
    expect(launch).to_be_attached()
    launch.evaluate("el => el.click()")
    upload = page.locator("#t2XrayInput")
    submit = page.locator("#t2XrayForm button[type=submit]")
    expect(submit).to_be_visible()
    # Control the advisor independently of upload completion. No patient data.
    page.evaluate("""() => {
      const realFetch = window.fetch;
      window.requests = [];
      window.advice = [];
      window.fetch = async (url, opts) => {
        if (url === '/api/profile') {
          return Response.json({profile:{tab2_xray:window.currentFilm}});
        }
        if (url === '/api/advisor/summarize') {
          window.advice.push(JSON.parse(opts.body).payload);
          return new Promise(resolve => window.releaseAdvice = () =>
            resolve(Response.json({advisor_summary_vi:'STALE'})));
        }
        if (url !== '/api/tab2/xray') return realFetch(url, opts);
        window.requests.push(JSON.parse(opts.body.get('manual_boxes')));
        if (window.mode === 'network') throw new TypeError('offline');
        if (window.mode === 'http') return new Response(null, {status:400});
        const rejected = window.mode === 'reject';
        const scope = rejected ? 'QUALITY_REJECTED' : window.scope || 'FULL_SPINE_OK';
        const forward = window.forward ?? true;
        if (!rejected) window.currentFilm = {
          film_scope_status:scope, forward_to_tab3:forward,cobb_max_deg:25
        };
        return Response.json({
          schema:'XRayCobbOutput',image_width:520,image_height:720,
          redacted_preview_data_url:document.createElement('canvas').toDataURL(),
          landmarks_norm:[],pii_redaction_applied:false,
          film_scope_status:scope, forward_to_tab3:forward,
          cobb_angles_deg:{cobb_max:rejected?null:25},user_prompt_vi:'Retry'
        });
      };
    }""")
    upload.set_input_files({"name": "a.png", "mimeType": "image/png", "buffer": b"fixture"})
    submit.click()
    expect(page.locator("#t2CobbMax")).to_have_text("25.0°")
    expect(page.locator("#t2PiiMeta")).to_contain_text("đang bật")
    expect(page.locator("#t3AdvisoryAckCheck")).to_have_count(1)
    expect(page.locator("#t3CamToggle")).to_be_disabled()
    page.locator("#t2XrayCanvas").evaluate("""el => {
      const {x,y} = el.getBoundingClientRect();
      for (const [type,d] of [['mousedown',10], ['mouseup',40]])
        el.dispatchEvent(new MouseEvent(type,{clientX:x+d,clientY:y+d}));
    }""")
    expect(page.locator("#t2ManualCount")).to_have_text("1")
    page.evaluate("window.mode='reject'")
    page.locator("#btnT2Reanalyze").click()
    expect(page.locator("#t2NoticeBox")).to_have_text("Retry")
    page.evaluate("window.releaseAdvice()")
    expect(page.locator("#t2AdvisorText")).to_contain_text("Chưa đo")
    expect(page.locator("#t2CobbMax")).to_have_text("--")
    expect(page.locator("#t3AdvisoryAckCheck")).to_have_count(1)
    assert page.evaluate("advice.length===1 && !('redacted_preview_data_url' in advice[0]) && !('landmarks_norm' in advice[0])")
    assert page.evaluate("requests[1].length===1")
    page.locator("#btnT2BackUpload").click()
    page.locator("#t2XrayDropzone").evaluate("""el => {
      const dt = new DataTransfer();
      dt.items.add(new File(['fixture'],'b.png',{type:'image/png'}));
      el.dispatchEvent(new DragEvent('drop',{dataTransfer:dt}));
    }""")
    expect(page.locator("#t2ManualCount")).to_have_text("0")
    expect(page.locator("#t2EvidenceJson")).to_be_empty()
    for mode, message in [("http", "Không đọc"), ("network", "kết nối")]:
        page.evaluate("mode => window.mode=mode", mode)
        submit.click()
        expect(page.locator("#t2UploadStatus")).to_contain_text(message)
        expect(submit).to_be_enabled()
        expect(page.locator("#t2StepResult")).to_be_hidden()
    page.locator("#t2PiiToggle").uncheck()
    page.evaluate("window.mode='reject'")
    submit.click()
    expect(page.locator("#t2PiiMeta")).to_contain_text("đang tắt")
    assert page.evaluate("requests.slice(2).every(boxes=>boxes.length===0)")
    for scope, flag in [("FULL_SPINE_OK", "false"), ("PARTIAL_REGIONAL_ONLY", False),
                        ("CHEST_INCOMPLETE", False)]:
        page.evaluate("([scope,forward])=>Object.assign(window,{scope,forward,mode:'scan'}) && true",
                      [scope, flag])
        page.locator("#btnT2Reanalyze").click()
        expect(page.locator("#t2CobbMax")).to_have_text("--")
        expect(page.locator("#t3AdvisoryAckCheck")).to_have_count(0)
        expect(page.locator("#profTab2Summary")).not_to_contain_text("25°")
    expect(page.locator("#t3CamToggle")).to_be_disabled()
    page.evaluate("window.mode='reject'")
    page.locator("#btnT2Reanalyze").click()
    expect(page.locator("#t2AdvisorText")).to_contain_text("Chưa đo")
    expect(page.locator("#t3CamToggle")).to_be_disabled()
    expect(page.locator("#t3SafetyBanner")).to_contain_text("Phim ngực")
    user = {"email": f"fixture-{uuid4().hex}@example.org", "password": uuid4().hex}
    account = page.request.post("http://127.0.0.1:8879/api/auth/register", data=user)
    assert account.ok
    page.locator("#btnOpenAuth").evaluate("el=>el.click()")
    page.locator("#authEmail").fill(user["email"])
    page.locator("#authPassword").fill(user["password"])
    with page.expect_navigation(wait_until="domcontentloaded"):
        page.locator("#btnLoginSubmit").click()
    page.wait_for_function("pid=>localStorage.getItem('pb_profile_id')===pid", arg=account.json()["profile_id"])
    expect(page.locator("#t2StepResult")).to_be_hidden()
    expect(page.locator("#t2EvidenceJson")).not_to_contain_text("QUALITY_REJECTED")
    expect(page.locator("#t3SafetyBanner")).not_to_contain_text("Phim ngực")
    page.evaluate("localStorage.setItem('pb_session_token','expired-fixture')")
    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#btnFreshGuest")).to_be_visible()
    with page.expect_navigation(wait_until="domcontentloaded"):
        page.locator("#btnFreshGuest").click()
    page.wait_for_function("!!localStorage.getItem('pb_session_token')")
    assert page.evaluate("localStorage.getItem('pb_profile_id')") != account.json()["profile_id"]
    assert not errors, errors
    print(page.viewport_size, "PASS")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        for width, height in [(1280, 800), (375, 812)]:
            tab = browser.new_page(viewport={"width": width, "height": height})
            check(tab)
            tab.close()
        browser.close()
