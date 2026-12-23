"""Local Edge smoke check on port 8879. Use --pages for a /PoseBalance/ build."""
import argparse
import json

from playwright.sync_api import sync_playwright, expect

ORIGIN = "http://127.0.0.1:8879"


def profile(browser, url, viewport):
    """Three fresh contexts. Local page-load observations only, no camera."""
    for i in range(3):
        page = browser.new_page(viewport=viewport)
        page.add_init_script("""
          window.metrics = {lcp: null, shiftSum: 0, longTasks: 0};
          for (const type of ['largest-contentful-paint','layout-shift','longtask']) {
            new PerformanceObserver(list => {
              for (const e of list.getEntries()) {
                if(type==='largest-contentful-paint') metrics.lcp=e.startTime;
                if(type==='layout-shift' && !e.hadRecentInput) metrics.shiftSum+=e.value;
                if(type==='longtask') metrics.longTasks++;
              }
            }).observe({type,buffered:true});
          }
        """)
        page.goto(url)
        page.wait_for_load_state("networkidle")
        page.evaluate("document.fonts.ready.then(()=>true)")
        sample = page.evaluate("""() => {
          const nav = performance.getEntriesByType('navigation')[0];
          const files = performance.getEntriesByType('resource');
          return {...metrics,load:nav.loadEventEnd,resources:files.length,
            bytes:files.reduce((n,e)=>n+e.transferSize,nav.transferSize),
            largest:files.sort((a,b)=>b.transferSize-a.transferSize).slice(0,4)
              .map(e=>[new URL(e.name).pathname.split('/').pop(),e.transferSize])};
        }""")
        print(json.dumps(dict(url=url,width=viewport["width"],run=i+1,**sample)), flush=True)
        page.close()


def measure(page, name):
    stats = page.evaluate("""() => {
      const root = document.querySelector("dialog[open]") || document;
      const visible = Array.from(root.querySelectorAll('button, a[href], [role=button]'))
        .filter(el => el.checkVisibility({visibilityProperty:true}) && !el.closest('[inert]'));
      const small = visible.flatMap(el => {
        const r=el.getBoundingClientRect();
        if (r.width >= 44 && r.height >= 44) return [];
        return [[el.id || el.className || el.textContent.trim().slice(0,15),Math.round(r.width),Math.round(r.height)]];
      });
      return {overflow:Math.max(document.documentElement.scrollWidth-innerWidth,
        root === document ? 0 : root.scrollWidth-root.clientWidth),
        count:visible.length, small:[...new Set(small.map(JSON.stringify))],
        focus:document.activeElement.id || document.activeElement.tagName};
    }""")
    print(name, stats, flush=True)
    return stats


def check(page, url, pages):
    errors = []
    dialogs = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("response", lambda r: errors.append((r.status, r.url)) if r.status >= 400 and r.url.startswith("http://127.") and "simulated-fault" not in r.url else None)
    page.add_init_script("""navigator.mediaDevices.getUserMedia = async () => {
        throw new DOMException('Camera disabled for test','NotAllowedError');
    }""")
    page.goto(url)
    page.wait_for_load_state("networkidle")
    assert page.evaluate("Boolean(window.POSEBALANCE_STATIC_PAGES)") == pages
    print(page.viewport_size, flush=True)
    stats = [measure(page, "portal")]
    # Verify topHUD stays 100% transparent in Portal mode.
    hud_bg = page.evaluate("getComputedStyle(document.querySelector('.topbar')).backgroundColor")
    assert hud_bg in ("rgba(0, 0, 0, 0)", "transparent"), f"Expected transparent topHUD, got {hud_bg}"
    is_mobile = page.viewport_size["width"] <= 768
    if is_mobile:
        mob_btn = page.locator("#btnPortalMenuMobile")
        expect(mob_btn).to_be_visible()
        mob_btn.click()
        mob_menu = page.locator("#portalMobileMenu")
        expect(mob_menu).to_have_attribute("data-open", "true")
        expect(page.locator("#btnClosePortalMobileMenu")).to_be_focused()
        stats.append(measure(page, "mobileMenu"))
        page.keyboard.press("Escape")
        expect(mob_menu).to_have_attribute("data-open", "false")
        expect(mob_btn).to_be_focused()
    else:
        expect(page.locator("#portalNav")).to_be_visible()
    for section, dialog in (("training", "#training"), ("research", "#researchDialog")):
        if is_mobile:
            page.locator("#btnPortalMenuMobile").click()
            link = page.locator(f'#portalMobileMenu a[href="#{section}"]')
            expected_focus = page.locator("#btnPortalMenuMobile")
        else:
            link = page.locator(f'#portalNav a[href="#{section}"]')
            expected_focus = link
        link.click()
        expect(page.locator(dialog)).to_be_visible()
        stats.append(measure(page, section))
        if section == "training":
            # Verify Core Stability & Breathing Room tabs open cleanly without overflow.
            core_btn = page.locator('#training [data-style="core"]')
            if core_btn.count() and core_btn.is_visible():
                core_btn.click()
                expect(page.locator("#trainingAtlas")).to_be_visible()
                stats.append(measure(page, "training-core"))
            breath_btn = page.locator('#training [data-style="breath"]')
            if breath_btn.count() and breath_btn.is_visible():
                breath_btn.click()
                expect(page.locator("#breathGuide")).to_be_visible()
                stats.append(measure(page, "training-breath"))
        page.keyboard.press("Escape")
        expect(page.locator(dialog)).to_be_hidden()
        expect(expected_focus).to_be_focused()
    article = page.locator(".icon-arrow-btn").first
    article.focus()
    page.keyboard.press("Enter")
    expect(page.locator("#articleModal")).to_be_visible()
    expect(page.locator("#btnCloseArticleModal")).to_be_focused()
    page.keyboard.press("Escape")
    expect(article).to_be_focused()
    page.locator('[data-launch-tab="tab2"]').first.evaluate("el=>el.click()")
    if pages:
        expect(page.locator("#staticPagesWorkspaceBanner")).to_be_visible()
    toggle = page.locator("#btnWsMenuToggle")
    for name in ("tab2", "tab3", "tab1"):
        if name != "tab2":
            toggle.click()
            page.locator(f'#wsMenuDropdown [data-tab="{name}"]').click()
        expect(page.locator("#" + name)).to_be_visible()
        stats.append(measure(page, name))
    toggle.focus()
    page.keyboard.press("Enter")
    expect(page.locator("#wsMenuDropdown")).to_be_visible()
    expect(page.locator("#wsTab1")).to_be_focused()
    page.keyboard.press("ArrowDown")
    expect(page.locator("#wsTab2")).to_be_focused()
    expect(page.locator("#tab1")).to_be_visible()
    stats.append(measure(page, "menu"))
    page.keyboard.press("Escape")
    expect(page.locator("#wsMenuDropdown")).to_be_hidden()
    expect(toggle).to_be_focused()
    page.keyboard.press("Enter")
    page.keyboard.press("End")
    page.keyboard.press("Enter")
    expect(page.locator("#tab3")).to_be_visible()
    expect(toggle).to_be_focused()
    page.locator("#btnOpenAuth").evaluate("el=>el.click()")
    expect(page.locator("#btnCloseAuthModal")).to_be_focused()
    expect(page.locator("#btnDeleteProfile")).to_be_visible()
    stats.append(measure(page, "authModal"))
    assert page.locator("#authModal .modal-card").evaluate("e=>e.scrollWidth<=e.clientWidth")
    page.keyboard.press("Escape")
    expect(page.locator("#authModal")).to_be_hidden()

    if not pages:
        # Simulate HTTP 500 network faults without triggering window.alert or stuck disabled buttons.
        page.wait_for_function("!!localStorage.getItem('pb_session_token')")
        page.route("**/api/profile/report.pdf**", lambda route: route.fulfill(status=500, body="err"))
        page.route("**/api/advisor/qa**", lambda route: route.fulfill(status=500, content_type="application/json", body='{"detail":"Lỗi mô phỏng"}'))
        page.route("**/api/auth/login**", lambda route: route.fulfill(status=500, content_type="application/json", body='{"detail":"Lỗi mô phỏng"}'))
        # Avoid flagging intentional 500 fault-injection responses as unexpected app errors.
        ignore_faults = True
        pre_fault_errors = len(errors)

        page.locator("#btnExportPdf").evaluate("el=>el.click()")
        expect(page.locator("#globalStatusBanner")).to_be_visible()
        expect(page.locator("#btnExportPdf")).to_be_enabled()
        assert not dialogs, f"Unexpected blocking alert dialogs: {dialogs}"
        page.locator("#btnDismissStatus").click()
        expect(page.locator("#globalStatusBanner")).to_be_hidden()

        page.locator("#t3QaInput").fill("Có nên tập Yoga vặn xoắn không?")
        qa_submit = page.locator('#t3QaForm button[type="submit"]')
        qa_submit.evaluate("el=>el.click()")
        expect(page.locator("#t3QaAnswer")).to_contain_text("Máy chủ", ignore_case=True)
        expect(qa_submit).to_be_enabled()

        page.locator("#btnOpenAuth").evaluate("el=>el.click()")
        page.locator("#authEmail").fill("fault@example.org")
        page.locator("#authPassword").fill("TestPassword123")
        page.locator("#btnLoginSubmit").click()
        expect(page.locator("#authFeedback")).to_contain_text("Máy chủ", ignore_case=True)
        expect(page.locator("#btnLoginSubmit")).to_be_enabled()
        page.keyboard.press("Escape")

        if ignore_faults:
            # Strip only the 3 expected HTTP 500 responses from console/response logs.
            post_fault = [
                e for e in errors[pre_fault_errors:]
                if not (isinstance(e, tuple) and e[0] == 500)
                and "status of 500" not in str(e)
            ]
            errors = errors[:pre_fault_errors] + post_fault

    print("errors", errors, flush=True)
    assert not dialogs, dialogs
    assert not errors
    assert not any(s["overflow"] for s in stats)
    assert not any(s["small"] for s in stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    url = ORIGIN + ("/PoseBalance/" if args.pages else "/")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        for width, height in [(375, 812), (1280, 800), (1440, 900)]:
            viewport = {"width": width, "height": height}
            if args.profile:
                profile(browser, url, viewport)
            tab = browser.new_page(viewport=viewport, reduced_motion="reduce")
            check(tab, url, args.pages)
            tab.close()
        browser.close()
