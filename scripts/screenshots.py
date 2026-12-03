"""Headless screenshots of the dashboard tabs and the Live city viewer (needs playwright + Chrome or Edge).

    python scripts/screenshots.py                    # every tab + Live city frames for S1, S2, S5
    python scripts/screenshots.py "Live city"        # only the named tabs
    CHROME=/path/to/chrome python scripts/screenshots.py
"""
import os, shutil, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = ROOT / "docs" / "screenshots"; out.mkdir(parents=True, exist_ok=True)

def chrome_path():
    cands = [os.environ.get("CHROME"), "/usr/bin/google-chrome", shutil.which("google-chrome"), shutil.which("chromium"),
             r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
             os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    return next((c for c in cands if c and Path(c).exists()), None)

def key_days():
    """Evaluation-day indices to show: S1 flood days, S2 heat day with a Thursday rescue, S5 failure window."""
    from dtwin import schema
    city, rv = schema.read("city_daily"), schema.read("reviews")
    c1 = city[city.run_id == "S1 Flood|Twin-MPC|0"]
    flood = sorted((c1[c1.flood > 0].day - c1.day.min()).tolist())
    c2 = city[city.run_id == "S2 Hotter summer|Twin-MPC|0"]
    r2 = rv[(rv.run_id == "S2 Hotter summer|Twin-MPC|0") & (rv.kind == "Thursday") & (rv.triggered == 1) & (rv.heat == 1)]
    heat_rescue = int(r2.t.min() - c2.day.min()) if len(r2) else int((c2[c2.heat > 0].day - c2.day.min()).min())
    from dtwin.engine import SCENARIOS
    hf = SCENARIOS["S5 Hub failure"].hub_failure
    return {"S1 Flood": [(flood[0], 0.18), (flood[2], 0.30), (flood[2], 0.82)],
            "S2 Hotter summer": [(heat_rescue, 0.04), (heat_rescue, 0.30), (heat_rescue, 0.58)],
            "S5 Hub failure": [(hf[1] + 4, 0.28), (hf[1] + 4, 0.50), (hf[1] + 4, 0.66)]}

def live_frame(pg, timeout=120):
    for _ in range(timeout * 2):
        for f in pg.frames:
            try:
                if f.evaluate("window.__liveReady === true"):
                    return f
            except Exception:
                pass
        time.sleep(0.5)
    raise TimeoutError("Live city viewer did not become ready")

if __name__ == "__main__":
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard/app.py"), "--server.headless",
                             "true", "--server.port", "8599"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(8)
        with sync_playwright() as p:
            # SwiftShader WebGL so the deck.gl viewer renders headless on any machine
            b = p.chromium.launch(executable_path=chrome_path(), args=["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader",
                                                                       "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 1500, "height": 1150})
            pg.goto("http://localhost:8599", timeout=120000)
            pg.wait_for_selector("text=Kirana fill", timeout=120000)
            time.sleep(6)
            tabs = sys.argv[1:] or ["Overview", "Live city", "City map", "Supply chain", "Hubs & shops", "Scenarios & policies",
                                    "Digital twin", "Learning", "V&V", "Real data"]
            for t in tabs:
                pg.get_by_role("tab", name=t).click()
                if t == "Live city":
                    live_frame(pg)
                time.sleep(7)
                pg.screenshot(path=str(out / f"{t.replace(' ', '_').replace('&', 'and')}.png"), full_page=True)
                print("shot", t)
            if "Live city" in tabs:
                pg.get_by_role("tab", name="Live city").click()
                for scen, frames in key_days().items():
                    pg.get_by_test_id("stSelectbox").nth(0).click()
                    pg.get_by_role("option", name=scen, exact=True).click()
                    time.sleep(4)
                    pg.get_by_role("tab", name="Live city").click()
                    f = live_frame(pg)
                    ifr = next(el for el in pg.locator("iframe").all() if el.is_visible())
                    for k, (d, ph) in enumerate(frames):
                        f.evaluate(f"window.__live.setPlay(false); window.__live.seek({d}); window.__live.setPhase({ph})")
                        time.sleep(3)
                        name = f"Live_city_{scen.split()[0]}_{k + 1}.png"
                        ifr.screenshot(path=str(out / name))
                        print("shot", name, f"day {d} phase {ph}")
            b.close()
    finally:
        proc.terminate()
