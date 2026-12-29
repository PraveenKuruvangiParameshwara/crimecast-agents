"""Build the narrated guide shown in the app's How it works tab (macOS only: uses `say`).

    pip install -e ".[video]"                      # once; screenshots also need Google Chrome
    streamlit run app/app.py --server.port 8502    # in another Terminal, with results ready
    python tools/make_video.py --url http://localhost:8502

Screenshots are kept in tools/shots/, so without --url the video is rebuilt from those.
Writes app/how_it_works.mp4 and app/how_it_works.json (chapter start times).
"""
import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "tools/shots"
OUT = ROOT / "app/how_it_works"
W, H = 1280, 720
INK, GREY, ACCENT, PALE = "#212529", "#868e96", "#d9480f", "#fff4e6"
VOICE, RATE = "Samantha", 175


def capture(url):
    from playwright.sync_api import sync_playwright
    SHOTS.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 940}, color_scheme="light")
        page.goto(url)
        page.get_by_role("tab", name="Next week").wait_for(timeout=120_000)
        page.wait_for_timeout(15_000)
        for name, tab in [("next", "Next week"), ("score", "Scorecard"), ("explore", "Explore"),
                          ("trends", "Long-term trends"), ("where", "Where and when")]:
            page.get_by_role("tab", name=tab).click()
            page.wait_for_timeout(3000)
            if name == "score":
                page.get_by_text("Forecasting", exact=True).click()
            page.evaluate("document.querySelector('[data-testid=stMain]').scrollTo(0,0)")
            page.wait_for_timeout(7000)
            page.screenshot(path=SHOTS / f"{name}.png")
        browser.close()


def font(size, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size, index=int(bold))


def wrap(draw, text, f, width):
    lines = [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if draw.textlength(trial, font=f) <= width:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


def frame(title, caption):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 6], fill=ACCENT)
    d.text((40, 26), title, font=font(32, True), fill=INK)
    d.rectangle([0, H - 100, W, H], fill=INK)
    lines = wrap(d, caption, font(24), W - 120)
    for i, line in enumerate(lines):
        d.text((W / 2, H - 50 + (i - (len(lines) - 1) / 2) * 32), line, font=font(24), fill="white", anchor="mm")
    return img, d


def box(d, rect, text, lit, shown=True):
    """A diagram box: highlighted while being spoken about, faint before its turn."""
    fill, edge, ink = (ACCENT, ACCENT, "white") if lit else (PALE, ACCENT, INK) if shown else ("white", "#dee2e6",
                                                                                               "#ced4da")
    d.rounded_rectangle(rect, radius=14, fill=fill, outline=edge, width=3)
    x, y = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    d.multiline_text((x, y), text, font=font(20, lit), fill=ink, anchor="mm", align="center", spacing=6)


def arrow(d, a, b):
    d.line([a, b], fill=GREY, width=3)
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = (dx * dx + dy * dy) ** 0.5 or 1
    ux, uy = dx / n, dy / n
    d.polygon([b, (b[0] - 12 * ux - 7 * uy, b[1] - 12 * uy + 7 * ux),
               (b[0] - 12 * ux + 7 * uy, b[1] - 12 * uy - 7 * ux)], fill=GREY)


def architecture(step):
    def draw(caption):
        img, d = frame("Architecture", caption)
        boxes = {  # name: (rect, text, step at which it is explained)
            "api": ((40, 270, 220, 370), "DataSF\nopen police\nreports", 0),
            "get": ((270, 270, 450, 370), "1. Download\ndownload.py", 0),
            "clean": ((500, 270, 680, 370), "2. Clean and\ngroup\nprepare.py", 1),
            "fc": ((740, 150, 960, 260), "3a. Weekly forecast\nforecast.py\narima, chronos", 2),
            "cl": ((740, 380, 960, 490), "3b. Crime type\nclassify.py\nzoo.py", 2),
            "ev": ((1040, 150, 1240, 260), "4. Score and\nstress test\nevaluate, stress", 3),
            "out": ((1040, 380, 1240, 490), "Saved results\nreports/\ndata/processed/", 4),
            "app": ((740, 525, 960, 600), "5. Streamlit app\napp.py", 4),
        }
        for a, b in [("api", "get"), ("get", "clean")]:
            arrow(d, (boxes[a][0][2], 320), (boxes[b][0][0], 320))
        arrow(d, (680, 300), (740, 205))
        arrow(d, (680, 340), (740, 435))
        arrow(d, (960, 205), (1040, 205))
        arrow(d, (960, 435), (1040, 435))
        arrow(d, (960, 240), (1040, 400))
        arrow(d, (1140, 260), (1140, 380))
        arrow(d, (1040, 480), (960, 550))
        for rect, text, at in boxes.values():
            box(d, rect, text, at == step, at <= step)
        return img
    return draw


def flow(title, steps, lit):
    """Numbered boxes in two rows, read left to right."""
    def draw(caption):
        img, d = frame(title, caption)
        per = (len(steps) + 1) // 2
        width, gap = (W - 80 - 40 * (per - 1)) // per, 40
        rects = []
        for i in range(len(steps)):
            row, col = divmod(i, per)
            x, y = 40 + col * (width + gap), 150 + row * 240
            rects.append((x, y, x + width, y + 150))
        for i in range(len(steps) - 1):
            a, b = rects[i], rects[i + 1]
            if a[1] == b[1]:
                arrow(d, (a[2], a[1] + 75), (b[0], b[1] + 75))
            else:  # down and back to the start of the second row
                mid, ax, bx = a[3] + 45, (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
                d.line([(ax, a[3]), (ax, mid), (bx, mid)], fill=GREY, width=3)
                arrow(d, (bx, mid), (bx, b[1]))
        for i, (rect, text) in enumerate(zip(rects, steps)):
            box(d, rect, f"{i + 1}\n{text}", i in lit, i <= max(lit))
        return img
    return draw


def screen(title, name, mark=None):
    """A screenshot without the page heading; `mark` circles a control, in screenshot pixels."""
    def draw(caption):
        img, d = frame(title, caption)
        shot = Image.open(SHOTS / f"{name}.png").convert("RGB").crop((0, 225, 1280, 940))
        scale = 535 / shot.height
        shot = shot.resize((round(shot.width * scale), 535))
        left = (W - shot.width) // 2
        img.paste(shot, (left, 78))
        if mark:
            x0, y0, x1, y1 = mark
            d.rounded_rectangle([left + x0 * scale, 78 + (y0 - 225) * scale, left + x1 * scale,
                                 78 + (y1 - 225) * scale], radius=10, outline="#1971c2", width=5)
        return img
    return draw


def title_card(title, lines):
    def draw(caption):
        img, d = frame("", caption)
        d.text((W / 2, 200), title, font=font(52, True), fill=INK, anchor="mm")
        for i, line in enumerate(lines):
            d.text((W / 2, 310 + i * 56), line, font=font(30), fill=GREY, anchor="mm")
        return img
    return draw


def chapters():
    """(chapter name, [(picture, sentence), ...])."""
    fc = json.loads((ROOT / "reports/forecast.json").read_text())
    cl = json.loads((ROOT / "reports/classify.json").read_text())
    best, base = fc["scores"][fc["served_model"]], fc["scores"][fc["best_baseline"]]
    guess, model = cl["scores"].values()

    forecast = ["Incident\nreports", "Place each in a\nmap hexagon and\na crime group", "Count per\nhexagon, group\nand week",
                "Build clues from\nearlier weeks\nonly", "Several models\npredict the\nnext week",
                "Backtest the\nlatest 52 weeks", "Compare with\na simple\naverage", "Show it in the\nNext week tab"]
    kinds = ["Choose district,\narea, date\nand hour", "Add the area's\ncrime mix from\nthe past year",
             "LightGBM\ndecision trees\nadd up scores", "A probability\nfor each of\n8 crime types",
             "Chart, plus what\nraised or\nlowered it"]
    f = lambda *lit: flow("Flowchart: the weekly forecast", forecast, lit)  # noqa: E731
    k = lambda *lit: flow("Flowchart: Where and when", kinds, lit)  # noqa: E731

    return [
        ("Introduction", [
            (title_card("San Francisco crime forecast", ["How it works, and how to use it",
                                                         "About places and times, never about people"]),
             "This app forecasts where crime reports are likely in San Francisco next week, and which type a report "
             "is likely to be. It is about places and times, never about people.")]),
        ("Architecture", [
            (architecture(0), "Here is the architecture. Public police reports are downloaded from the city's open "
                              "data site, Data S F."),
            (architecture(1), "They are cleaned, and merged into eight crime groups."),
            (architecture(2), "Two sets of models learn from them. One forecasts weekly counts. The other works out "
                              "the likely type of crime."),
            (architecture(3), "Their scores are checked and stress tested."),
            (architecture(4), "Results are saved to files, and the web app only reads them, so it stays quick.")]),
        ("Forecast flowchart", [
            (f(0, 1, 2), "To forecast, each report is placed in a map hexagon and a crime group, then counted "
                         "week by week."),
            (f(3, 4), "The models see clues from earlier weeks only, and each one predicts the next week."),
            (f(5, 6, 7), "The latest year is replayed week by week and compared with a simple average, before "
                         "anything is shown.")]),
        ("Crime type flowchart", [
            (k(0, 1), "For crime type, you choose a place and a time, and the app adds that area's mix of crime "
                      "over the past year."),
            (k(2, 3, 4), "Many small decision trees give a probability for each of eight types, and show what "
                         "pushed the answer up or down.")]),
        ("Next week tab", [
            (screen("Next week", "next", (78, 232, 142, 256)), "Now, how to use it. Open the Next week tab."),
            (screen("Next week", "next", (80, 305, 1200, 347)), "Choose which crime groups to include."),
            (screen("Next week", "next", (640, 590, 800, 830)), "Darker hexagons are expected to be busier, and "
                                                                "the busiest are outlined. Hover over one for its "
                                                                "numbers.")]),
        ("Scorecard tab", [
            (screen("Scorecard", "score", (80, 307, 460, 339)), "In the Scorecard tab, pick a view, such as "
                                                                "Forecasting."),
            (screen("Scorecard", "score", (80, 383, 620, 415)), "Then press a metric button to compare the models."),
            (screen("Scorecard", "score", (110, 532, 1155, 775)),
             f"The model in use misses by {best['mae']:.3f} incidents per area, type and week. A simple average "
             f"misses by {base['mae']:.3f}, so the advanced models help only a little.")]),
        ("Explore tab", [
            (screen("Explore", "explore", (78, 283, 1202, 347)), "In Explore, filter past reports by date, crime "
                                                                 "group, police district and day of the week. The "
                                                                 "map and the hour chart update.")]),
        ("Long-term trends tab", [
            (screen("Long-term trends", "trends", (738, 420, 850, 735)),
             "Long-term trends shows each type since 2003. The record system changed in 2018, at the dotted line, "
             "so compare across it with care.")]),
        ("Where and when tab", [
            (screen("Where and when", "where", (80, 322, 1196, 390)), "In Where and when, choose a district, an "
                                                                      "area, a date and an hour."),
            (screen("Where and when", "where", (100, 460, 1170, 780)), "The bars show how likely each type is. "
                                                                       "Move the hour and watch them change."),
            (screen("Where and when", "where", (68, 870, 990, 898)),
             f"The line below explains why. The top guess is right {model['accuracy']:.0%} of the time, against "
             f"{guess['accuracy']:.0%} for always guessing the most common type, so treat it as a hint.")]),
        ("Limits", [
            (title_card("Remember the limits", ["Reports are not all crime",
                                                "Reporting and policing shape the data",
                                                "Do not judge a person or a neighbourhood"]),
             "Remember, this data shows what was reported, which depends on what people report and where police "
             "look. Do not use it to judge a person or a neighbourhood.")]),
    ]


def build():
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        starts, pictures, sound, now, n = [], [], b"", 0.0, 0
        for chapter, scenes in chapters():
            starts.append({"title": chapter, "start": int(now)})
            for draw, sentence in scenes:
                png, wav = tmp / f"{n}.png", tmp / f"{n}.wav"
                draw(sentence).save(png)
                subprocess.run(["say", "-v", VOICE, "-r", str(RATE), "--data-format=LEI16@22050", "-o", wav,
                                sentence], check=True)
                with wave.open(str(wav)) as w:
                    audio = w.readframes(w.getnframes()) + b"\0\0" * 11025  # half a second of quiet
                seconds = len(audio) / 2 / 22050
                pictures.append(f"file '{png}'\nduration {seconds:.3f}\n")
                sound += audio
                now, n = now + seconds, n + 1
        with wave.open(str(tmp / "all.wav"), "wb") as w:
            w.setparams((1, 2, 22050, 0, "NONE", "none"))
            w.writeframes(sound)
        (tmp / "list.txt").write_text("".join(pictures) + f"file '{tmp / f'{n - 1}.png'}'\n")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", tmp / "list.txt",
                        "-i", tmp / "all.wav", "-r", "10", "-c:v", "libx264", "-tune", "stillimage",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-t", f"{now:.3f}",
                        "-movflags", "+faststart", f"{OUT}.mp4"], check=True)
    Path(f"{OUT}.json").write_text(json.dumps({"seconds": round(now), "chapters": starts}, indent=1))
    print(f"{OUT}.mp4: {now:.0f} s, {n} scenes")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--url", help="running app to take new screenshots from")
    url = args.parse_args().url
    if url:
        capture(url)
    build()
