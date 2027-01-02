"""Prove in a real browser that color, zooms and corrected words work in the app.

    python scripts/app_test.py review_69/app --project "part of the name" --start 60 --seconds 24

It copies the project into a temporary folder and starts its own server there, so your projects do not
change. Then it uses the app like a person: it opens /color, moves the sliders, colors one piece,
presses Undo, writes in the chat and corrects a word. It makes the finished videos, compares them with
the player at the same moments, and writes app.json and pictures. --steps one,two runs only these.

It needs playwright (not a part of Relent) and Google Chrome or Edge.
"""

import argparse
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.projects import Store  # noqa: E402
from core.timeline import apply_op, new_timeline, part_of  # noqa: E402
from utils.ffmpeg import frame_rate, media_info  # noqa: E402

WIDE, HIGH = 960, 540
# The same size for the player and the finished video, without buttons and shade.
STYLE = f""".screen{{position:fixed!important;left:60px;top:60px;z-index:999;flex:none!important;
width:{WIDE}px!important;height:{HIGH}px!important;border-radius:0!important;border:0!important}}
.player-bar{{display:none!important}}.crop-overlay{{visibility:hidden!important}}"""

# The browser empties the layer with the colors after it is shown. The test must still be able to read it.
KEEP = """const get = HTMLCanvasElement.prototype.getContext;
HTMLCanvasElement.prototype.getContext = function (kind, more) {
  return get.call(this, kind, kind === 'webgl2' ? {...more, preserveDrawingBuffer: true} : more); };"""


class App:
    """One page of the app, and the server behind it."""

    def __init__(self, page, url: str, folder: Path, projects: dict[str, str]):
        self.page, self.url, self.folder, self.projects = page, url, folder, projects
        self.id = ""

    def call(self, path: str, body: dict | None = None) -> dict:
        url = f"{self.url}/api/{path}"
        request = self.page.request
        answer = request.get(url) if body is None else request.post(url, data=body)
        if not answer.ok:
            raise AssertionError(f"{path}: {answer.status} {answer.text()[:200]}")
        return answer.json()

    def job(self, path: str, body: dict) -> dict:
        number = self.call(path, body)["job_id"]
        while True:
            job = self.call(f"jobs/{number}")
            if job["status"] not in ("waiting", "running", "cancelling"):
                assert job["status"] == "done", job.get("error")
                return job.get("result") or {}
            time.sleep(0.3)

    def project(self) -> dict:
        return self.call(f"projects/{self.id}")

    def edit(self, op: dict) -> None:
        revision = self.project()["revision"]
        self.call(f"projects/{self.id}/edits", {"revision": revision, "op": op})

    def open(self, name: str) -> None:
        self.id = self.projects[name]
        self.page.goto(f"{self.url}/app?project={self.id}")
        self.page.wait_for_selector(".screen video")
        self.page.wait_for_timeout(800)
        self.page.get_by_role("tab", name="Edit").click()

    def view(self, name: str) -> None:
        # The enlarged player can stand over this button.
        self.page.get_by_role("button", name=name, exact=True).dispatch_event("click")
        self.page.wait_for_timeout(600)

    def ready(self) -> None:
        """Wait until the player has everything."""
        for text in ("Getting the colors", "Finding a place", "Getting the zooms"):
            self.page.wait_for_function(
                "text => !document.body.innerText.includes(text)", arg=text, timeout=300_000
            )
        self.page.wait_for_timeout(700)

    def picture(self, source: float):
        """The video area of the page at this second of the video that is open."""
        import cv2
        import numpy

        self.page.evaluate(
            """async second => {
              const video = [...document.querySelectorAll('.screen video')].find((one) => one.offsetWidth);
              video.pause(); video.controls = false;
              if (Math.abs(video.currentTime - second) > 1e-4) {
                video.currentTime = second;
                await new Promise((go) => video.addEventListener('seeked', go, {once: true}));
              }
            }""",
            source,
        )
        self.page.wait_for_timeout(450)
        self.page.mouse.move(3, 3)
        data = self.page.locator(".screen").screenshot()
        return cv2.imdecode(numpy.frombuffer(data, numpy.uint8), 1)

    def dialog(self) -> None:
        self.page.fill("#edit-chat-input", "/color")
        self.page.wait_for_selector(".color-stage img", timeout=300_000)
        self.page.wait_for_timeout(300)

    def shown(self):
        """The large picture of the window."""
        import cv2
        import numpy

        source = self.page.get_attribute(".color-stage img", "src")
        data = base64.b64decode(source.split(",", 1)[1])
        return cv2.imdecode(numpy.frombuffer(data, numpy.uint8), 1).astype(float)

    def slide(self, label: str, value: int) -> float:
        """Move a slider, and wait for the new pictures. The seconds that it took."""
        began = time.monotonic()
        with self.page.expect_response(lambda answer: "color-options" in answer.url):
            self.page.get_by_role("slider", name=label).fill(str(value))
        self.page.wait_for_timeout(150)
        return round(time.monotonic() - began, 2)


def color_of(picture) -> dict:
    blue, green, red = (float(part) for part in picture.reshape(-1, 3).mean(axis=0))
    return {"light": round((red + green + blue) / 3, 1), "warm": round(red - blue, 1)}


def greyness(picture) -> float:
    """0 for a grey picture, more with colors."""
    return round(float((picture.max(axis=2).astype(float) - picture.min(axis=2)).mean()), 1)


def source_second(timeline: dict, frame: int) -> float:
    """The second of the original video for a frame of the edit."""
    for clip in timeline["clips"]:
        long = clip["out"] - clip["in"]
        if frame < long:
            return float((clip["in"] + frame + Fraction(3, 10)) / Fraction(timeline["rate"]))
        frame -= long
    raise AssertionError("This frame is not in the edit.")


def compare(app: App, name: str) -> dict:
    """Make the video, and look at the same moments in the player and in the finished video."""
    import cv2
    import numpy

    timeline = app.project()["timeline"]
    rate = Fraction(timeline["rate"])
    length = sum(clip["out"] - clip["in"] for clip in timeline["clips"])
    began = time.monotonic()
    app.job(f"projects/{app.id}/render", {"anyway": True})
    made = round(time.monotonic() - began, 1)
    app.page.reload()
    app.page.wait_for_selector(".screen video")
    app.page.add_style_tag(content=STYLE)
    app.page.wait_for_timeout(600)
    frames = [round(length * part) for part in (0.06, 0.2, 0.35, 0.47, 0.62, 0.78, 0.93)]
    app.view("Your edit")
    app.ready()
    player = [app.picture(source_second(timeline, frame)) for frame in frames]
    app.view("Finished video")
    finished = [app.picture(float((frame + Fraction(3, 10)) / rate)) for frame in frames]
    rows, differences = [], []
    for one, two in zip(player, finished, strict=True):
        if timeline["shape"] == "vertical":
            # The player shows the whole picture. Find the part that is in the finished video.
            wide = round(HIGH * 9 / 16) - 8
            left = (WIDE - wide) // 2
            two = two[:, left : left + wide]
            found = cv2.matchTemplate(one, two[6:-6], cv2.TM_SQDIFF_NORMED)
            x, y = cv2.minMaxLoc(found)[2]
            one, two = one[y : y + HIGH - 12, x : x + wide], two[6:-6]
        else:
            one, two = one[6:-6, 6:-6], two[6:-6, 6:-6]
        differences.append(round(float(numpy.abs(one.astype(float) - two).mean()), 2))
        rows.append(numpy.hstack([one, numpy.zeros((len(one), 8, 3), numpy.uint8), two]))
    cv2.imwrite(str(app.folder / f"{name}_player_and_finished.jpg"), numpy.vstack(rows[1:6:2]))
    return {"seconds_to_make": made, "difference_of_255": differences}


def sliders(app: App) -> dict:
    app.open("plain")
    began = time.monotonic()
    app.dialog()
    found = {"first_pictures_seconds": round(time.monotonic() - began, 1)}
    app.page.screenshot(path=app.folder / "window.png")
    usual = app.shown()
    for label, low, high, start in (
        ("Strength", 0, 100, 75),
        ("Warmth", -50, 50, 0),
        ("Light", -50, 50, 0),
    ):
        seconds = app.slide(label, low)
        less = app.shown()
        app.slide(label, high)
        more = app.shown()
        app.slide(label, start)
        found[label] = {"answer_seconds": seconds, "low": color_of(less), "high": color_of(more)}
        found[label]["change"] = round(float(abs(more - less).mean()), 1)
    assert found["Warmth"]["high"]["warm"] > found["Warmth"]["low"]["warm"] + 5
    assert found["Light"]["high"]["light"] > found["Light"]["low"]["light"] + 5
    assert found["Strength"]["change"] > 0.5
    app.page.get_by_role("button", name="Show before").click()
    before = app.shown()
    app.page.get_by_role("button", name="Show the new color").click()
    found["before_button_changes"] = round(float(abs(before - usual).mean()), 1)
    assert found["before_button_changes"] > 0.5
    assert abs(app.shown() - usual).mean() < 0.1
    app.page.keyboard.press("Escape")
    return found


def whole(app: App) -> dict:
    """Cinema on everything: the window, the player and the finished video."""
    app.open("plain")
    app.dialog()
    app.page.get_by_label("Cinema").check()
    app.page.get_by_role("button", name="Use on the whole video").click()
    app.page.wait_for_selector(".color-layer", timeout=300_000)
    app.ready()
    app.page.screenshot(path=app.folder / "player_cinema.png")
    smooth = app.page.evaluate(
        """async () => {
          const video = document.querySelector('.screen video'); video.muted = true;
          await video.play();
          const before = video.getVideoPlaybackQuality();
          const began = performance.now(); let count = 0;
          await new Promise((go) => { const next = () => { count += 1;
            if (performance.now() - began > 4000) go(); else video.requestVideoFrameCallback(next); };
            video.requestVideoFrameCallback(next); });
          video.pause(); const after = video.getVideoPlaybackQuality();
          return {pictures_a_second: Math.round(count / 4 * 10) / 10,
                  left_out: after.droppedVideoFrames - before.droppedVideoFrames};
        }"""
    )
    renderer = app.page.evaluate(
        """() => { const gl = document.createElement('canvas').getContext('webgl2');
          const facts = gl.getExtension('WEBGL_debug_renderer_info');
          return facts ? gl.getParameter(facts.UNMASKED_RENDERER_WEBGL) : ''; }"""
    )
    return {"playing": smooth, "graphics": renderer, **compare(app, "cinema")}


def piece(app: App) -> dict:
    """Black and white only on the second piece, and three times Undo."""
    import cv2
    import numpy

    app.open("plain")
    timeline = app.project()["timeline"]
    if timeline.get("color"):
        app.edit({"type": "color", "look": None})
        app.page.reload()
        app.open("plain")
    first = timeline["clips"][0]["out"] - timeline["clips"][0]["in"]
    app.view("Your edit")
    app.picture(source_second(timeline, first + 5))
    app.dialog()
    app.page.get_by_label("Black and white").check()
    app.page.get_by_text("Only piece 2").click()
    app.page.get_by_role("button", name="Use on piece 2").click()
    app.page.wait_for_selector(".color-layer", timeout=300_000)
    app.ready()
    app.page.add_style_tag(content=STYLE)
    length = sum(clip["out"] - clip["in"] for clip in timeline["clips"])
    moments = {"1 middle": first // 2, "1 last": first - 1, "2 first": first, "2 last": length - 1}
    seen, pictures = {}, []
    for name, frame in moments.items():
        picture = app.picture(source_second(timeline, frame))[6:-6, 6:-6]
        seen[name], _ = greyness(picture), pictures.append(picture)
    cv2.imwrite(str(app.folder / "piece_2_grey.jpg"), numpy.hstack(pictures)[::2, ::2])
    assert seen["2 first"] < 3 > seen["2 last"], seen
    assert min(seen["1 middle"], seen["1 last"]) > 3, seen
    # While it plays over the cut no picture may have the wrong color.
    wrong = app.page.evaluate(
        """async ([start, cut]) => {
          const video = document.querySelector('.screen video'), layer = document.querySelector('.color-layer');
          const small = document.createElement('canvas'); small.width = 32; small.height = 18;
          const pen = small.getContext('2d', {willReadFrequently: true}); const found = []; let before = null;
          video.currentTime = start; await new Promise((go) => video.addEventListener('seeked', go, {once: true}));
          video.muted = true; await video.play(); const began = performance.now();
          await new Promise((go) => { const next = (_, facts) => {
            requestAnimationFrame(() => {
              pen.clearRect(0, 0, 32, 18); pen.drawImage(video, 0, 0, 32, 18); pen.drawImage(layer, 0, 0, 32, 18);
              const data = pen.getImageData(0, 0, 32, 18).data; let color = 0, moved = 0;
              // At a jump the last picture can stay a moment. That is the old picture in its own color.
              for (let i = 0; i < data.length; i += 1) moved += before ? Math.abs(data[i] - before[i]) : 255;
              before = data;
              for (let i = 0; i < data.length; i += 4)
                color += Math.max(data[i], data[i + 1], data[i + 2]) - Math.min(data[i], data[i + 1], data[i + 2]);
              found.push([facts.mediaTime, color / 576, moved / data.length]); });
            if (performance.now() - began > 2500) go(); else video.requestVideoFrameCallback(next); };
            video.requestVideoFrameCallback(next); });
          video.pause(); return found;
        }""",
        [source_second(timeline, max(0, first - 25)), 0],
    )
    begin = float(timeline["clips"][1]["in"] / Fraction(timeline["rate"]))
    late = [
        (moved, color) for second, color, moved in wrong if second >= begin - 1e-3 and color > 4
    ]
    flashes = [color for moved, color in late if moved > 0]
    found = {
        "color_of_each_part": seen,
        "pictures_over_the_cut": len(wrong),
        "flashes": len(flashes),
        "old_picture_stays": len(late) - len(flashes),
    }
    found["around_the_cut"] = [
        [round(second - begin, 3), round(color, 1)]
        for second, color, _ in wrong
        if abs(second - begin) < 0.4
    ]
    # Undo, like the button in the toolbar.
    app.edit({"type": "color", "look": "warm"})
    app.edit({"type": "color", "look": "moody", "strength": 50})
    app.page.reload()
    app.page.wait_for_selector(".screen video")
    states = []
    for _ in range(3):
        app.page.get_by_role("button", name="Undo", exact=True).first.click()
        app.page.wait_for_timeout(700)
        now = app.project()["timeline"]
        own = now["clips"][1].get("color")
        states.append([(now.get("color") or {}).get("look"), own and own["look"]])
    found["looks_after_each_undo"] = states
    assert states == [["warm", None], [None, "mono"], [None, None]], states
    return found


def vertical(app: App) -> dict:
    """Vertical, Spotlight captions, automatic zooms and Warm together."""
    app.open("vertical")
    zooms = app.job(
        f"projects/{app.id}/zoom-auto", {"kind": "auto", "strength": "normal", "often": "normal"}
    )["zooms"]
    app.edit({"type": "zoom_all", "zooms": zooms})
    app.edit({"type": "color", "look": "warm", "strength": 75})
    return {"zooms": len(zooms), **compare(app, "vertical_warm")}


def word(app: App) -> dict:
    """Correct a wrong word with the box above the transcript, and see it in the player."""
    import cv2
    import numpy

    app.open("word")
    box = app.page.locator(".word-check")
    box.wait_for(timeout=20_000)
    said = box.inner_text().splitlines()[0]
    timeline, wrong = app.project()["timeline"], app.wrong
    frame = round((wrong["start"] + 0.06) * Fraction(timeline["rate"])) - timeline["clips"][0]["in"]
    app.view("Your edit")
    app.ready()

    def letters() -> tuple:
        app.picture(source_second(timeline, frame))
        words = app.page.locator(".screen text.is-poster").all_text_contents()
        return words, app.page.locator(".screen").screenshot()

    before, first = letters()
    box.get_by_role("button", name="Check").click()
    box.get_by_role("button", name="Listen again").click()
    good = box.get_by_role("button", name="Use “")
    other = box.get_by_text("second model").first
    good.or_(other).first.wait_for(timeout=180_000)
    heard = good.count() > 0
    answer = good.first.inner_text() if heard else ""
    if heard:
        good.first.click()
    else:
        # The same way as the button "Correct it".
        line, place = wrong["line"], wrong["word"]
        change = {"line": line, "word": place, "was": wrong["was"], "text": wrong["text"]}
        app.call(f"projects/{app.id}/words", change)
        app.page.reload()
        app.page.wait_for_selector(".screen video")
        app.view("Your edit")
    app.page.wait_for_timeout(900)
    app.ready()
    after, second = letters()
    pictures = [cv2.imdecode(numpy.frombuffer(data, numpy.uint8), 1) for data in (first, second)]
    high = min(len(picture) for picture in pictures)
    sheet = numpy.hstack([picture[:high] for picture in pictures])
    cv2.imwrite(str(app.folder / "corrected_word_before_after.jpg"), sheet)
    found = {"box": said, "answer": answer, "letters_before": before, "letters_after": after}
    assert any(wrong["was"].strip(".,?!") in one for one in before), found
    assert not any(wrong["was"].strip(".,?!") in one for one in after), found
    return found


def chat(app: App) -> dict:
    """Color requests in the chat, until the review."""
    app.open("plain")
    app.edit({"type": "color", "look": None})
    found = {}
    for request, wanted in (
        ("make it warmer", "color"),
        ("cinema look", "color"),
        ("make it black and white and make it vertical", "set color"),
        ("make the captions brighter", ""),
        ("cut the part about color", ""),
    ):
        try:
            app.job(f"projects/{app.id}/edit-request", {"request": request})
            changes = (app.project().get("proposal") or {}).get("changes", [])
            kinds = [change["op"]["type"] for change in changes]
        except AssertionError as problem:
            kinds = [str(problem)[:120]]
        found[request] = kinds
        if wanted:
            assert " ".join(sorted(kinds, reverse=True)) == wanted, found
        else:
            assert "color" not in kinds, found
        try:
            app.page.request.delete(f"{app.url}/api/projects/{app.id}/proposal")
        except Exception:
            pass
    return found


STEPS = {"sliders": sliders, "whole": whole, "piece": piece, "vertical": vertical}
STEPS |= {"word": word, "chat": chat}


def make_projects(options, folder: str) -> tuple[dict, dict, str]:
    """Copies of the project in a temporary folder: {"plain", "vertical", "word"}, and the wrong word."""
    import copy

    store = Store(Path(os.getenv("RELENT_DATA_DIR") or ROOT / "data") / "relent.db")
    for row in store.projects():
        project = store.project(row["id"])
        path, result = project.get("video_path") or "", project.get("result") or {}
        if options.project.lower() in project["name"].lower() and os.path.isfile(path):
            if result.get("segments"):
                break
    else:
        raise SystemExit("No project with this name, a video and a transcript.")
    rate = frame_rate(path)
    whole_video = new_timeline(rate, media_info(path)["seconds"])
    part = part_of(whole_video, round(options.start * rate), round(options.seconds * rate))
    middle = (part["clips"][0]["in"] + part["clips"][0]["out"]) // 2
    # A real cut: half a second in the middle is gone.
    plain = apply_op(part, {"type": "remove", "in": middle, "out": middle + round(rate / 2)})
    tall = apply_op(part, {"type": "set", "shape": "vertical", "captions": True})
    tall = apply_op(tall, {"type": "set", "caption_style": "spotlight"})
    styled = apply_op(part, {"type": "set", "captions": True})
    styled = apply_op(styled, {"type": "set", "caption_style": "marker"})
    # One right word of this part gets wrong letters.
    spoiled, wrong = copy.deepcopy(result), {}
    first, last = options.start + 1, options.start + options.seconds - 1
    for number, line in enumerate(spoiled["segments"]):
        for place, said in enumerate(line.get("words") or []):
            bare = said[2].strip(".,?!")
            if (
                not wrong
                and first < said[0]
                and said[1] < last
                and len(bare) > 5
                and bare.isalpha()
            ):
                new = said[2].replace(bare, f"{bare}xen")
                wrong = {"line": number, "word": place, "was": new, "text": said[2]}
                wrong |= {"start": said[0]}
                said[2] = new
                line["text"] = " ".join(one[2] for one in line["words"])
    if not wrong:
        raise SystemExit("There is no long word in this part. Choose another --start.")
    store = Store(Path(folder) / "relent.db")
    made = {
        "plain": store.create_project("plain", path, result, plain),
        "vertical": store.create_project("vertical", path, result, tall),
        "word": store.create_project("word", path, spoiled, styled),
    }
    return made, wrong, project["name"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder")
    parser.add_argument("--project", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=24.0)
    parser.add_argument("--steps", default=",".join(STEPS))
    options = parser.parse_args()
    from playwright.sync_api import sync_playwright

    folder = Path(options.folder)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        projects, wrong, name = make_projects(options, data)
        print("project:", name)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        settings = {**os.environ, "RELENT_DATA_DIR": data, "PORT": str(port), "RELOAD": "false"}
        with open(folder / "server.log", "w", encoding="utf-8") as log:
            server = subprocess.Popen(
                [sys.executable, os.getenv("APP_TEST_SERVER") or "server.py"],
                cwd=ROOT,
                env={**settings, "PYTHONIOENCODING": "utf-8"},
                stdout=log,
                stderr=log,
            )
            report = {"project": name, "start": options.start, "seconds": options.seconds}
            try:
                url = f"http://127.0.0.1:{port}"
                for _ in range(240):
                    try:
                        urllib.request.urlopen(f"{url}/api/health", timeout=2).read()
                        break
                    except OSError:
                        time.sleep(0.5)
                with sync_playwright() as player:
                    browser = _browser(player)
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    page.add_init_script(KEEP)
                    problems: list[str] = []
                    page.on("pageerror", lambda error: problems.append(str(error)))
                    app = App(page, url, folder, projects)
                    app.wrong = wrong
                    for step in options.steps.split(","):
                        try:
                            report[step] = {"ok": True, **STEPS[step](app)}
                        except Exception as error:
                            page.screenshot(path=folder / f"{step}_problem.png")
                            text = "".join(traceback.format_exception_only(error)).strip()
                            report[step] = {"ok": False, "problem": text[:900]}
                        print(f"{step}: {json.dumps(report[step], ensure_ascii=False)}")
                    report["page_errors"] = problems
                    browser.close()
            finally:
                server.terminate()
                server.wait(20)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (folder / "app.json").write_text(text, encoding="utf-8")
    good = [step for step in options.steps.split(",") if report[step]["ok"]]
    print(f"{len(good)} of {len(options.steps.split(','))} steps are good. Page errors: {problems}")


def _browser(player):
    path = os.getenv("CHROME_PATH")
    ways = [{"executable_path": path}] if path else [{"channel": "chrome"}, {"channel": "msedge"}]
    for way in ways:
        try:
            return player.chromium.launch(
                **way, args=["--autoplay-policy=no-user-gesture-required", "--ignore-gpu-blocklist"]
            )
        except Exception as error:
            last = error
    raise SystemExit(f"Chrome or Edge could not start: {last}")


if __name__ == "__main__":
    main()
