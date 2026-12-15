"""Record a LinkedIn-ready video of the app running on a laptop.

It runs the real project: real `uv sync` and `pytest` output in a terminal, then
drives the real Streamlit app and FastAPI docs in a headless Microsoft Edge,
and composites the screenshots onto a laptop on a desk, with captions.

    uv run python scripts/record_demo.py                    # your key from .env
    uv run python scripts/record_demo.py --provider openai
    uv run python scripts/record_demo.py --provider demo    # no key: scripted model replies

Output: media/content-engine-demo.mp4 (1920x1080, 30 fps, H.264 + AAC narration) and
media/content-engine-demo.srt (subtitles to upload with it). The voice-over is generated
offline with Kokoro, an open-source (Apache-2.0) text-to-speech model; the model files
(~350 MB) are downloaded to .cache/kokoro on first use. Pass --no-narration to skip it.
In demo mode the video carries a "Demo mode" badge, because the model text is scripted.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# --- Geometry ----------------------------------------------------------------
W, H, FPS = 1920, 1080, 30  # output video
CW, CH = 2880, 1620  # composition canvas (1.5x, so the camera can zoom crisply)
SX, SY, SW, SH = 540, 96, 1800, 1125  # laptop screen on the canvas (16:10)
CHROME_H = 88  # browser tab strip + address bar, in screen pixels
VIEW_W = 1280  # browser viewport, CSS pixels
DSF = SW / VIEW_W  # device scale factor so screenshots fill the screen width
VIEW_H = math.ceil((SH - CHROME_H) / DSF)
CAM_WIDE = (1.0, CW / 2, CH / 2)
CAM_SCREEN = (1.37, SX + SW / 2, SY + SH / 2 + 4)

FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (name, "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(str(FONTS / candidate), size)
        except OSError:
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


# --- Timeline ----------------------------------------------------------------
@dataclass
class Scene:
    caption: str
    number: int | None
    narration: str = ""
    camera: tuple[float, float, float] = CAM_SCREEN


@dataclass
class Shot:
    image: Image.Image  # screen-sized RGB
    duration: float
    scene: int
    cursor: tuple[float, float] | None = None
    click: bool = False
    cue: object = None  # narration that starts with this shot


@dataclass
class Timeline:
    scenes: list[Scene] = field(default_factory=list)
    shots: list[Shot] = field(default_factory=list)
    narration: dict[object, str] = field(default_factory=dict)  # cue key -> text
    _pending: object = None

    def scene(self, caption: str, number: int | None, narration: str = "") -> int:
        """Start a scene. Its narration (which can be filled in later) starts with it."""
        self.scenes.append(Scene(caption, number, narration))
        index = len(self.scenes) - 1
        self.say(("scene", index), narration)
        return index

    def say(self, key: object, text: str) -> None:
        """Narrate ``text`` from the next shot on."""
        self.narration[key] = text
        self._pending = key

    def add(self, shot: Shot) -> Shot:
        if self._pending is not None:
            shot.cue, self._pending = self._pending, None
        self.shots.append(shot)
        return shot


# --- Terminal ------------------------------------------------------------------
GREY, YELLOW, GREEN, BLUE, WHITE = "#cccccc", "#f9f1a5", "#16c60c", "#3b78ff", "#f2f2f2"


class Terminal:
    """A Windows Terminal look-alike that shows real command output."""

    def __init__(self, timeline: Timeline, prompt: str) -> None:
        self.t = timeline
        self.prompt = prompt
        self.lines: list[list[tuple[str, str]]] = [[]]
        self.mono = font("consola.ttf", 25)
        self.ui = font("segoeui.ttf", 19)
        self.sym = font("seguisym.ttf", 19)
        self.scene = 0

    def _render(self, cursor: bool) -> Image.Image:
        img = Image.new("RGB", (SW, SH), "#0c0c0c")
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, SW, 46], fill="#202020")
        d.rounded_rectangle([12, 8, 330, 58], radius=8, fill="#0c0c0c")
        d.text((30, 16), ">_", font=self.mono, fill=WHITE)
        d.text((70, 14), "Windows PowerShell", font=self.ui, fill=WHITE)
        for i, glyph in enumerate(("\u2013", "\u25a1", "\u2715")):
            d.text((SW - 160 + i * 52, 12), glyph, font=self.sym, fill="#bbbbbb")
        line_h, top = 34, 70
        visible = (SH - top - 20) // line_h
        for row, segments in enumerate(self.lines[-visible:]):
            x = 24
            for text, color in segments:
                d.text((x, top + row * line_h), text, font=self.mono, fill=color)
                x += self.mono.getlength(text)
            if cursor and row == len(self.lines[-visible:]) - 1:
                d.rectangle(
                    [x + 2, top + row * line_h + 4, x + 15, top + row * line_h + 30], fill=GREY
                )
        return img

    def _shot(self, duration: float, cursor: bool = True) -> None:
        self.t.add(Shot(self._render(cursor), duration, self.scene))

    def _write(self, text: str, color: str = GREY) -> None:
        self.lines[-1].append((text, color))

    def _newline(self) -> None:
        self.lines.append([])

    def show_prompt(self, hold: float) -> None:
        self._write(self.prompt + " ")
        self._shot(hold)

    def run(self, command: str, output: list[tuple[str, str]], cps: float = 22) -> None:
        program, _, rest = command.partition(" ")
        typed = ""
        for ch in program + (" " + rest if rest else ""):
            typed += ch
            if len(typed) % 2 == 0 or len(typed) == len(command):
                self.lines[-1] = [(self.prompt + " ", GREY)]
                self._write(typed[: len(program)], YELLOW)
                self._write(typed[len(program) :], GREY)
                self._shot(2 / cps)
        self._shot(0.35)
        for text, color in output:
            self._newline()
            self._write(text, color)
            self._shot(0.09, cursor=False)
        self._newline()
        self._shot(0.6)
        self.show_prompt(0.5)


# --- Browser -------------------------------------------------------------------
def compose_browser(screenshot: Image.Image, title: str, url: str) -> Image.Image:
    img = Image.new("RGB", (SW, SH), "#ffffff")
    d = ImageDraw.Draw(img)
    ui, small = font("segoeui.ttf", 19), font("segoeui.ttf", 20)
    sym, sym_small = font("seguisym.ttf", 17), font("seguisym.ttf", 20)
    d.rectangle([0, 0, SW, 40], fill="#dee1e6")
    d.rounded_rectangle([10, 6, 380, 48], radius=10, fill="#ffffff")
    d.ellipse([26, 15, 44, 33], fill="#ff4b4b")  # Streamlit-red favicon dot
    title = title or "Streamlit"
    d.text((56, 11), title if len(title) <= 26 else title[:25] + "\u2026", font=ui, fill="#202124")
    d.text((352, 13), "\u2715", font=sym, fill="#5f6368")
    for i, glyph in enumerate(("\u2013", "\u25a1", "\u2715")):
        d.text((SW - 160 + i * 52, 10), glyph, font=sym, fill="#5f6368")
    d.rectangle([0, 40, SW, CHROME_H], fill="#ffffff")
    for i, glyph in enumerate(("\u2190", "\u2192", "\u21bb")):
        d.text((22 + i * 44, 50), glyph, font=sym_small, fill="#5f6368")
    d.rounded_rectangle([160, 47, SW - 120, 81], radius=17, fill="#f1f3f4")
    shown = re.sub(r"^https?://", "", url).rstrip("/")
    d.text((188, 51), "\U0001f512", font=sym, fill="#5f6368")
    d.text((224, 51), shown, font=small, fill="#202124")
    d.line([0, CHROME_H - 1, SW, CHROME_H - 1], fill="#dadce0")
    img.paste(screenshot.convert("RGB").crop((0, 0, SW, SH - CHROME_H)), (0, CHROME_H))
    return img


class Browser:
    def __init__(self, page, timeline: Timeline) -> None:
        self.page = page
        self.t = timeline
        self.scene = 0
        self.cursor: tuple[float, float] | None = None
        self.last: Image.Image | None = None

    def shot(self, duration: float, click: bool = False) -> Shot:
        png = self.page.screenshot()
        self.last = compose_browser(Image.open(BytesIO(png)), self.page.title(), self.page.url)
        shot = Shot(self.last, duration, self.scene, self.cursor, click)
        self.t.add(shot)
        return shot

    def hold(self, duration: float) -> None:
        self.t.add(Shot(self.last, duration, self.scene, self.cursor))

    def _screen_point(self, locator) -> tuple[float, float]:
        box = locator.bounding_box()
        return (
            (box["x"] + box["width"] / 2) * DSF,
            (box["y"] + box["height"] / 2) * DSF + CHROME_H,
        )

    def move_to(self, locator, duration: float = 0.55) -> None:
        locator.scroll_into_view_if_needed()
        if self.last is None:
            self.shot(0.1)
        target = self._screen_point(locator)
        start = self.cursor or (target[0] + 260, target[1] + 220)
        frames = max(1, int(duration * FPS))
        for i in range(1, frames + 1):
            p = 0.5 - math.cos(math.pi * i / frames) / 2  # ease in-out
            self.cursor = (
                start[0] + (target[0] - start[0]) * p,
                start[1] + (target[1] - start[1]) * p,
            )
            self.t.add(Shot(self.last, 1 / FPS, self.scene, self.cursor))
        self.page.mouse.move(target[0] / DSF, (target[1] - CHROME_H) / DSF)

    def click(self, locator, hold: float = 0.25) -> None:
        self.move_to(locator)
        locator.click()
        self.shot(hold, click=True)

    def type(self, locator, text: str, cps: float = 20) -> None:
        self.click(locator, hold=0.15)
        for i in range(0, len(text), 2):
            chunk = text[i : i + 2]
            self.page.keyboard.type(chunk)
            self.shot(len(chunk) / cps)

    def wait_until(self, done, timeout: float = 180, max_hold: float = 0.5) -> None:
        """Film the page while it works: each capture is held for the real time it
        took (capped, so slow model calls play back faster)."""
        deadline = time.monotonic() + timeout
        previous = time.monotonic()
        while True:
            shot = self.shot(0.0)
            now = time.monotonic()
            shot.duration = min(now - previous, max_hold) or 1 / FPS
            previous = now
            if done() or now > deadline:
                break
        self.page.wait_for_timeout(400)
        self.shot(0.6)

    def scroll(self, pixels: int, steps: int = 8) -> None:
        self.page.mouse.move(VIEW_W / 2, VIEW_H / 2)
        for _ in range(steps):
            self.page.mouse.wheel(0, pixels / steps)
            self.page.wait_for_timeout(70)
            self.shot(0.12)


# --- Compositing -----------------------------------------------------------------
def vertical_gradient(size, top, bottom) -> Image.Image:
    w, h = size
    col = Image.new("RGB", (1, h))
    t, b = (
        Image.new("RGB", (1, 1), top).getpixel((0, 0)),
        Image.new("RGB", (1, 1), bottom).getpixel((0, 0)),
    )
    for y in range(h):
        f = y / max(1, h - 1)
        col.putpixel((0, y), tuple(int(t[i] + (b[i] - t[i]) * f) for i in range(3)))
    return col.resize((w, h))


def build_desk() -> Image.Image:
    """Wall, desk, soft light and a laptop with an empty screen."""
    horizon = 1140
    canvas = vertical_gradient((CW, CH), "#11151f", "#262d3d")
    desk = vertical_gradient((CW, CH - horizon), "#3a2f29", "#17120f")
    grain = Image.new("L", desk.size, 0)
    gd = ImageDraw.Draw(grain)
    for y in range(0, desk.size[1], 7):
        gd.line([0, y, CW, y + (y % 23) - 11], fill=18 + (y * 37) % 22, width=2)
    desk = Image.composite(
        Image.new("RGB", desk.size, "#4b3d34"), desk, grain.filter(ImageFilter.GaussianBlur(2))
    )
    canvas.paste(desk, (0, horizon))
    ImageDraw.Draw(canvas).line([0, horizon, CW, horizon], fill="#5a4a40", width=3)

    glow = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(glow).ellipse([340, -200, 2540, 1300], fill=70)
    canvas = Image.composite(
        Image.new("RGB", (CW, CH), "#4a5c8c"), canvas, glow.filter(ImageFilter.GaussianBlur(220))
    )

    shadow = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(shadow).ellipse([260, 1270, 2620, 1400], fill=200)
    canvas = Image.composite(
        Image.new("RGB", (CW, CH), "#050505"), canvas, shadow.filter(ImageFilter.GaussianBlur(28))
    )

    d = ImageDraw.Draw(canvas)
    lid = [SX - 38, SY - 42, SX + SW + 38, SY + SH + 48]
    d.rounded_rectangle([lid[0] - 3, lid[1] - 3, lid[2] + 3, lid[3] + 3], radius=40, fill="#4b4e55")
    d.rounded_rectangle(lid, radius=36, fill="#141518")
    cx = SX + SW / 2
    d.ellipse([cx - 7, SY - 28, cx + 7, SY - 14], fill="#050505", outline="#2a2c31")
    d.rectangle([SX, SY, SX + SW, SY + SH], fill="#000000")

    top, bottom = lid[3], lid[3] + 58
    deck = vertical_gradient((2240, bottom - top), "#5b5f66", "#2a2c30")
    mask = Image.new("L", deck.size, 0)
    ImageDraw.Draw(mask).polygon(
        [(120, 0), (2120, 0), (2240, bottom - top), (0, bottom - top)], fill=255
    )
    canvas.paste(deck, (int(cx - 1120), top), mask)
    d.line([cx - 1000, top + 1, cx + 1000, top + 1], fill="#1d1e21", width=4)
    d.rounded_rectangle([cx - 160, top + 3, cx + 160, top + 15], radius=6, fill="#3c3f45")
    d.line([cx - 1118, bottom - 2, cx + 1118, bottom - 2], fill="#7a7e86", width=2)
    return canvas


def build_glare() -> Image.Image:
    glare = Image.new("L", (SW, SH), 0)
    gd = ImageDraw.Draw(glare)
    for i in range(0, SW + SH, 6):
        alpha = max(0, int(16 - i / 120))
        gd.line([i, 0, 0, i], fill=alpha, width=6)
    overlay = Image.new("RGBA", (SW, SH), (255, 255, 255, 0))
    overlay.putalpha(glare)
    return overlay


def draw_cursor(img: Image.Image, pos: tuple[float, float], click: bool) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    x, y = pos
    if click:
        d.ellipse([x - 26, y - 26, x + 26, y + 26], outline="#6c8cff", width=4)
    s = 1.6
    pts = [(0, 0), (0, 25), (6.5, 19), (11, 29), (15, 27), (10.5, 17.5), (19, 17.5)]
    poly = [(x + px * s, y + py * s) for px, py in pts]
    d.polygon(poly, fill="#ffffff", outline="#000000")
    return img


def caption_image(scene: Scene) -> Image.Image:
    f_text, f_num = font("seguisb.ttf", 36), font("segoeuib.ttf", 30)
    text_w = f_text.getlength(scene.caption)
    badge = 56 if scene.number else 0
    pill_w, pill_h = int(text_w + badge + 64), 76
    img = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, pill_w - 1, pill_h - 1], radius=38, fill=(12, 15, 24, 225))
    x = 28
    if scene.number:
        d.ellipse([18, 12, 70, 64], fill="#6c8cff")
        num = str(scene.number)
        d.text((44 - f_num.getlength(num) / 2, 17), num, font=f_num, fill="#ffffff")
        x = 18 + badge + 10
    d.text((x, 15), scene.caption, font=f_text, fill="#ffffff")
    return img


def demo_badge() -> Image.Image:
    f = font("seguisb.ttf", 24)
    text = "DEMO MODE \u00b7 scripted model replies"
    w = int(f.getlength(text) + 40)
    img = Image.new("RGBA", (w, 46), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, 45], radius=23, fill=(255, 196, 0, 235))
    d.text((20, 8), text, font=f, fill="#1b1b1b")
    return img


def title_card(lines: list[tuple[str, int, str]]) -> Image.Image:
    img = vertical_gradient((W, H), "#101521", "#1f2740")
    d = ImageDraw.Draw(img)
    total = sum(size * 1.45 for _, size, _ in lines)
    y = (H - total) / 2
    for text, size, color in lines:
        f = font("segoeuib.ttf" if size >= 60 else "seguisb.ttf", size)
        d.text(((W - f.getlength(text)) / 2, y), text, font=f, fill=color)
        y += size * 1.45 + (24 if size >= 60 else 0)
    return img


def with_alpha(img: Image.Image, opacity: float) -> Image.Image:
    if opacity >= 1:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda a: int(a * opacity)))
    return out


# --- Narration -------------------------------------------------------------------
TTS_DIR = ROOT / ".cache" / "kokoro"
TTS_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
TTS_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
LEAD, TAIL = 0.35, 0.6  # silence before and after each scene's narration, in seconds
INTRO_NARRATION = (
    "This is a multi-agent content engine, built with LangGraph, FastAPI and Streamlit, "
    "running locally on a laptop."
)
OUTRO_NARRATION = "Topic in. Blog draft out."


class Narrator:
    """Offline text-to-speech with Kokoro (Apache-2.0)."""

    def __init__(self, voice: str, speed: float) -> None:
        import urllib.request

        from kokoro_onnx import Kokoro

        TTS_DIR.mkdir(parents=True, exist_ok=True)
        for name in TTS_FILES:
            path = TTS_DIR / name
            if not path.exists():
                print(f"Downloading {name} (first run only)...")
                partial = path.with_suffix(path.suffix + ".part")
                urllib.request.urlretrieve(f"{TTS_RELEASE}/{name}", partial)
                partial.replace(path)
        self.kokoro = Kokoro(str(TTS_DIR / TTS_FILES[0]), str(TTS_DIR / TTS_FILES[1]))
        self.voice, self.speed, self.rate = voice, speed, 24000

    def speak(self, text: str):
        samples, self.rate = self.kokoro.create(
            text, voice=self.voice, speed=self.speed, lang="en-us"
        )
        return samples


def srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> None:
    """One subtitle per sentence, timed in proportion to its length."""
    entries = []
    for start, duration, text in cues:
        sentences = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]
        total = sum(len(x) for x in sentences)
        t = start
        for sentence in sentences:
            span = duration * len(sentence) / total
            words, lines, line = sentence.split(), [], ""
            for word in words:  # wrap at ~42 characters, LinkedIn's comfortable width
                if line and len(line) + len(word) + 1 > 42:
                    lines.append(line)
                    line = word
                else:
                    line = f"{line} {word}".strip()
            lines.append(line)
            pairs = [lines[i : i + 2] for i in range(0, len(lines), 2)]  # two lines per cue
            chars = sum(len(ln) for ln in lines)
            for pair in pairs:
                part = span * sum(len(ln) for ln in pair) / chars
                entries.append((t, t + part, "\n".join(pair)))
                t += part
    path.write_text(
        "\n".join(
            f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{body}\n"
            for i, (a, b, body) in enumerate(entries, start=1)
        ),
        encoding="utf-8",
    )


def mux_narration(video: Path, out: Path, clips: dict, cues: list, rate: int, seconds: float):
    """Lay each clip at its cue time, then add the track to the video as AAC audio."""
    import numpy as np
    import soundfile

    track = np.zeros(int(seconds * rate), dtype=np.float32)
    for start, key in cues:
        clip = clips[key]
        a = int(start * rate)
        b = min(len(track), a + len(clip))
        track[a:b] += clip[: b - a]
    peak = float(np.abs(track).max()) or 1.0
    track *= 0.9 / peak
    wav = out.with_suffix(".narration.wav")
    soundfile.write(wav, track, rate, subtype="PCM_16")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-i", str(video), "-i", str(wav),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            "-movflags", "+faststart", str(out),
        ],
        check=True,
    )  # fmt: skip
    wav.unlink()


class Renderer:
    def __init__(
        self, path: Path, timeline: Timeline, badge: bool, durations: dict | None = None
    ) -> None:
        self.t = timeline
        self.desk = build_desk()
        self.glare = build_glare()
        self.captions = [caption_image(s) for s in timeline.scenes]
        self.badge = demo_badge() if badge else None
        self.cam = list(CAM_WIDE)
        self.writer = imageio_ffmpeg.write_frames(
            str(path),
            (W, H),
            fps=FPS,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=8,
            output_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"],
        )
        self.writer.send(None)
        self.frames = 0
        self._screen_cache: tuple[object, Image.Image] | None = None
        self.durations = durations or {}  # narration length per cue key, in seconds
        self.cues: list[tuple[float, object]] = []  # (start time, cue key)
        self._pad_cues()

    def _pad_cues(self) -> None:
        """Hold the picture longer wherever a narration line needs more time than the
        shots between its cue and the next one."""
        shots = self.t.shots
        starts = [i for i, shot in enumerate(shots) if shot.cue in self.durations]
        for k, start in enumerate(starts):
            end = starts[k + 1] if k + 1 < len(starts) else len(shots)
            shown = sum(shot.duration for shot in shots[start:end])
            needed = LEAD + self.durations[shots[start].cue] + TAIL
            shots[end - 1].duration += max(0.0, needed - shown)

    def emit(self, frame: Image.Image) -> None:
        self.writer.send(frame.convert("RGB").tobytes())
        self.frames += 1

    def laptop_frame(self, screen: Image.Image, cam, key: object) -> Image.Image:
        if not self._screen_cache or self._screen_cache[0] != key:
            canvas = self.desk.copy()
            lit = screen.convert("RGBA")
            lit.alpha_composite(self.glare)
            canvas.paste(lit.convert("RGB"), (SX, SY))
            self._screen_cache = (key, canvas)
        canvas = self._screen_cache[1]
        z, cx, cy = cam
        bw, bh = CW / z, CH / z
        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        return canvas.resize((W, H), Image.BICUBIC, box=box)

    def overlay(self, frame: Image.Image, scene: int | None, t_in_scene: float) -> Image.Image:
        frame = frame.convert("RGBA")
        if scene is not None and self.t.scenes[scene].caption:
            cap = with_alpha(self.captions[scene], min(1.0, t_in_scene / 0.35))
            frame.alpha_composite(cap, ((W - cap.width) // 2, H - cap.height - 30))
        if self.badge is not None:
            frame.alpha_composite(self.badge, (W - self.badge.width - 28, 26))
        return frame

    def step_camera(self, target, dt: float = 1 / FPS, tau: float = 0.6) -> tuple:
        k = 1 - math.exp(-dt / tau)
        self.cam = [c + (t - c) * k for c, t in zip(self.cam, target, strict=True)]
        return tuple(self.cam)

    def render(self, intro: Image.Image, outro_lines: list[tuple[str, int, str]]) -> None:
        shots = self.t.shots
        first = shots[0].image
        # Intro card, then cross-fade onto the laptop.
        if "intro" in self.durations:
            self.cues.append((0.3, "intro"))
        wide_hold = max(1.4, 0.3 + self.durations.get("intro", 0) + 0.3 - 3.2)
        for _ in range(int(2.6 * FPS)):
            self.emit(intro)
        for i in range(int(0.6 * FPS)):
            frame = self.laptop_frame(first, CAM_WIDE, "first")
            self.emit(Image.blend(intro, frame, (i + 1) / (0.6 * FPS)))
        for _ in range(int(wide_hold * FPS)):
            self.emit(self.laptop_frame(first, CAM_WIDE, "first"))

        # The recorded shots, frame by frame.
        clock, scene, scene_start, debt = 0.0, None, 0.0, 0.0
        for index, shot in enumerate(shots):
            if shot.scene != scene:
                scene, scene_start = shot.scene, clock
            if shot.cue in self.durations:
                self.cues.append((self.frames / FPS + LEAD, shot.cue))
            image = draw_cursor(shot.image, shot.cursor, shot.click) if shot.cursor else shot.image
            debt += shot.duration
            while debt >= 1 / FPS - 1e-9:
                target = self.t.scenes[scene].camera
                elapsed = clock - scene_start
                push = 0.02 * min(elapsed / 8, 1)  # slow push-in within each scene
                cam = self.step_camera((target[0] + push, target[1], target[2]))
                frame = self.laptop_frame(image, cam, index)
                self.emit(self.overlay(frame, scene, elapsed))
                clock += 1 / FPS
                debt -= 1 / FPS

        # Pull back to the whole laptop and show the end card.
        last = shots[-1].image
        for _ in range(int(1.4 * FPS)):
            cam = self.step_camera(CAM_WIDE)
            self.emit(self.overlay(self.laptop_frame(last, cam, "last"), None, 0))
        outro = title_card(outro_lines)
        laptop = self.laptop_frame(last, CAM_WIDE, "last")
        if "outro" in self.durations:
            self.cues.append((self.frames / FPS + 0.3, "outro"))
        for i in range(int(0.7 * FPS)):
            self.emit(Image.blend(laptop, outro, (i + 1) / (0.7 * FPS)))
        for _ in range(int(max(3.2, self.durations.get("outro", 0) + 1.2) * FPS)):
            self.emit(outro)
        self.writer.close()


# --- Recording -------------------------------------------------------------------
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def run_command(args: list[str]) -> list[str]:
    env = os.environ | {"NO_COLOR": "1", "PYTHONIOENCODING": "utf-8", "UV_NO_PROGRESS": "1"}
    done = subprocess.run(
        args, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    lines = (done.stdout + done.stderr).splitlines()
    return [
        ANSI.sub("", ln).rstrip() for ln in lines if ln.strip() and "hardlink" not in ln.lower()
    ]


def free_port(preferred: int) -> int:
    for port in (preferred, *range(preferred + 1, preferred + 50)):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port")


def start_streamlit(port: int, env: dict) -> tuple[subprocess.Popen, list[str]]:
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "app.py",
            f"--server.port={port}", "--server.address=localhost", "--server.headless=true",
            "--browser.gatherUsageStats=false", "--client.toolbarMode=minimal",
        ],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace",
    )  # fmt: skip
    lines: list[str] = []
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.1)
            continue
        line = ANSI.sub("", line).rstrip()
        if line and not re.search(r"(Network|External) URL", line):
            lines.append(line.strip())
        if "URL:" in line:
            break
    return proc, lines


def wait_http(url: str, timeout: float = 60) -> None:
    import urllib.request

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"{url} did not come up")


def record(provider: str, out: Path, narrator: Narrator | None) -> None:
    from playwright.sync_api import sync_playwright

    timeline = Timeline()
    env = os.environ | {"LLM_PROVIDER": provider, "PYTHONIOENCODING": "utf-8"}

    # 1. Terminal: real commands, real output.
    print("Running uv sync and the test suite...")
    sync_out = run_command(["uv", "sync"])
    test_out = run_command(["uv", "run", "pytest"])
    summary = next((ln for ln in reversed(test_out) if "passed" in ln), "tests passed")
    passed = re.search(r"(\d+) passed", summary)

    ui_port, api_port = free_port(8501), free_port(8000)
    streamlit, streamlit_out = start_streamlit(ui_port, env)
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "content_engine.api.main:app", "--port", str(api_port)],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        tests = f" \u00b7 {passed.group(1)} tests passing" if passed else ""
        test_count = passed.group(1) if passed else "the"
        terminal_scene = timeline.scene(
            f"uv: one command, a locked environment{tests}",
            1,
            "One command with uv sets up a locked, reproducible environment, and all "
            f"{test_count} tests pass without calling a model. Then we launch the Streamlit app.",
        )
        term = Terminal(timeline, f"PS {ROOT}>")
        term.scene = terminal_scene
        term.show_prompt(0.6)
        term.run("uv sync", [(ln, GREY) for ln in sync_out[-3:]])
        test_lines = [
            (ln, GREEN if "passed" in ln or set(ln) <= set(". [%]0123456789") else GREY)
            for ln in test_out[-3:]
        ]
        term.run("uv run pytest", test_lines)
        term.run(
            "uv run streamlit run app.py",
            [(ln, BLUE if "URL" in ln else GREY) for ln in streamlit_out[-3:]],
        )

        wait_http(f"http://localhost:{ui_port}/_stcore/health")
        wait_http(f"http://127.0.0.1:{api_port}/health")

        print("Driving the app in Microsoft Edge...")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(
                viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=DSF
            )
            b = Browser(page, timeline)

            # 2. Blog generator
            b.scene = timeline.scene(
                "LangGraph DAG: title \u2192 content \u2192 router \u2192 translate \u2192 review",
                2,
                "Give it a topic and choose a language. Six agents work through a LangGraph "
                "workflow. One brainstorms the title, one writes the post, a router checks the "
                "language, a translation agent rewrites it in French, another translates it "
                "back into English, and a reviewer checks the translation against the original. "
                "The result is a Markdown post to download.",
            )
            page.goto(f"http://localhost:{ui_port}/")
            page.get_by_role("button", name="Generate post").wait_for()
            page.wait_for_timeout(800)
            b.shot(0.8)
            b.type(page.get_by_label("Topic"), "Building stateful AI agents with LangGraph")
            language = page.get_by_role("combobox", name="Output language")
            b.click(language, hold=0.3)
            page.keyboard.press("Control+A")
            page.keyboard.type("French")
            b.shot(0.3)
            page.keyboard.press("Enter")
            b.shot(0.4)
            b.click(page.get_by_role("button", name="Generate post"), hold=0.1)
            page.wait_for_timeout(250)
            b.scroll(330, steps=4)  # bring the live agent steps into view
            b.wait_until(lambda: page.get_by_role("button", name="Download Markdown").count() > 0)
            ready = page.get_by_text(re.compile(r"^(Post ready|Needs review)$"))
            if ready.count():
                b.click(ready.first, hold=0.4)  # expand: one step per agent
                b.shot(2.2)
            b.scroll(520, steps=8)
            b.hold(1.0)
            b.scroll(600, steps=8)
            b.hold(0.8)

            # 3. Chat with memory
            b.click(page.get_by_role("link", name="Chat with memory"), hold=0.6)
            b.scene = timeline.scene(
                "Memory: a LangGraph checkpointer keeps each conversation",
                3,
                "The writing assistant has memory. A LangGraph checkpointer stores each "
                "conversation thread.",
            )
            page.get_by_placeholder("Message the writing assistant").wait_for()
            b.shot(0.5)
            chat = page.get_by_placeholder("Message the writing assistant")
            for n, message in enumerate(
                (
                    "I'm writing for beginner Python developers. "
                    "Suggest 3 blog ideas about AI agents.",
                    "Which one fits my audience best?",
                ),
                start=1,
            ):
                if n == 2:
                    timeline.say(
                        "chat-follow-up",
                        "So when I ask which idea fits best, it still knows who my audience is.",
                    )
                b.type(chat, message, cps=26)
                page.keyboard.press("Enter")
                b.wait_until(lambda n=n: page.get_by_text(f"{2 * n} messages stored").count() > 0)
                b.hold(1.0)

            # 4. Research agent with tools
            b.click(page.get_by_role("link", name="Research agent"), hold=0.6)
            b.scene = timeline.scene(
                "Tool calling: the agent picks a tool, then reasons over the result", 4
            )
            page.get_by_text("Blog math").wait_for()
            b.shot(0.6)
            b.click(page.get_by_text("Blog math"), hold=0.2)
            b.wait_until(
                lambda: (
                    page.get_by_text(re.compile(r"Used \d+ tools? in")).count() > 0
                    or page.get_by_text(re.compile(r"^Used \d+ tools?$")).count() > 0
                )
            )
            used = page.get_by_text(re.compile(r"^Used \d+ tools?"))
            if used.count():
                b.click(used.first, hold=0.4)
                b.shot(1.6)
            b.hold(1.0)
            if page.get_by_text(re.compile(r"^Calculated")).count():
                tool = "Here it calls a calculator, reads the result, and turns it into an answer."
            elif page.get_by_text(re.compile(r"^Searched Wikipedia")).count():
                tool = "Here it searches Wikipedia, reads the result, and turns it into an answer."
            else:
                tool = "It calls tools, reads the results, and reasons its way to an answer."
            timeline.narration[("scene", b.scene)] = (
                "The research agent decides for itself when it needs a tool. " + tool
            )

            # 5. Coding agent
            b.click(page.get_by_role("link", name="Coding agent"), hold=0.6)
            b.scene = timeline.scene("Writes code, runs it, reads the error, fixes itself", 5)
            page.get_by_label("Task").wait_for()
            b.shot(0.4)
            b.type(
                page.get_by_label("Task"),
                "Find the 10 most common words in a short paragraph about LangGraph "
                "and print them with their counts",
                cps=34,
            )
            b.click(page.get_by_role("button", name="Write and run code"), hold=0.1)
            b.wait_until(
                lambda: page.get_by_text(re.compile("ran successfully|still fails")).count() > 0
            )
            done = page.get_by_text("Done", exact=True)
            if done.count():
                b.click(done.first, hold=0.5)
                b.shot(1.2)
            b.scroll(560, steps=8)
            b.hold(1.0)
            b.scroll(700, steps=8)
            b.hold(1.6)
            outcome = page.get_by_text(re.compile(r"after \d+ attempts?|still fails"))
            summary = outcome.first.inner_text() if outcome.count() else ""
            if "still fails" in summary:
                story = "This time it ran out of attempts, and the last error is shown."
            elif re.search(r"after 1 attempt\b", summary):
                story = (
                    "This time it worked on the first try. When a run fails, the agent reads "
                    "the error and fixes its own code."
                )
            else:
                story = (
                    "The first attempt fails, so it reads the error, fixes its own code, and "
                    "runs it again, successfully."
                )
            timeline.narration[("scene", b.scene)] = (
                "The coding agent writes Python and runs it in a separate process. " + story
            )

            # 6. FastAPI
            b.scene = timeline.scene(
                "Every agent is a FastAPI endpoint \u00b7 traced in LangSmith",
                6,
                "Every agent is also a FastAPI endpoint, ready to plug into other apps, and "
                "every run can be traced in LangSmith.",
            )
            page.goto(f"http://127.0.0.1:{api_port}/docs")
            page.get_by_text("/generate_blog").first.wait_for()
            page.wait_for_timeout(600)
            b.shot(1.2)
            b.click(page.get_by_text("/generate_blog").first, hold=0.6)
            page.wait_for_timeout(500)
            b.shot(1.6)
            browser.close()
    finally:
        streamlit.terminate()
        api.terminate()

    print(f"Rendering {len(timeline.shots)} shots to {out} ...")
    out.parent.mkdir(parents=True, exist_ok=True)
    intro = title_card(
        [
            ("I built a multi-agent content engine", 64, "#ffffff"),
            ("LangGraph \u00b7 FastAPI \u00b7 Streamlit \u00b7 LangSmith \u00b7 uv", 34, "#aab8e8"),
            ("Running on my laptop \u2193", 30, "#7f8db8"),
        ]
    )
    outro = [
        ("Topic in. Blog draft out.", 62, "#ffffff"),
        (
            "4 LangGraph agents \u00b7 memory \u00b7 tools \u00b7 self-correcting code",
            32,
            "#aab8e8",
        ),
        (
            "Groq or OpenAI \u00b7 FastAPI \u00b7 Streamlit \u00b7 LangSmith \u00b7 uv",
            30,
            "#7f8db8",
        ),
    ]
    clips: dict = {}
    texts: dict = {}
    if narrator:
        print("Generating the narration...")
        texts = {"intro": INTRO_NARRATION, "outro": OUTRO_NARRATION}
        texts |= {key: text for key, text in timeline.narration.items() if text}
        clips = {key: narrator.speak(text) for key, text in texts.items()}
    durations = {key: len(clip) / narrator.rate for key, clip in clips.items()} if clips else {}

    video = out.with_suffix(".video.mp4") if clips else out
    renderer = Renderer(video, timeline, badge=provider == "demo", durations=durations)
    renderer.render(intro, outro)
    seconds = renderer.frames / FPS
    if clips:
        mux_narration(video, out, clips, renderer.cues, narrator.rate, seconds)
        video.unlink()
        srt = out.with_suffix(".srt")
        write_srt(srt, [(start, durations[key], texts[key]) for start, key in renderer.cues])
        print(f"Subtitles: {srt}")
    print(f"Done: {out} ({seconds:.1f} s)")


def main() -> None:
    from content_engine.config import get_settings
    from content_engine.llm import PROVIDERS

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--provider", choices=["groq", "openai", "demo"])
    parser.add_argument("--out", type=Path, default=ROOT / "media" / "content-engine-demo.mp4")
    parser.add_argument("--no-narration", action="store_true", help="Skip the voice-over.")
    parser.add_argument(
        "--voice", default="af_heart", help="Kokoro voice, e.g. af_heart, am_michael, bf_emma."
    )
    parser.add_argument("--speed", type=float, default=1.08, help="Speech speed (1.0 = normal).")
    args = parser.parse_args()

    settings = get_settings()
    provider = args.provider or settings.provider
    key_env = PROVIDERS[provider].key_env
    if key_env and not getattr(settings, key_env.lower()):
        print(f"{key_env} is not set, so recording in demo mode (scripted model replies).")
        provider = "demo"
    narrator = None if args.no_narration else Narrator(args.voice, args.speed)
    record(provider, args.out, narrator)


if __name__ == "__main__":
    main()
