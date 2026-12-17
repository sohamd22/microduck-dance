"""Film the duck, and put it next to the clip it copied."""

import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from duck_dance.paths import FONT, OUT, find_clip, load_dance
from duck_dance.performers import perform

# The joined video, in the order shown. Each dance file says how many beats of it to "show".
ORDER = ("griddy", "take_the_l", "fancy_feet", "bunny_hop", "headbanger")
WIDTH, HEIGHT = 960, 1080  # each dancer fills half of a 1920x1080 picture
FPS, RATE = 50, 48000
H264 = ("-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart")
AAC = ("-c:a", "aac", "-b:a", "192k")


def ffmpeg(*args, **options):
    return subprocess.run(["ffmpeg", "-y", "-loglevel", "fatal", *map(str, args)], check=True, **options).stdout


def film(dancing, path):
    """The duck alone, without sound. dancing: what perform() gives."""
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", FPS, "-i", "-"]
    command = ["ffmpeg", "-y", "-loglevel", "error", *raw, *H264, path]
    writer = subprocess.Popen([str(part) for part in command], stdin=subprocess.PIPE)
    camera, renderer = mujoco.MjvCamera(), None
    camera.azimuth, camera.elevation, camera.distance = 175, -9, 0.53
    camera.lookat[:] = 0, 0, 0.142
    for dancer in dancing:
        duck = dancer.duck
        if renderer is None:
            _light(duck.model)
            renderer = mujoco.Renderer(duck.model, HEIGHT, WIDTH)
        camera.lookat[:2] += (duck.position[:2] - camera.lookat[:2]) * dancer.camera_follow
        renderer.update_scene(duck.data, camera)
        writer.stdin.write(renderer.render().tobytes())
    renderer.close()
    writer.stdin.close()
    if writer.wait():
        raise SystemExit("ffmpeg could not write the film")


def _light(model):
    model.mat_reflectance[model.geom_matid[model.geom("floor").id]] = 0.25
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.42, 0.55
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT


def make(name):
    """One dance, next to its clip if that is in clips/. Returns the path of the video."""
    dance = load_dance(name)
    clip, path, seconds = find_clip(dance), OUT / f"{name}.mp4", dance["beats"] * 60 / dance["bpm"]
    OUT.mkdir(exist_ok=True)
    if not clip:
        film(perform(dance), path)
        return path
    with tempfile.TemporaryDirectory() as folder:
        duck, words, song = (Path(folder) / n for n in ("duck.mp4", "words.png", "song.s16"))
        film(perform(dance), duck)
        _words(dance["title"]).save(words)
        song.write_bytes(_song(clip, dance["start"], seconds).tobytes())
        left = dance.get("clip_left", "(iw-ow)/2")  # pixels to cut off the left, or keep the middle
        emote = f"[0:v]fps={FPS},scale=-2:{HEIGHT},crop={WIDTH}:{HEIGHT}:{left}:0[l]"
        still = ["-loop", 1, "-framerate", FPS, "-i"]
        ffmpeg(
            *["-ss", dance["start"], "-i", clip, "-i", duck, *still, words],
            *["-f", "s16le", "-ar", RATE, "-ac", 2, "-i", song],
            *["-filter_complex", f"{emote};[l][1:v]hstack[b];[b][2:v]overlay[v]", "-map", "[v]", "-map", "3:a"],
            *["-t", seconds, *H264, *AAC, path],
        )
    return path


def everything():
    """Every dance in ORDER next to its clip, then all of them joined. Returns the path of the joined video."""
    missing = [name for name in ORDER if not find_clip(load_dance(name))]
    if missing:
        raise SystemExit(f"Put the clips for these in clips/ first: {', '.join(missing)}")
    with ProcessPoolExecutor(3) as pool:
        videos = list(pool.map(make, ORDER))
    path, inputs, graph, songs = OUT / "microduck-dance.mp4", [], "", []
    for i, (name, video) in enumerate(zip(ORDER, videos, strict=True)):
        dance = load_dance(name)
        frames = round(dance["show"] * 60 / dance["bpm"] * FPS)
        inputs += ["-i", video]
        graph += f"[{i}:v]trim=end_frame={frames},setpts=PTS-STARTPTS[v{i}];"
        songs.append(_song(find_clip(dance), dance["start"], frames / FPS))
    graph += "".join(f"[v{i}]" for i in range(len(ORDER))) + f"concat=n={len(ORDER)}[v]"
    # ffmpeg scrambles the music when it joins sound and picture together, so the sound is joined here
    sound = ["-f", "s16le", "-ar", RATE, "-ac", 2, "-i", "-"]
    maps = ["-filter_complex", graph, "-map", "[v]", "-map", f"{len(ORDER)}:a"]
    ffmpeg(*inputs, *sound, *maps, *H264, *AAC, path, input=np.vstack(songs).tobytes())
    return path


def _song(clip, start, seconds):
    """Part of a clip's sound, evened out in volume and faded at the end."""
    raw = ffmpeg("-i", clip, "-vn", "-ar", RATE, "-ac", 2, "-f", "s16le", "-", stdout=subprocess.PIPE)
    length, fade = int(seconds * RATE), int(0.4 * RATE)
    heard = np.frombuffer(raw, np.int16).reshape(-1, 2)[int(start * RATE) :][:length].astype(float)
    song = np.zeros((length, 2))
    song[: len(heard)] = heard
    song[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return (song * min(3, 0.8 * 32767 / max(1, np.abs(song).max()))).astype(np.int16)


def _words(title):
    """The title and both names, on a slight shade that keeps them readable."""
    y = np.arange(HEIGHT)
    shade = np.maximum(150 * (1 - y / 200), 110 * (y - HEIGHT + 130) / 130).clip(0)
    pixels = np.zeros((HEIGHT, 2 * WIDTH, 4), np.uint8)
    pixels[..., :3], pixels[..., 3] = (6, 10, 30), shade[:, None]
    picture = Image.fromarray(pixels)
    for text, size, x, y in ((title, 92, 1, 82), ("Fortnite", 42, 0.5, 1038), ("Microduck", 42, 1.5, 1038)):
        word = _slanted(text.upper(), size)
        picture.alpha_composite(word, (int(x * WIDTH - word.width / 2), int(y - word.height / 2)))
    return picture


def _slanted(text, size, lean=0.14):
    font = ImageFont.truetype(str(FONT), size)
    left, top, right, bottom = font.getbbox(text)
    pad = int((bottom - top) * lean) + 6
    word = Image.new("RGBA", (right - left + 2 * pad, bottom - top + 12), (255, 255, 255, 0))
    ImageDraw.Draw(word).text((pad - left, 6 - top), text, font=font, fill="white")
    slant = (1, lean, -lean * word.height / 2, 0, 1, 0)
    return word.transform(word.size, Image.Transform.AFFINE, slant, Image.Resampling.BICUBIC)
