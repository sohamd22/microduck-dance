"""Follow a dancer's body points through a see-through clip.

python -m training.examples.track clips/Get_Griddy*.webm training/points/griddy.npz --model pose_landmarker_heavy.task

Needs `pip install mediapipe` in an environment of its own, and Google's pose_landmarker_heavy.task file.
"""

import argparse
import subprocess

import mediapipe
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

FPS, SIZE = 50, 720
POINTS = 33


def read_frames(clip):
    """The dancer on plain grey, without the see-through shadow."""
    scale = ["-vf", f"fps={FPS},scale={SIZE}:{SIZE}", "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
    command = ["ffmpeg", "-loglevel", "error", "-c:v", "libvpx-vp9", "-i", clip, "-an", *scale]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE, 4)
    solid = frames[..., 3:] / 255
    solid = np.where(solid > 0.75, solid, 0)
    return (frames[..., :3] * solid + 200 * (1 - solid)).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("out")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model, delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,
    )
    finder = vision.PoseLandmarker.create_from_options(options)
    frames = read_frames(args.clip)
    world = np.full((len(frames), POINTS, 3), np.nan, dtype=np.float32)
    for i, frame in enumerate(frames):
        image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
        found = finder.detect_for_video(image, i * 1000 // FPS).pose_world_landmarks
        if found:
            world[i] = [[point.x, point.y, point.z] for point in found[0]]
    print(f"{len(frames)} frames, dancer not found in {np.isnan(world[:, 0, 0]).sum()}")
    np.savez_compressed(args.out, world=world, fps=FPS)


if __name__ == "__main__":
    main()
