"""Run MediaPipe Holistic on a video and write a .pose file.

Based on SEA's README settings (model_complexity=2, smooth_landmarks=false), with two changes:
  * frames are cropped to the same region used for RTMPose (--crop x y w h)
  * refine_face_landmarks is off (the segmenter only reads body + hands)
Output coordinates are shifted back into full-frame pixels so they line up with the
converted RTMPose file. Header width/height stay the full source size.
(pose-format's videos_to_poses CLI is broken in 0.15.0 - missing simple_video_utils - so
this calls the same library function, load_holistic, directly.)

Run with `python -I` so the user-site TensorFlow (needs protobuf>=6) isn't imported by mediapipe.
"""
import argparse
import cv2
from pose_format.utils.holistic import load_holistic


def frames(path, x, y, w, h):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
    cap.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("out")
    p.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    p.add_argument("--refine-face", action="store_true")
    a = p.parse_args()
    cap = cv2.VideoCapture(a.video)
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    cap.release()
    x, y, w, h = a.crop if a.crop else (0, 0, W, H)
    pose = load_holistic(
        frames(a.video, x, y, w, h), fps=fps, width=w, height=h, progress=True,
        additional_holistic_config={"model_complexity": 2, "smooth_landmarks": False,
                                    "refine_face_landmarks": a.refine_face},
    )
    # crop pixels -> full-frame pixels (only x/y; z is scaled by crop width as MediaPipe does)
    pose.body.data[..., 0] += x
    pose.body.data[..., 1] += y
    pose.header.dimensions.width, pose.header.dimensions.height = W, H
    with open(a.out, "wb") as f:
        pose.write(f)
    print("wrote", a.out, pose.body.data.shape, "crop", (x, y, w, h))


if __name__ == "__main__":
    main()
