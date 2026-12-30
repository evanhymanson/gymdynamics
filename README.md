# GymDynamics

**Can a computer vision model still detect a gymnast upside down?**

I started GymDynamics with a video of myself doing a triple back dismount on rings. My long-term goal is to estimate how a gymnast moves from video. The first step is to find out when a person detector loses sight of the gymnast.

## What happened during the dismount?

I ran pretrained YOLO26n on each of the 142 frames decoded from the clip. At a 5% confidence threshold, the model returned a person box in **134 frames**. All eight misses occurred between frames 44 and 95. By the end of the clip, confidence had stabilized around 90%.

![YOLO26n confidence drops several times during the dismount, then recovers to about 90%. Red dots mark eight frames with no person detection.](docs/rings-confidence.png)

The black line shows the highest person score in each frame. Red dots at zero mark frames where no score met the 5% threshold. The dashed lines show the thresholds I tested.

### How the threshold affects coverage

| Confidence threshold | Frames with a person box | Frames missed | Coverage |
| ---: | ---: | ---: | ---: |
| 5% | 134 | 8 | 94.4% |
| 10% | 133 | 9 | 93.7% |
| 15% | 129 | 13 | 90.8% |
| 25% | 123 | 19 | 86.6% |
| 50% | 115 | 27 | 81.0% |

Lowering the threshold from 25% to 5% recovered a detection in 11 additional frames. **Coverage** counts any frame with at least one person box. A partial box or a box around another person still counts. Measuring localization accuracy would require labeled frames.

The dips coincide with rapid changes in body orientation. This clip alone can't separate the effects of rotation, motion blur, and body position.

## Run the baseline

The [baseline notebook](01_yolo26n_baseline.ipynb) includes the saved plots and example frames. To try it on your own footage, use a short clip. The notebook holds all decoded frames and several sets of predictions in memory.

From the repository root, set up Python 3.12 on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab ipympl torch torchvision torchinfo ultralytics opencv-python matplotlib numpy
jupyter lab 01_yolo26n_baseline.ipynb
```

1. Set `video_path` to your video. The original `triple_back_rings.mp4` and model weights are excluded from Git.
2. Run the cells in order. Ultralytics downloads `yolo26n.pt` on first use if the file is missing. The notebook uses Apple MPS when available and otherwise runs on CPU.
3. Review the threshold comparison in section 3, the confidence plot in section 4, and the missed frames in section 5.
4. Run section 6 to write `annotated_video.mp4`. It uses a separate **1% threshold** and plays at **one-tenth speed**. The red box and score show the first detection. Frames without detections remain in the video.

The export uses OpenCV's `avc1` encoder. If the output is empty, check `writer.isOpened()` immediately after creating the writer. H.264 encoding support varies by OpenCV build.

## Next experiment

Can a second inference pass on a rotated image recover missed detections? I plan to rotate frames with no detections by 90°, map any boxes back to the original image, and inspect whether they cover the gymnast. I'll compare the number of recovered frames and the extra processing time against the baseline.

Longer term, I want to use these detections to estimate the gymnast's position and velocity throughout a routine.
