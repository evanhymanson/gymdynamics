import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import random

def plot_bounding_boxes_yolo_rand(video, results, ax):

    frame_number = random.randint(0, len(results) - 1)
    frame = video[frame_number]
    frame = frame.cpu()
    boxes = results[frame_number].boxes.xyxy.tolist()
    scores = results[frame_number].boxes.conf.tolist()

    ax.imshow(frame.permute(1,2,0))

    for (x1, y1, x2, y2), conf in zip(boxes,scores):
        rect = Rectangle(
            (x1,y1),
            width=x2-x1,
            height=y2-y1,
            fill=False,
            edgecolor="red",
            linewidth=2
        )
        ax.add_patch(rect)

        ax.text(
            x1,y1-5,
            f"{conf:.2%}",
            fontsize=10,
            weight="bold",
            color="red"
        )
