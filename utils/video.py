import cv2 as cv
import torch.nn as nn
from torch import Tensor
import torch 
from pathlib import Path 
import numpy as np
from torch.utils.data import DataLoader

def get_video_tensor(video_path: Path) -> torch.Tensor:

    # BGR
    cap = cv.VideoCapture(video_path)

    if not cap.isOpened():
        print("Cant open video")
        return torch.tensor([])
    
    frames = []
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # BGR to RGB
        frame = frame[:, :, [2, 1, 0]]

        frames.append(frame)

    cap.release()

    # Tensor 
    video = torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2)

    # T, C, H, W
    return video 


def video_data_loader(video: torch.Tensor):
    pass