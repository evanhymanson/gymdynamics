import cv2 as cv
import torch.nn as nn
from torch import Tensor
import torch 
from pathlib import Path 
import numpy as np
from torch.utils.data import DataLoader
from torchvision.transforms import v2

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
    loader = DataLoader(
        dataset=video,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    return loader

def compute_padding(h, w, stride):
    pad_h = (stride - (h % stride)) % stride
    pad_w = (stride - (w % stride)) % stride

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    return pad_left, pad_top, pad_right, pad_bottom

def process_batch(batch: torch.Tensor, stride: int, device: torch.device, pad_left, pad_top, pad_right, pad_bottom) -> torch.Tensor:
    shape = batch.shape

    H, W = shape[2], shape[3]

    pad_left, pad_top, pad_right, pad_bottom = compute_padding(H, W, stride)
        
    transform = v2.Compose([
        v2.ToDtype(torch.float32, scale=True), # normalizes image
        v2.Pad([pad_left, pad_top, pad_right, pad_bottom], fill=114/255), # left, top, right, bottom in num of pixels
    ])

    batch = transform(batch)
    batch = batch.to(device=device)
    return batch 