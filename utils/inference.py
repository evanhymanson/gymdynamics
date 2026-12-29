from utils.video import process_batch
import torch 
import torch.nn as nn

def run_inference_yolo(model, loader: torch.utils.data.dataloader, device: str, conf: float = 0.25):
    results = []

    for i, batch in enumerate(loader):

        print("--------------------------------------")
        print(f"Processing batch : {i+1} of {len(loader)}")
        # Reshape and move to mps 
        stride = stride = int(model.model.stride.max())
        batch = process_batch(batch=batch, stride=stride, device=device)

        with torch.inference_mode():
            res = model(
                batch,
                device=device,
                classes=[0],
                conf=conf,
                verbose=False
            )

        results.extend(res)

    return results