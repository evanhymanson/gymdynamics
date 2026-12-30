# Detections

- first yolo model YOLO 26n doesn't detect me as the main objects when I am actively doing gymnastics
- yolo model can't predict bounding boxes when orientation of my body changes in gymnastics

## Get Main Gymnast Bounding Boxes

1. Baseline the Yolo26n model
   - baseline can determine I am a person when actively doing gymnastics
   - returns no bounding boxes for me when the confidence intervl is set to high

2. Rotational inference
