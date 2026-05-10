from ultralytics import YOLO


class VisualAgent:

    def __init__(self):
        self.detector = YOLO('yolov8n.pt')

    def detect(self, image_path):

        results = self.detector(image_path)

        detections = []

        for r in results:
            for box in r.boxes:
                detections.append({
                    'class': int(box.cls[0]),
                    'confidence': float(box.conf[0]),
                    'bbox': box.xyxy[0].tolist()
                })

        return detections
