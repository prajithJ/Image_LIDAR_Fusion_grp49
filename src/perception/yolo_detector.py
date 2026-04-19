from ultralytics import YOLO

class YOLODetector:
    def __init__(self):
        self.model = YOLO("yolov8n.pt")

    def detect(self, image):
        results = self.model(image)

        proposals = []

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls = int(box.cls[0])
                label = self.model.names[cls]

                proposals.append({
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "label": label
                })

        return proposals
