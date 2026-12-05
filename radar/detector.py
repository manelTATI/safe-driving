"""YOLOv8 : véhicules suivis par ByteTrack, plaques cherchées dans chaque véhicule."""
from ultralytics import YOLO

VEHICLES = [2, 3, 5, 7]   # COCO : voiture, moto, bus, camion


class Detector:
    def __init__(self, vehicle_weights, plate_weights):
        self.vehicles = YOLO(vehicle_weights)
        self.plates = YOLO(plate_weights)

    def __call__(self, frame):
        """Retourne [(track_id, boîte_véhicule, boîte_plaque ou None)]."""
        r = self.vehicles.track(frame, persist=True, tracker="bytetrack.yaml",
                                classes=VEHICLES, verbose=False)[0]
        if r.boxes.id is None:
            return []
        out = []
        for box, tid in zip(r.boxes.xyxy.int().tolist(), r.boxes.id.int().tolist()):
            x1, y1, x2, y2 = box
            p = self.plates(frame[y1:y2, x1:x2], verbose=False)[0].boxes
            plate = None
            if len(p):
                a, b, c, d = p.xyxy[p.conf.argmax()].int().tolist()
                plate = [a + x1, b + y1, c + x1, d + y1]
            out.append((tid, box, plate))
        return out
