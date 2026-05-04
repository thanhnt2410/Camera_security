import numpy as np

CONFIG = {
    "cam2_url": "rtsp://admin:NBXAZQ@192.168.2.14:554/H.264", #cam detect khuon mat
    "cam1_url": "rtsp://admin:XRXPCW@192.168.2.13:554/H.264", #cam phat hien xam nhap
    "yolo_model": "yolov8n.pt",
    "yolo_conf": 0.7,
    "face_threshold": 0.5,
    "mongo_uri": "mongodb+srv://nguyentuandatntd2k2:Datnguyen37@shop.l7tkp.mongodb.net/",
    "mongo_db": "camera",
    "mongo_collection": "attendances",
    "frame_queue_size": 2,
    "reconnect_delay": 3,
    "device": "cuda",
    "insightface_ctx": 0,
}

DEFAULT_ROI = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]