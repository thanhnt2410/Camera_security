# # -*- coding: utf-8 -*-
# #sudo systemctl start mongod

# import cv2
# import os
# import numpy as np
# import uuid
# from datetime import datetime
# from typing import Optional, List, Dict
# from pymongo.errors import OperationFailure
# from config import CONFIG

# try:
#     from pymongo import MongoClient, IndexModel, ASCENDING
#     import pymongo
# except ImportError:
#     raise SystemExit("ERROR: pymongo not installed. Run: pip install pymongo")

# try:
#     import insightface
#     from insightface.app import FaceAnalysis
# except ImportError:
#     raise SystemExit("ERROR: insightface not installed.")
# # InsightFace model (GPU)
# INSIGHTFACE_CTX = 0     # GPU device index


# # ─────────────────────────────────────────────────────────────────────────────
# # DATABASE MANAGER
# # ─────────────────────────────────────────────────────────────────────────────
# class FaceDatabase:
#     def __init__(self, mongo_uri: str = None):
#         mongo_uri = mongo_uri or CONFIG["mongo_uri"]

#         self.client = MongoClient(mongo_uri)
#         self.db = self.client[CONFIG["mongo_db"]]
#         self.collection = self.db[CONFIG["mongo_collection"]]

#         self._setup_indexes()

#         print(
#             f"[DB] Connected to MongoDB: "
#             f"{CONFIG['mongo_db']}.{CONFIG['mongo_collection']}"
#         )

#     def _setup_indexes(self):
#         """Create indexes một cách an toàn (không bị lỗi Index already exists)."""
#         try:
#             self.collection.create_index(
#                 [("user_id", ASCENDING)],
#                 unique=True,
#                 name="user_id_unique"
#             )
#             print("[DB] ✅ Đã tạo unique index trên user_id")
#         except OperationFailure as e:
#             if e.code == 85:   # IndexOptionsConflict
#                 print("[DB] Index user_id đã tồn tại (bỏ qua)")
#             else:
#                 raise

#         try:
#             self.collection.create_index(
#                 [("name", ASCENDING)],
#                 name="name_index"
#             )
#             print("[DB] ✅ Đã tạo index trên name")
#         except OperationFailure as e:
#             if e.code == 85:
#                 print("[DB] Index name đã tồn tại (bỏ qua)")
#             else:
#                 raise

#         print("[DB] ✅ Indexes đã được kiểm tra và sẵn sàng")

#     def enroll_face(
#         self,
#         name: str,
#         embedding: np.ndarray,
#         user_id: Optional[str] = None,
#         metadata: Optional[Dict] = None
#     ) -> str:
#         """
#         Insert or update a face embedding in the database.
#         Returns the user_id.
#         """
#         uid = user_id or str(uuid.uuid4())
#         doc = {
#             "user_id": uid,
#             "name": name,
#             "embedding": embedding.tolist(),    # Store as Python list
#             "created_at": datetime.utcnow(),
#             "updated_at": datetime.utcnow(),
#         }
#         if metadata:
#             doc["metadata"] = metadata

#         # Upsert by user_id
#         self.collection.update_one(
#             {"user_id": uid},
#             {"$set": doc},
#             upsert=True
#         )
#         print(f"[DB] Enrolled: {name} (ID: {uid})")
#         return uid

#     def delete_user(self, user_id: str) -> bool:
#         """Remove a user from the database."""
#         result = self.collection.delete_one({"user_id": user_id})
#         if result.deleted_count > 0:
#             print(f"[DB] Deleted user: {user_id}")
#             return True
#         print(f"[DB] User not found: {user_id}")
#         return False

#     def list_users(self) -> List[Dict]:
#         """Return all users (without embeddings for readability)."""
#         return list(self.collection.find({}, {"embedding": 0}))

#     def get_all_embeddings(self) -> List[Dict]:
#         """Return all users with their embeddings (for matching)."""
#         return list(self.collection.find({}, {"_id": 0}))

#     def count(self) -> int:
#         return self.collection.count_documents({})

#     def drop_collection(self):
#         """WARNING: Deletes all face data."""
#         self.collection.drop()
#         print("[DB] Collection dropped!")

#     def close(self):
#         self.client.close()


# # ─────────────────────────────────────────────────────────────────────────────
# # FACE EXTRACTOR
# # ─────────────────────────────────────────────────────────────────────────────
# class FaceExtractor:
#     def __init__(self, ctx_id: int = INSIGHTFACE_CTX):
#         self.app = FaceAnalysis(
#             name="buffalo_l",
#             providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
#         )
#         self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
#         print(f"[FaceExtractor] InsightFace loaded on GPU {ctx_id}")

#     def extract_from_image(self, image_path: str) -> Optional[np.ndarray]:
#         """
#         Extract ArcFace embedding from an image file.
#         Returns embedding if exactly one face found, else None.
#         """
#         img = cv2.imread(image_path)
#         if img is None:
#             print(f"[ERROR] Cannot read image: {image_path}")
#             return None

#         faces = self.app.get(img)

#         if len(faces) == 0:
#             print(f"[WARN] No face detected in: {image_path}")
#             return None
#         if len(faces) > 1:
#             print(f"[WARN] Multiple faces ({len(faces)}) in: {image_path}. Using largest.")
#             # Pick face with largest bounding box area
#             faces = sorted(faces, key=lambda f: (
#                 (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
#             ), reverse=True)

#         return faces[0].embedding

#     def extract_from_webcam(
#         self, 
#         name: str = "unknown", 
#         cam_index: int = 0, 
#         num_samples: int = 5,
#         save_dir: str = "enrolled_faces"
#     ) -> Optional[np.ndarray]:
#         """
#         HIỂN THỊ CAMERA LIVE LIÊN TỤC
#         Mỗi lần chụp 1 ảnh phải bấm SPACE 1 lần (5 lần tổng cộng)
#         """
#         cap = cv2.VideoCapture(cam_index)
#         if not cap.isOpened():
#             print(f"[ERROR] Không mở được webcam {cam_index}")
#             return None

#         # Tạo thư mục lưu ảnh
#         safe_name = name.replace(" ", "_").replace("/", "_").replace("\\", "_")
#         save_path = os.path.join(save_dir, safe_name)
#         os.makedirs(save_path, exist_ok=True)

#         embeddings = []
#         captured_count = 0

#         print(f"\n[Webcam] Đang enroll: {name}")
#         print(f"   Camera LIVE - Bấm SPACE mỗi lần để chụp 1 ảnh")
#         print(f"   Cần chụp {num_samples} ảnh → Bấm SPACE {num_samples} lần")
#         print(f"   Nhấn Q để thoát\n")

#         while captured_count < num_samples:
#             ret, frame = cap.read()
#             if not ret:
#                 print("[ERROR] Không đọc được frame từ camera")
#                 break

#             display = frame.copy()
#             faces = self.app.get(frame)

#             # Vẽ khung mặt và thông tin
#             for face in faces:
#                 bbox = face.bbox.astype(int)
#                 cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
#                 cv2.putText(display, f"det:{face.det_score:.2f}", (bbox[0], bbox[1]-10),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

#             # Hiển thị hướng dẫn live
#             cv2.putText(display, 
#                         f"Da CHUP: {captured_count}/{num_samples}  |  SPACE = Chup anh |  Q = Thoat",
#                         (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)

#             if faces:
#                 cv2.putText(display, "✅ Mat da duoc detect, co the bam Q", 
#                             (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
#             else:
#                 cv2.putText(display, "❌ Chua thay mat, hay chinh lai", 
#                             (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

#             cv2.imshow("Face Enrollment - Webcam (LIVE)", display)

#             key = cv2.waitKey(1) & 0xFF

#             if key == ord(' '):                     # ← Bấm SPACE mỗi lần chụp 1 ảnh
#                 if len(faces) == 0:
#                     print("   [WARN] Chưa detect được mặt, bỏ qua...")
#                     continue

#                 # Chọn face rõ nhất nếu có nhiều mặt
#                 if len(faces) > 1:
#                     faces = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)

#                 emb = faces[0].embedding
#                 embeddings.append(emb)
#                 captured_count += 1

#                 # Lưu ảnh gốc
#                 timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#                 filename = f"{safe_name}_{captured_count:02d}_{timestamp}.jpg"
#                 img_path = os.path.join(save_path, filename)
#                 cv2.imwrite(img_path, frame)

#                 print(f"   [OK] Chụp ảnh {captured_count}/{num_samples} → {img_path}")

#                 # Flash hiệu ứng + thông báo
#                 flash = frame.copy()
#                 cv2.putText(flash, f"Chup {captured_count}/{num_samples}", (50, 120),
#                             cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 5)
#                 cv2.imshow("Face Enrollment - Webcam (LIVE)", flash)
#                 cv2.waitKey(400)   # flash 0.4 giây

#             elif key == ord('q'):
#                 print("[Webcam] Đã thoát bởi người dùng")
#                 break

#         cap.release()
#         cv2.destroyAllWindows()

#         if len(embeddings) == 0:
#             print("[ERROR] Không chụp được ảnh nào!")
#             return None

#         # Trung bình embedding + normalize
#         avg_embedding = np.mean(embeddings, axis=0)
#         avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

#         print(f"[Webcam] ✓ Hoàn thành! Đã chụp {len(embeddings)}/{num_samples} ảnh.")
#         return avg_embedding

# # ─────────────────────────────────────────────────────────────────────────────
# # SETUP SCRIPT (creates DB structure and optionally seeds test data)
# # ─────────────────────────────────────────────────────────────────────────────
# def setup_database():
#     """Initialize MongoDB database and create indexes."""
#     print("=" * 60)
#     print("  Security System - MongoDB Setup")
#     print("=" * 60)

#     db = FaceDatabase(CONFIG["mongo_uri"])

#     print(f"\n[DB] Database: {CONFIG['mongo_db']}")
#     print(f"[DB] Collection: {CONFIG['mongo_collection']}")
#     print(f"[DB] Current users: {db.count()}")

#     # Print schema documentation
#     print("\n[DB] Schema:")
#     print("""
#   Collection: users
#   {
#     "user_id":    string (UUID, unique index),
#     "name":       string (display name),
#     "embedding":  list[float] (512-dim ArcFace vector),
#     "created_at": datetime,
#     "updated_at": datetime,
#     "metadata":   object (optional: department, access_level, etc.)
#   }
#     """)

#     print("[DB] Setup complete! ✓")
#     db.close()
#     return True


# def enroll_from_images(name: str, image_paths: List[str]):
#     """
#     Enroll a person using one or more images.
#     Averages embeddings from multiple images for robustness.
#     """
#     extractor = FaceExtractor()
#     db = FaceDatabase()

#     embeddings = []
#     for path in image_paths:
#         emb = extractor.extract_from_image(path)
#         if emb is not None:
#             embeddings.append(emb)

#     if not embeddings:
#         print(f"[ERROR] No valid faces found in provided images for {name}")
#         db.close()
#         return None

#     # Average and normalize
#     avg_emb = np.mean(embeddings, axis=0)
#     avg_emb = avg_emb / np.linalg.norm(avg_emb)

#     uid = db.enroll_face(name, avg_emb)
#     db.close()
#     return uid


# def enroll_from_webcam(name: str, cam_index: int = 0):
#     """Enroll khuôn mặt từ webcam (chụp 5 ảnh + lưu DB)"""
#     extractor = FaceExtractor()
#     db = FaceDatabase()

#     print(f"\n[Enrollment] Đang enroll: {name}")
#     embedding = extractor.extract_from_webcam(
#         name=name, 
#         cam_index=cam_index, 
#         num_samples=5
#     )

#     if embedding is None:
#         print("[ERROR] Enrollment thất bại")
#         db.close()
#         return None

#     uid = db.enroll_face(name, embedding)
#     db.close()

#     print(f"\n[Enrollment] ✓ THÀNH CÔNG!")
#     print(f"   Tên     : {name}")
#     print(f"   UserID  : {uid}")
#     print(f"   Ảnh đã lưu: enrolled_faces/{name.replace(' ', '_')}/")
#     return uid


# def list_enrolled_users():
#     """Print all enrolled users."""
#     db = FaceDatabase()
#     users = db.list_users()
#     print(f"\n{'─'*50}")
#     print(f"  Enrolled Users ({len(users)} total)")
#     print(f"{'─'*50}")
#     for u in users:
#         print(f"  • {u.get('name', 'N/A'):<20} ID: {u.get('user_id', 'N/A')[:8]}...")
#     print(f"{'─'*50}\n")
#     db.close()


# def delete_user(user_id: str):
#     """Delete a user by their ID."""
#     db = FaceDatabase()
#     db.delete_user(user_id)
#     db.close()


# # ─────────────────────────────────────────────────────────────────────────────
# # INTERACTIVE MODE (chạy đơn giản: python db_manager.py)
# # ─────────────────────────────────────────────────────────────────────────────
# def interactive_enroll():
#     """Chế độ chạy đơn giản: chỉ cần gõ python db_manager.py"""
#     print("=" * 60)
#     print("   📸  HỆ THỐNG NHẬN DIỆN KHUÔN MẶT")
#     print("   Chụp 5 ảnh từ webcam và lưu vào MongoDB")
#     print("=" * 60)

#     name = input("\n👉 Nhập tên người dùng (ví dụ: Nguyễn Văn A): ").strip()

#     if not name:
#         print("❌ Tên không được để trống!")
#         return

#     # Gọi hàm enroll đã sửa ở lần trước
#     enroll_from_webcam(name=name, cam_index=0)


# # ─────────────────────────────────────────────────────────────────────────────
# # CLI INTERFACE (giữ lại để dùng nâng cao)
# # ─────────────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     import argparse

#     parser = argparse.ArgumentParser(
#         description="Security System - MongoDB Face Database Manager"
#     )
#     subparsers = parser.add_subparsers(dest="command", help="Commands")

#     # Các lệnh cũ vẫn giữ nguyên
#     subparsers.add_parser("setup", help="Khởi tạo database")
#     ep = subparsers.add_parser("enroll-image", help="Enroll từ file ảnh")
#     ep.add_argument("--name", required=True)
#     ep.add_argument("--images", nargs="+", required=True)

#     wp = subparsers.add_parser("enroll-webcam", help="Enroll từ webcam (có tham số)")
#     wp.add_argument("--name", required=True)
#     wp.add_argument("--cam", type=int, default=0)

#     subparsers.add_parser("list", help="Danh sách người đã enroll")
#     dp = subparsers.add_parser("delete", help="Xóa người dùng")
#     dp.add_argument("--id", required=True)

#     args = parser.parse_args()

#     # ==================== CHẾ ĐỘ MỚI - INTERACTIVE ====================
#     if args.command is None:
#         interactive_enroll()          # ← Đây là chế độ mặc định khi chạy python db_manager.py

#     elif args.command == "setup":
#         setup_database()

#     elif args.command == "enroll-image":
#         uid = enroll_from_images(args.name, args.images)
#         if uid:
#             print(f"✓ Enrolled {args.name} với ID: {uid}")

#     elif args.command == "enroll-webcam":
#         uid = enroll_from_webcam(args.name, cam_index=args.cam)

#     elif args.command == "list":
#         list_enrolled_users()

#     elif args.command == "delete":
#         delete_user(args.id)

#     else:
#         parser.print_help()

# -*- coding: utf-8 -*-
#sudo systemctl start mongod

import cv2
import os
import numpy as np
import uuid
from datetime import datetime
from typing import Optional, List, Dict
from pymongo.errors import OperationFailure
from config import CONFIG

try:
    from pymongo import MongoClient, IndexModel, ASCENDING
    import pymongo
except ImportError:
    raise SystemExit("ERROR: pymongo not installed. Run: pip install pymongo")

try:
    import insightface
    from insightface.app import FaceAnalysis
except ImportError:
    raise SystemExit("ERROR: insightface not installed.")
# InsightFace model (GPU)
INSIGHTFACE_CTX = 0     # GPU device index


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE MANAGER
# ─────────────────────────────────────────────────────────────────────────────
class FaceDatabase:
    def __init__(self, mongo_uri: str = None):
        mongo_uri = mongo_uri or CONFIG["mongo_uri"]

        self.client = MongoClient(mongo_uri)
        self.db = self.client[CONFIG["mongo_db"]]
        self.collection = self.db[CONFIG["mongo_collection"]]

        self._setup_indexes()

        print(
            f"[DB] Connected to MongoDB: "
            f"{CONFIG['mongo_db']}.{CONFIG['mongo_collection']}"
        )

    def _setup_indexes(self):
        """Create indexes một cách an toàn (không bị lỗi Index already exists)."""
        try:
            self.collection.create_index(
                [("user_id", ASCENDING)],
                unique=True,
                name="user_id_unique"
            )
            print("[DB] ✅ Đã tạo unique index trên user_id")
        except OperationFailure as e:
            if e.code == 85:   # IndexOptionsConflict
                print("[DB] Index user_id đã tồn tại (bỏ qua)")
            else:
                raise

        try:
            self.collection.create_index(
                [("name", ASCENDING)],
                name="name_index"
            )
            print("[DB] ✅ Đã tạo index trên name")
        except OperationFailure as e:
            if e.code == 85:
                print("[DB] Index name đã tồn tại (bỏ qua)")
            else:
                raise

        print("[DB] ✅ Indexes đã được kiểm tra và sẵn sàng")

    def enroll_face(
        self,
        name: str,
        embedding: np.ndarray,
        user_id: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Insert or update a face embedding in the database.
        Returns the user_id.
        """
        uid = user_id or str(uuid.uuid4())
        doc = {
            "user_id": uid,
            "name": name,
            "embedding": embedding.tolist(),    # Store as Python list
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow(),
        }
        if metadata:
            doc["metadata"] = metadata

        # Upsert by user_id
        self.collection.update_one(
            {"user_id": uid},
            {"$set": doc},
            upsert=True
        )
        print(f"[DB] Enrolled: {name} (ID: {uid})")
        return uid

    def delete_user(self, user_id: str) -> bool:
        """Remove a user from the database."""
        result = self.collection.delete_one({"user_id": user_id})
        if result.deleted_count > 0:
            print(f"[DB] Deleted user: {user_id}")
            return True
        print(f"[DB] User not found: {user_id}")
        return False

    def list_users(self) -> List[Dict]:
        """Return all users (without embeddings for readability)."""
        return list(self.collection.find({}, {"embedding": 0}))

    def get_all_embeddings(self) -> List[Dict]:
        """Return all users with their embeddings (for matching)."""
        return list(self.collection.find({}, {"_id": 0}))

    def count(self) -> int:
        return self.collection.count_documents({})

    def drop_collection(self):
        """WARNING: Deletes all face data."""
        self.collection.drop()
        print("[DB] Collection dropped!")

    def close(self):
        self.client.close()


# ─────────────────────────────────────────────────────────────────────────────
# FACE EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────
class FaceExtractor:
    def __init__(self, ctx_id: int = INSIGHTFACE_CTX):
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        print(f"[FaceExtractor] InsightFace loaded on GPU {ctx_id}")

    def extract_from_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Extract ArcFace embedding from an image file.
        Returns embedding if exactly one face found, else None.
        """
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] Cannot read image: {image_path}")
            return None

        faces = self.app.get(img)

        if len(faces) == 0:
            print(f"[WARN] No face detected in: {image_path}")
            return None
        if len(faces) > 1:
            print(f"[WARN] Multiple faces ({len(faces)}) in: {image_path}. Using largest.")
            faces = sorted(faces, key=lambda f: (
                (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
            ), reverse=True)

        return faces[0].embedding

    def extract_from_frame(self, frame: np.ndarray):
        """
        Trích embedding từ 1 numpy frame (BGR).
        Trả về (embedding, faces) – faces để vẽ bbox bên ngoài.
        embedding = None nếu không tìm thấy mặt.
        """
        faces = self.app.get(frame)
        if not faces:
            return None, []

        # Lấy mặt lớn nhất nếu có nhiều mặt
        faces_sorted = sorted(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True
        )
        return faces_sorted[0].embedding, faces_sorted

    def extract_from_webcam(
        self,
        name: str = "unknown",
        cam_index: int = 0,
        num_samples: int = 5,
        save_dir: str = "enrolled_faces"
    ) -> Optional[np.ndarray]:
        """
        HIỂN THỊ CAMERA LIVE LIÊN TỤC (chế độ CLI – dùng cv2.imshow).
        Mỗi lần chụp 1 ảnh phải bấm SPACE 1 lần (5 lần tổng cộng).
        """
        cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            print(f"[ERROR] Không mở được webcam {cam_index}")
            return None

        safe_name = name.replace(" ", "_").replace("/", "_").replace("\\", "_")
        save_path = os.path.join(save_dir, safe_name)
        os.makedirs(save_path, exist_ok=True)

        embeddings = []
        captured_count = 0

        print(f"\n[Webcam] Đang enroll: {name}")
        print(f"   Camera LIVE - Bấm SPACE mỗi lần để chụp 1 ảnh")
        print(f"   Cần chụp {num_samples} ảnh → Bấm SPACE {num_samples} lần")
        print(f"   Nhấn Q để thoát\n")

        while captured_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Không đọc được frame từ camera")
                break

            display = frame.copy()
            faces = self.app.get(frame)

            for face in faces:
                bbox = face.bbox.astype(int)
                cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
                cv2.putText(display, f"det:{face.det_score:.2f}", (bbox[0], bbox[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(display,
                        f"Da CHUP: {captured_count}/{num_samples}  |  SPACE = Chup anh |  Q = Thoat",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)

            if faces:
                cv2.putText(display, "Mat da duoc detect, co the bam SPACE",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(display, "Chua thay mat, hay chinh lai",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("Face Enrollment - Webcam (LIVE)", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord(' '):
                if len(faces) == 0:
                    print("   [WARN] Chưa detect được mặt, bỏ qua...")
                    continue

                if len(faces) > 1:
                    faces = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)

                emb = faces[0].embedding
                embeddings.append(emb)
                captured_count += 1

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{safe_name}_{captured_count:02d}_{timestamp}.jpg"
                img_path = os.path.join(save_path, filename)
                cv2.imwrite(img_path, frame)

                print(f"   [OK] Chụp ảnh {captured_count}/{num_samples} → {img_path}")

                flash = frame.copy()
                cv2.putText(flash, f"Chup {captured_count}/{num_samples}", (50, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 5)
                cv2.imshow("Face Enrollment - Webcam (LIVE)", flash)
                cv2.waitKey(400)

            elif key == ord('q'):
                print("[Webcam] Đã thoát bởi người dùng")
                break

        cap.release()
        cv2.destroyAllWindows()

        if len(embeddings) == 0:
            print("[ERROR] Không chụp được ảnh nào!")
            return None

        avg_embedding = np.mean(embeddings, axis=0)
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

        print(f"[Webcam] ✓ Hoàn thành! Đã chụp {len(embeddings)}/{num_samples} ảnh.")
        return avg_embedding


# ─────────────────────────────────────────────────────────────────────────────
# ENROLL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def setup_database():
    """Initialize MongoDB database and create indexes."""
    print("=" * 60)
    print("  Security System - MongoDB Setup")
    print("=" * 60)

    db = FaceDatabase(CONFIG["mongo_uri"])

    print(f"\n[DB] Database: {CONFIG['mongo_db']}")
    print(f"[DB] Collection: {CONFIG['mongo_collection']}")
    print(f"[DB] Current users: {db.count()}")

    print("\n[DB] Schema:")
    print("""
  Collection: users
  {
    "user_id":    string (UUID, unique index),
    "name":       string (display name),
    "embedding":  list[float] (512-dim ArcFace vector),
    "created_at": datetime,
    "updated_at": datetime,
    "metadata":   object (optional: department, access_level, etc.)
  }
    """)

    print("[DB] Setup complete! ✓")
    db.close()
    return True


def enroll_from_images(name: str, image_paths: List[str]):
    """Enroll a person using one or more images."""
    extractor = FaceExtractor()
    db = FaceDatabase()

    embeddings = []
    for path in image_paths:
        emb = extractor.extract_from_image(path)
        if emb is not None:
            embeddings.append(emb)

    if not embeddings:
        print(f"[ERROR] No valid faces found in provided images for {name}")
        db.close()
        return None

    avg_emb = np.mean(embeddings, axis=0)
    avg_emb = avg_emb / np.linalg.norm(avg_emb)

    uid = db.enroll_face(name, avg_emb)
    db.close()
    return uid


def enroll_from_webcam(name: str, cam_index: int = 0):
    """Enroll khuôn mặt từ webcam CLI (mở cửa sổ cv2 riêng)."""
    extractor = FaceExtractor()
    db = FaceDatabase()

    print(f"\n[Enrollment] Đang enroll: {name}")
    embedding = extractor.extract_from_webcam(
        name=name,
        cam_index=cam_index,
        num_samples=5
    )

    if embedding is None:
        print("[ERROR] Enrollment thất bại")
        db.close()
        return None

    uid = db.enroll_face(name, embedding)
    db.close()

    print(f"\n[Enrollment] ✓ THÀNH CÔNG!")
    print(f"   Tên     : {name}")
    print(f"   UserID  : {uid}")
    print(f"   Ảnh đã lưu: enrolled_faces/{name.replace(' ', '_')}/")
    return uid


def enroll_from_embedding(name: str, embedding: np.ndarray) -> Optional[str]:
    """
    Lưu embedding đã được tính sẵn vào DB.
    Dùng bởi EnrollDialog trong PyQt5 (không cần mở cv2 window).
    Trả về user_id nếu thành công, None nếu thất bại.
    """
    try:
        db = FaceDatabase()
        uid = db.enroll_face(name, embedding)
        db.close()
        return uid
    except Exception as e:
        print(f"[ERROR] enroll_from_embedding: {e}")
        return None


def list_enrolled_users():
    """Print all enrolled users."""
    db = FaceDatabase()
    users = db.list_users()
    print(f"\n{'─'*50}")
    print(f"  Enrolled Users ({len(users)} total)")
    print(f"{'─'*50}")
    for u in users:
        print(f"  • {u.get('name', 'N/A'):<20} ID: {u.get('user_id', 'N/A')[:8]}...")
    print(f"{'─'*50}\n")
    db.close()


def delete_user(user_id: str):
    """Delete a user by their ID."""
    db = FaceDatabase()
    db.delete_user(user_id)
    db.close()


# ─────────────────────────────────────────────────────────────────────────────
# INTERACTIVE / CLI MODE
# ─────────────────────────────────────────────────────────────────────────────
def interactive_enroll():
    print("=" * 60)
    print("   📸  HỆ THỐNG NHẬN DIỆN KHUÔN MẶT")
    print("   Chụp 5 ảnh từ webcam và lưu vào MongoDB")
    print("=" * 60)

    name = input("\n👉 Nhập tên người dùng (ví dụ: Nguyễn Văn A): ").strip()

    if not name:
        print("❌ Tên không được để trống!")
        return

    enroll_from_webcam(name=name, cam_index=0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Security System - MongoDB Face Database Manager"
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    subparsers.add_parser("setup", help="Khởi tạo database")
    ep = subparsers.add_parser("enroll-image", help="Enroll từ file ảnh")
    ep.add_argument("--name", required=True)
    ep.add_argument("--images", nargs="+", required=True)

    wp = subparsers.add_parser("enroll-webcam", help="Enroll từ webcam (có tham số)")
    wp.add_argument("--name", required=True)
    wp.add_argument("--cam", type=int, default=0)

    subparsers.add_parser("list", help="Danh sách người đã enroll")
    dp = subparsers.add_parser("delete", help="Xóa người dùng")
    dp.add_argument("--id", required=True)

    args = parser.parse_args()

    if args.command is None:
        interactive_enroll()
    elif args.command == "setup":
        setup_database()
    elif args.command == "enroll-image":
        uid = enroll_from_images(args.name, args.images)
        if uid:
            print(f"✓ Enrolled {args.name} với ID: {uid}")
    elif args.command == "enroll-webcam":
        uid = enroll_from_webcam(args.name, cam_index=args.cam)
    elif args.command == "list":
        list_enrolled_users()
    elif args.command == "delete":
        delete_user(args.id)
    else:
        parser.print_help()