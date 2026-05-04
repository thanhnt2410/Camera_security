import cv2

# Mở camera (0 = camera mặc định)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Không mở được camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Không nhận được frame")
        break

    cv2.imshow("Camera", frame)

    # Nhấn 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()