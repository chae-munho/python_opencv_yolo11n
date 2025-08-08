'''
from ultralytics import YOLO
import cv2
model = YOLO("./best.pt")
results = model("./bulb (4).BMP")  # 이미지 파일 감지
results[0].show()             # 결과 시각화
'''
from ultralytics import YOLO
import cv2

# 모델 로드 및 감지
model = YOLO("./best.pt")
model.export(format="onnx")
results = model("./bulb (4).BMP")

# 감지 결과가 포함된 이미지 얻기
img = results[0].plot()  # 바운딩박스, 라벨 포함된 이미지 (numpy ndarray)

# 중심점 계산 및 파란 점 표시
boxes = results[0].boxes
for box in boxes:
    xyxy = box.xyxy[0].cpu().numpy()
    x1, y1, x2, y2 = map(int, xyxy)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    cv2.circle(img, (cx, cy), radius=5, color=(255, 0, 0), thickness=-1)  # 파란 점

# 이미지 리사이즈 (예: 800x600)
resized_img = cv2.resize(img, (800, 600))
cv2.imshow("Detected with Center", resized_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
