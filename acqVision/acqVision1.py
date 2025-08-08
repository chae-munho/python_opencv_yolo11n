from ultralytics import YOLO
'''
if __name__ == "__main__":
    model = YOLO("yolo11n.pt")  # yolo 모델 객체 생성. yolo11n.pt는 yolo 모델의 사전 학습된 가중치 파일을 의미하며 해당 파일을 기반으로 새로운 학습을 시작

    #train the model
    train_results = model.train(  # yolo11모델에거 train  메서드를 호출하여 모델 학습을 시작. 학습 결과가(성능 지표 및 기록)가 train_results 변수에 저장
        #data="C:/Users/munho/STUDY_YOLO11/workspace/yolo/acq3/dataset.yaml",   # data 매개변수는 학습 데이터셋의 경로를 지정. 여기서 dataset.yaml 파일은 데이터셋 구성 정보를 포함하며, 학습 이미지 경로, 검증 이미지 경로, 클래스 이름 정의, 클래스 개수의 내용이 포함됨
        data = "C:/Users/munho/STUDY_YOLO11_2/workspace/acqVision/acq3/dataset.yaml",
        epochs=100,  # 학습횟수
        imgsz=640,   # 입력 이미지의 크기를 설명. 여기서는 이미지 크기를 640x640으로 조정하여 모델에 입력
        device=0     # 모델 학습에 사용할 장치를 지정. device=0은 첫번째 gpu를 사용. GPU가 없으면 CPU가 기본적으로 사용됨.
    )
'''

'''
#tkinter와 pillow 라이브러리를 가져와 GUI를 생성하고 이미지를 Tkinter에서 사용할 수 있도록 변환
import tkinter as tk
from tkinter import PhotoImage
from PIL import Image, ImageTk
# ultralytics 라이브러리의 yolo클래스 가져오기 yolo 모델을 사용하기 위한 라이브러리
from ultralytics import YOLO

# yolo 객체를 생성하며 미리 학습된 모델을 로드(best.pt) 해당 모델은 객체 탐지에 사용
model = YOLO("./runs/detect/train2/weights/best.pt")

# 이미지를 처리하고 결과를 GUI에 표시하는 함수를 정의
def show_images_in_grid():
    #tkinter 메인 창을 생성하고 창의 제목을 설정
    root = tk.Tk()
    root.title("YOLO11 Results - 2x5 Grid")

    #이미지와 텍스트를 배치할 프레임 루트를 설정하고 여유 공간 padx, pady를 설정
    frame = tk.Frame(root)
    frame.grid(row=0, column=0, padx=10, pady=10)

    # 이미지 경로 3k.jpg ~ 12k.jpg까지 10개의 이미지가 사용
    image_paths = [f"./test_images4/{i}k.jpg" for i in range(3, 13)]
    # 그리드에 배치할 초기 행과 열을 설정 (00, 01, 10, 11)
    row, col = 0, 0
    # 이미지 경로 리스트를 반복하여 각 이미지에 대한 작업 수행
    for image_path in image_paths:

        # yolo 모델로 이미지를 처리하여 탐지 결과를 얻음
        results = model(image_path)
        #yolo가 처리한 이미지를 Numpy 배열로 반환
        img = results[0].plot()

        # tkinter에서 표시할 수 있도록 이미지를 PIL 객체로 변환
        pil_img = Image.fromarray(img)
        # PIL 객체로 변환된 객체 크기를 300 300으로 설정
        pil_img = pil_img.resize((300, 300))

        # PIL 이미지를 Tkinter용 이미지 객체로 변환
        tk_img = ImageTk.PhotoImage(pil_img)

        # tkinter  label을 생성하고 이미지 객체를 표시하며 그리드 레이아웃에 배치
        label = tk.Label(frame, image=tk_img)
        label.grid(row=row, column=col, padx=5, pady=5)

        # Tkinter가 이미지를 참조하도록 하여 가비지 컬렉션으로 제거되지 않도록 한다.
        label.image = tk_img

        # yolo 탐지 결과에서 클래스 이름정보 가져오기 (PL, DownLight, LongPL)
        detected_classes = results[0].names
        # yolo 탐지 결과에서 경계 상자 정보 가져오기 (관심영역 좌표 정보)
        detections = results[0].boxes

        # 탐지 신뢰도 텍스트 빈문자열로 초기화
        detection_text = ""
        # yolo 탐지 결과인 detections 리스트를 순회  len(detections)는 탐지된 객체의 개수를 반환
        for i in range(len(detections)):
            # detections[i].cls는 탐지된 객체의 클래스 ID를 포함하는 텐서를 반환. [0]은 해당 텐서의 첫번째 값을 가져옴. 이는 클래스 ID를 나타냄. .item()은 pythorch 텐서를 python의 정수로 변환
            # 최종적으로 detected_classes[detections[i].cls[0].item()]은 해당 클래스 ID에 매핑된 클래스 이름을 반환
            class_name = detected_classes[detections[i].cls[0].item()]
            #detections[i].conf는 탐지된 객체의 신뢰도를 포함하는 텐서를 반환. [0]은 신뢰도의 첫번째 값을 가져옴 .item()은 pytorch 텐서를 python의 부동소수점 값으로 변환 최종적으로 confidence는 탐지된 객체의 신뢰도를 소수점 형태로 반환
            confidence = detections[i].conf[0].item()
            # 클래스 이름과 신뢰도를 무자열로 포맷하여 detection_test 변수에 추가
            detection_text += f"{class_name}: {confidence:.2f}\n"
        # Text 위젯 생성. frame은 Text 위젯이 추가될 부모 요소  텍스트 박스의 높이는 5, 너비 박스는 20으로 설정
        text_box = tk.Text(frame, height=5, width=20)
        text_box.grid(row=row+1, column=col, padx=5, pady=5)
        text_box.insert(tk.END, detection_text)
        # 텍스트 박스를 읽기 전용으로
        text_box.config(state=tk.DISABLED)

        # 열 위치를 하나 증가시킴
        col += 1
        # 열이 5가 되면 다음 행으로 이동
        if col == 5:
            # 현재 열 위치가 5이면 열을 초기화하고 다음 행으로 이동
            col = 0
            # 텍스트 박스가 이미지 아래에 배치되므로 두 행을 건너뛰어 다음 이미지와 텍스트 박스를 배치할 공간을 확보
            row += 2

    root.mainloop()

show_images_in_grid()
'''


import tkinter as tk
from PIL import Image, ImageTk
from ultralytics import YOLO
import cv2
import numpy as np

# yolo 객체를 생성하며 미리 학습된 모델을 로드(best.pt) 해당 모델은 객체 탐지에 사용
model = YOLO("./runs/detect/train2/weights/best.pt")

# 이미지를 처리하고 결과를 GUI에 표시하는 함수를 정의
def show_images_in_grid():
    #tkinter 메인 창을 생성하고 창의 제목을 설정
    root = tk.Tk()
    root.title("YOLO11 Results - 2x5 Grid")

    #이미지와 텍스트를 배치할 프레임 루트를 설정하고 여유 공간 padx, pady를 설정
    frame = tk.Frame(root)
    frame.grid(row=0, column=0, padx=10, pady=10)

    # 이미지 경로 3k.jpg ~ 12k.jpg까지 10개의 이미지가 사용
    image_paths = [f"./test_images4/{i}k.jpg" for i in range(3, 13)]
    # 그리드에 배치할 초기 행과 열을 설정 (00, 01, 10, 11)
    row, col = 0, 0
    # 이미지 경로 리스트를 반복하여 각 이미지에 대한 작업 수행
    for image_path in image_paths:

        # yolo 모델로 이미지를 처리하여 탐지 결과를 얻음
        results = model(image_path)
        # yolo가 처리한 이미지를 Numpy 배열로 반환
        img = results[0].plot()

        # 탐지 결과에서 중심좌표를 표시하기 위해 OpenCV로 이미지를 수정
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # Convert RGB to BGR for OpenCV

        # yolo 탐지 결과에서 경계 상자 정보 가져오기 (관심영역 좌표 정보)
        detections = results[0].boxes

        for detection in detections:
            # Extract bounding box coordinates
            x_min, y_min, x_max, y_max = map(int, detection.xyxy[0])

            # Calculate the center coordinates
            center_x = int((x_min + x_max) / 2)
            center_y = int((y_min + y_max) / 2)

            # Draw a blue dot at the center with increased size
            cv2.circle(img, (center_x, center_y), radius=20, color=(255, 0, 0), thickness=-1)

            # Add coordinate text above the center point
            coord_text = f"({center_x}, {center_y})"
            cv2.putText(img, coord_text, (center_x - 30, center_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Convert BGR back to RGB for PIL compatibility
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # tkinter에서 표시할 수 있도록 이미지를 PIL 객체로 변환
        pil_img = Image.fromarray(img)
        # PIL 객체로 변환된 객체 크기를 300 300으로 설정
        pil_img = pil_img.resize((300, 300))

        # PIL 이미지를 Tkinter용 이미지 객체로 변환
        tk_img = ImageTk.PhotoImage(pil_img)

        # tkinter  label을 생성하고 이미지 객체를 표시하며 그리드 레이아웃에 배치
        label = tk.Label(frame, image=tk_img)
        label.grid(row=row, column=col, padx=5, pady=5)

        # Tkinter가 이미지를 참조하도록 하여 가비지 컬렉션으로 제거되지 않도록 한다.
        label.image = tk_img

        # yolo 탐지 결과에서 클래스 이름정보 가져오기 (PL, DownLight, LongPL)
        detected_classes = results[0].names

        # 탐지 신뢰도 텍스트 빈문자열로 초기화
        detection_text = ""
        # yolo 탐지 결과인 detections 리스트를 순회  len(detections)는 탐지된 객체의 개수를 반환
        for i in range(len(detections)):
            # detections[i].cls는 탐지된 객체의 클래스 ID를 포함하는 텐서를 반환. [0]은 해당 텐서의 첫번째 값을 가져옴. 이는 클래스 ID를 나타냄. .item()은 pythorch 텐서를 python의 정수로 변환
            # 최종적으로 detected_classes[detections[i].cls[0].item()]은 해당 클래스 ID에 매핑된 클래스 이름을 반환
            class_name = detected_classes[detections[i].cls[0].item()]
            # detections[i].conf는 탐지된 객체의 신뢰도를 포함하는 텐서를 반환. [0]은 신뢰도의 첫번째 값을 가져옴 .item()은 pytorch 텐서를 python의 부동소수점 값으로 변환 최종적으로 confidence는 탐지된 객체의 신뢰도를 소수점 형태로 반환
            confidence = detections[i].conf[0].item()
            # 클래스 이름과 신뢰도를 무자열로 포맷하여 detection_test 변수에 추가
            detection_text += f"{class_name}: {confidence:.2f}\n"
        # Text 위젯 생성. frame은 Text 위젯이 추가될 부모 요소  텍스트 박스의 높이는 5, 너비 박스는 20으로 설정
        text_box = tk.Text(frame, height=5, width=20)
        text_box.grid(row=row+1, column=col, padx=5, pady=5)
        text_box.insert(tk.END, detection_text)
        # 텍스트 박스를 읽기 전용으로
        text_box.config(state=tk.DISABLED)

        # 열 위치를 하나 증가시킴
        col += 1
        # 열이 5가 되면 다음 행으로 이동
        if col == 5:
            # 현재 열 위치가 5이면 열을 초기화하고 다음 행으로 이동
            col = 0
            # 텍스트 박스가 이미지 아래에 배치되므로 두 행을 건너뛰어 다음 이미지와 텍스트 박스를 배치할 공간을 확보
            row += 2

    root.mainloop()

show_images_in_grid()
