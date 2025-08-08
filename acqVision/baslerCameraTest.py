
#바슬러 카메라 테스트
from pypylon import pylon  # pypylon의 pylon 모듈 임포트 이 모듈은 Basler 카메라와 연결하고 제어하는 데 필요한 주요 기능을 제공
from pypylon import genicam # basler 카메라를 제어하는데 필요한 pyplon 라이브러리와 관련된 모듈. 카메라 연결, 및 데이터 캡쳐
import numpy as np
from PIL import Image # PIL(Python Imaimg Library) : Image 클래스를 임포트. Image 클래스는 이미지를 열거나 저장하는 등의 작업을 수행하는 데 사용. 이 코드에서는 Numpy 배열을 이미지로 변환하여 보여주는 데 사용ㅅ
# 바슬러 카메라 연결 테스트 코드
tlf = pylon.TlFactory.GetInstance() #TlFactory 객체 가져옴. TlFactory는 카메라를 연결하고 관리하는 데 필요한 기능을 제공
tl = tlf.CreateTl('BaslerGigE') # BaslerGigE 연결 타입을 위한 tl 객체를 생성. BaslerGigE는 GigE 카메라 연결을 위한 표준 프로토콜
cam_info = tl.CreateDeviceInfo() # tl.CreateDeviceInfo()는 카메라 장치의 정보를 담을 객체를 생성. 이 객체는 카메라의 연결 설정을 정의하는 데 사용
cam_info.SetIpAddress('192.168.1.113') # cam_info.SetIpAddress() 메서드를 사용하여 카메라의 IP 주소를 설정.
cam = pylon.InstantCamera(tlf.CreateDevice(cam_info))  #tlf.CreateDevice(cam_info)로 생성된 cam_info 객체를 사용하여 실제 카메라 장치 InstantCamera를 생성. 이를 통해 카메라 객체 cam이 생성
cam.Open() # Open() 메서드를 사용하여 카메라와의 연결
grabResult = cam.GrabOne(1000, pylon.TimeoutHandling_ThrowException) # GrabOne() 메서드를 호출하여 카메라에서 한 장의 이미지를 캠처함. 1000ms는 1초를 의미
if grabResult.GrabSucceeded():  # 캡쳐에 성공했다면
            img = grabResult.Array  # grabResult.Array를 사용하여 캡처된 이미지를 Numpy 배열 형식으로 가져온다. 이 배열은 이미지에서 픽셀 데이터를 담고 있음
            img2 = Image.fromarray(img) # Image.fromarray(img)를 사용하여 Numpy 배열 img를 PIL.Image 객체로 변환. 이 객체는 이미지 작업을 쉽게 할 수 있는 다양한 메서드를 제공
            img2.show() # show() 메서드를 사용하여 변환된 이미지를 화면에 표시



