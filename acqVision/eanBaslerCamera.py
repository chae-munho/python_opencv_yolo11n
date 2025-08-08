
#바슬러카메라를 2행2열 형태로 tkinter 폼위에 출력
import tkinter as tk
from tkinter import Label
from pypylon import pylon
from PIL import Image, ImageTk
import numpy as np
# 2행2열의 바슬러 카메라 연결 테스트 성공
# Initialize the cameras
def create_camera(ip_address):  #ip주소를 매개변수로 받음
    tlf = pylon.TlFactory.GetInstance()
    tl = tlf.CreateTl('BaslerGigE')
    cam_info = tl.CreateDeviceInfo()
    cam_info.SetIpAddress(ip_address)
    cam = pylon.InstantCamera(tlf.CreateDevice(cam_info))
    cam.Open()
    return cam

# IP addresses for the cameras
ip_addresses = ['192.168.1.113', '192.168.1.110', '192.168.1.111', '192.168.1.112']
cameras = [create_camera(ip) for ip in ip_addresses]

class CameraApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Camera Feed")

        # Create a grid of labels for each camera
        self.labels = []
        for i in range(2):  # 2 rows
            row_labels = []
            for j in range(2):  # 2 columns
                label = Label(master)
                label.grid(row=i, column=j)
                row_labels.append(label)
            self.labels.append(row_labels)

        self.update_frames()

    def update_frames(self):
        for i, cam in enumerate(cameras):
            grabResult = cam.GrabOne(1000, pylon.TimeoutHandling_ThrowException)
            if grabResult.GrabSucceeded():
                img = grabResult.Array
                img = np.array(img)
                img = Image.fromarray(img)
                img = img.resize((320, 240))  # Resize if needed
                img_tk = ImageTk.PhotoImage(img)

                row = i // 2
                col = i % 2
                self.labels[row][col].img = img_tk  # Keep a reference!
                self.labels[row][col].configure(image=img_tk)

        self.master.after(100, self.update_frames)  # Update every 100 ms

if __name__ == "__main__":
    root = tk.Tk()
    app = CameraApp(root)
    root.mainloop()

    # Cleanup
    for cam in cameras:
        cam.Close()














