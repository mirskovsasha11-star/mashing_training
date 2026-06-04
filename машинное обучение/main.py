import cv2 
from matplotlib import pyplot as plt

video_path = 'istockphoto-1295687011-640_adpp_is.mp4'
stop_data = cv2.CascadeClassifier('haarcascade_eye.xml')
video = cv2.VideoCapture(video_path)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('eye.mp4', fourcc, 20.0, (int(video.get(3)), int(video.get(4))))

while video.isOpened():
    ret, frame = video.read()
    if not ret:
        break
    gray_flame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found = stop_data.detectMultiScale(gray_flame, minSize = (20, 20))
    for (x, y, width, height) in found:
        cv2.rectangle(frame, (x,y), (x + width, y + height), (0, 255, 0), 2)
    out.write(frame)
video.release()
out.release()

