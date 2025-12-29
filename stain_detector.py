""" A template script for computer vision projects """
import cv2 #OPENCV
from time import sleep
import numpy as np
from helpers import hsv_color_filter

camera_index = 0
cam = cv2.VideoCapture(camera_index)

while not cam.isOpened():
    cam = cv2.VideoCapture(camera_index)
    print("Waiting for camera...")
    sleep(0.05)

q_unicode = ord('q')
roi = ((114, 97), (567, 321))

window1 = 'Frame'
window2 = 'Frame bw'

cv2.namedWindow(window1)
cv2.namedWindow(window2, cv2.WINDOW_NORMAL)

cv2.moveWindow(window1, 20, 50)
cv2.moveWindow(window2, 20, 650)

cv2.resizeWindow(window2, 640, 480)

while True:
    _, frame = cam.read()
    frame = cv2.rotate(frame, cv2.ROTATE_180)
    frame_crop = frame[roi[0][1]:roi[1][1], roi[0][0]:roi[1][0]]
    frame_bw = hsv_color_filter(frame_crop, np.array([26, 63, 0]), np.array([29, 255, 157]))
    blurred = cv2.medianBlur(frame_bw, 15) 
    contours, hierarchy = cv2.findContours(blurred,  cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = list(filter(lambda cnt: cv2.contourArea(cnt) > 400, contours))

    
    # Draw all contours 
    # -1 signifies drawing all contours 
    cv2.drawContours(frame_crop, contours, -1, (0, 255, 0), -1)
    
    cv2.rectangle(frame, roi[0], roi[1], (255, 0, 0), 2)



    cv2.imshow(window1, frame)
    cv2.imshow(window2, blurred)

    key = cv2.waitKey(1)
    if key == q_unicode: # If 'q' is pressed, close program (Its case sensitive)
        break

cam.release()
cv2.destroyAllWindows()

