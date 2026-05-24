import cv2
import numpy as np

# Load video
cap = cv2.VideoCapture('traffic.mp4')

# Background subtractor
fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50)

count_line_position = 450
min_width = 80
min_height = 80
detect = []
vehicle_count = 0

def center_handle(x, y, w, h):
    x1 = int(w / 2)
    y1 = int(h / 2)
    cx = x + x1
    cy = y + y1
    return cx, cy

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 5)
    fgmask = fgbg.apply(blur)
    
    # Remove shadows
    _, fgmask = cv2.threshold(fgmask, 250, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(fgmask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cv2.line(frame, (25, count_line_position), (1200, count_line_position), (255, 127, 0), 3)
    
    for (i, c) in enumerate(contours):
        (x, y, w, h) = cv2.boundingRect(c)
        validate_counter = (w >= min_width) and (h >= min_height)
        if not validate_counter:
            continue
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        center = center_handle(x, y, w, h)
        detect.append(center)
        cv2.circle(frame, center, 4, (0, 0, 255), -1)
        
        for (x, y) in detect:
            if y < (count_line_position + 6) and y > (count_line_position - 6):
                vehicle_count += 1
                detect.remove((x, y))
                print("Vehicle Detected : " + str(vehicle_count))
    
    cv2.putText(frame, "VEHICLE COUNT : " + str(vehicle_count), (450, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
    
    cv2.imshow("Vehicle Detection", frame)
    
    if cv2.waitKey(30) == 13:  # Enter key to exit
        break

cap.release()
cv2.destroyAllWindows()
