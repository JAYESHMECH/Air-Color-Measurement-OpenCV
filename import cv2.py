import cv2
import numpy as np

# Start Camera
cap = cv2.VideoCapture(0)

# Bright Blue color range for measurement
lower_color = np.array([90, 50, 50])
upper_color = np.array([130, 255, 255])

print("Camera is starting... Press 'q' on your keyboard to close.")

while True:
    success, frame = cap.read()
    if not success:
        print("Error: Camera not detected.")
        break
        
    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_color, upper_color)
    mask = cv2.medianBlur(mask, 5)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        
        if area > 500:
            # Draw green rectangle and show width/height measurement
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            text = f"W: {w}px | H: {h}px"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
    cv2.imshow("Hand Color Measurement", frame)
    
    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()