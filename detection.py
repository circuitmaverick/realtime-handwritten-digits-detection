import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('digitrecognition_model.h5')

url = 'http:/10.21.40.234:4747/video'

cam = cv2.VideoCapture(url)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    x1, y1, x2, y2 = 100, 100, 300, 300

    roi = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )

    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=1)
    
    # remove horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    detected_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    
    thresh_no_lines = cv2.subtract(thresh, detected_lines)

    contours, _ = cv2.findContours(thresh_no_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        digit = thresh[y:y+h, x:x+w]

    # make square
    size = max(w, h)
    square = np.zeros((size, size), dtype=np.uint8)


    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    square[y_offset:y_offset+h, x_offset:x_offset+w] = digit

    resized =cv2.resize(square, (28, 28))
    normalized = resized / 255.0
    reshaped = normalized.reshape(1, 28, 28, 1)

    prediction = model.predict(reshaped, verbose=0)
    digit = np.argmax(prediction)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"Digit: {digit}", (100, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Digit Recognition", frame)
    cv2.imshow("Threshold", resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()