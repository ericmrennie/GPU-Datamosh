import cv2
import numpy as np

# open the default webcam (0)
vid = cv2.VideoCapture(0);

# take the first frame
ret, frame_1 = vid.read()
if not ret:
    exit()
prvs = cv2.cvtColor(frame_1, cv2.COLOR_BGR2GRAY)

# HSV Canvas
hsv = np.zeros_like(frame_1)
# saturation is fixed at max, hue and value are filled in each frame
hsv[..., 1] = 255

# check if the webcam was opened successfully
if not vid.isOpened():
    print("Error: Could not access the webcam.")
else: 
    print("Webcam accessed successfully!")

while True:
    # ret is true or false (if a frame was read successfully)
    # frame2 is the image itself as a NumPy array
    ret, frame2 = vid.read()
    if not ret:
        break
    # converts frame to grayscale
    next_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # calculate dense optical flow
    flow = cv2.calcOpticalFlowFarneback(prvs, 
                                        next_gray,
                                        None,
                                        0.5,
                                        3,
                                        15,
                                        3,
                                        5,
                                        1.2,
                                        0)
    
    # convert (x, y) vectors to magnitude and angle
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    # encode direction as hue and speed as brightness
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


    cv2.imshow("Dense Optical Flow", bgr)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    prvs = next_gray

vid.release()
cv2.destroyAllWindows()