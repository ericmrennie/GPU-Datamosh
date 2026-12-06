import cv2

# open the default webcam (0)
vid = cv2.VideoCapture(0)

# check if the webcam was opened successfully
if not vid.isOpened():
    print("Error: Could not access the webcam.")
else: 
    print("Webcam accessed successfully!")

# # read the first frame to confirm capturing
# # ret is true or false (if a frame was read successfully)
# # frame is the image itself as a NumPy array
# for _ in range(10):
#     ret, frame = vid.read()

# if ret:

#     # display the frame using imshow
#     cv2.imshow("Captured frame", frame)
#     cv2.waitKey(0) # wait for a key press to close the window
#     cv2.destroyAllWindows() # close the window
# else:
#     print("Error: Could not capture a frame.")

# # release the webcam
# vid.release()

while True:
    # ret is true or false (if a frame was read successfully)
    # frame is the image itself as a NumPy array
    ret, frame = vid.read()
    if not ret:
        print("End of video or error occurred.")
        break
    
    cv2.imshow("Video frame", frame)

    # quits the program if q is hit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vid.release()
cv2.destroyAllWindows()