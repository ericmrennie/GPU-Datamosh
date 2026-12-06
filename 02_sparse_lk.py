import cv2
import numpy as np

# open the default webcam (0)
vid = cv2.VideoCapture(0);

# parameters for Shi-Tomasi corner detection
# max corners, threshold so weak points are ignored, minimum distance between each feature, neighborhood size (here 7x7 pixels)
feature_params = dict(maxCorners=30,
                      qualityLevel = 0.3,
                       minDistance = 7,
                        blockSize = 7 )

# parameters for lucas kanade optical flow
# winSize=(15, 15): for each point, the algorithm looks at a 15×15 pixel patch around it and searches for where that patch moved in the next frame.
# maxLevel=2: uses an image pyramid with 3 levels (the original plus two progressively smaller versions). 
# Searching in the shrunken images first lets the tracker handle larger motions, then refine at full size.
# criteria: tells the search when to stop. It's a tuple of (type, max_iterations, epsilon). The | combines two stop conditions: stop after 10 iterations, 
# or once the position changes by less than 0.03 pixels, whichever happens first.

lk_params = dict(winSize=(15,15),
                 maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# Makes a 30×3 array of random numbers from 0 to 254: one random BGR color for each of the 30 possible points, 
# so each point's trail is drawn in its own color.
color = np.random.randint(0, 255, (30, 3))

# take first frame and find corners in it
# Grabs one frame. It's called old_frame because once the loop starts, it'll be the "previous" frame that each new frame is compared against.
ret, old_frame = vid.read()
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
# Runs the corner detection. p0 ("points at time 0") is a NumPy array of shape (N, 1, 2) holding the (x, y) pixel coordinates of each corner found, 
# where N is at most 30. mask=None means search the whole image, and **feature_params unpacks the dictionary above into keyword arguments.
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

# create a mask image for drawing purposes
# Creates an all-black image with the same size and type as your frame. Later, the code draws colored lines on it showing each point's path, 
# then overlays it on the live video. Keeping the trails on a separate canvas means they accumulate over time instead of being erased every frame. 
# (Note this mask is unrelated to the mask=None argument above, which is just a naming coincidence.)
mask = np.zeros_like(old_frame)

# check if the webcam was opened successfully
if not vid.isOpened():
    print("Error: Could not access the webcam.")
else: 
    print("Webcam accessed successfully!")

while True:
    # ret is true or false (if a frame was read successfully)
    # frame is the image itself as a NumPy array
    ret, frame = vid.read()
    if not ret:
        print("End of video or error occurred.")
        break
    # converts frame to grayscale
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # calculate optical flow
    # This is the core call. It takes the previous frame, the current frame, and where the points were (p0), and returns three arrays, unpacked into three variables:
    # p1: where each point is now, shape (N, 1, 2)
    # st: shape (N, 1), with 1 if the point was found and 0 if it was lost
    # err: a match-quality score per point, unused here
    # None is the optional initial guess for p1, and **lk_params unpacks your window size, pyramid levels, and stop criteria.

    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

    # select good points
    # st == 1 gives a True/False array, and indexing with it keeps only the True entries
    # Applying the same st to p0 keeps good_new[i] and good_old[i] matched up as the new and old positions of the same point.
    good_new = p1[st == 1]
    good_old = p0[st == 1]

    # draw the tracks
    # The loop walks through both arrays together (zip), with a counter (enumerate). 
    # .ravel() flattens each point to [x, y] (a no-op here since good_new is already (M, 2), but harmless),
    # and the unpacking splits it into a, b (new x, y) and c, d (old x, y).
    for i, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel()
        c, d = old.ravel()

        # The line goes from the old position to the new one, drawn on mask. Since mask persists across loop passes, these tiny segments pile up into a trail.
        # The circle is drawn on frame instead, so only the current position shows and nothing smears.
        # int() is needed because tracked positions are floats and drawing needs whole pixels.
        # color[i].tolist() converts a NumPy row like array([200, 40, 90]) to a plain list, which OpenCV's drawing functions accept reliably.
        mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), color[i].tolist(), 2)
        frame = cv2.circle(frame, (int(a), int(b)), 5, color[i].tolist(), -1)

    # cv2.add overlays the trails on the frame
    img = cv2.add(frame, mask)
    cv2.imshow("Optical Flow", img)

    # quits the program if q is hit
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

    # The current frame becomes the "previous" frame. 
    # .copy() makes an independent copy so the two variables don't point to the same array.
    old_gray = frame_gray.copy()
    # The surviving points become the new starting points. reshape(-1, 1, 2) converts them from (M, 2) back to (M, 1, 2), 
    # the shape calcOpticalFlowPyrLK requires. The -1 means "work out this dimension automatically," which here comes out to M.
    p0 = good_new.reshape(-1,1,2)

vid.release()
cv2.destroyAllWindows()