import cv2
import numpy as np
import sys

TARGET_WIDTH = 920 # 320
WINDOW_SIZE = 5 # 5
BORDER = WINDOW_SIZE // 2 + 2
KEEP_PERCENT = 30
MAX_SPEED = 3.0  # pixels per frame that count as "full brightness"
STRENGTH = 1.0 # multiplier on the flow - controls how hard each frames motion drags the buffer

def prepare_frame(frame):
    frame = cv2.flip(frame, 1) # mirror here, so it can't be forgotten in one place
    # keep the aspect ratio: compute the height from the original shape
    h, w = frame.shape[:2]
    new_h = round(h * TARGET_WIDTH / w)
    small = cv2.resize(frame, (TARGET_WIDTH, new_h), interpolation=cv2.INTER_AREA)
 
    # grayscale first (one channel instead of three), then float in 0..1
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # add Gaussian blur
    prev = cv2.GaussianBlur(gray, (3,3), 0)
    # prev feeds the flow and small feeds the buffer
    return (prev, small)

def compute_flow(prev, curr):
    # compute three derivative images
    Iy, Ix = np.gradient(curr)
    It = curr - prev

    # versions for display only
    # Ix_vis = make_displayable(Ix)
    # Iy_vis = make_displayable(Iy)
    # It_vis = make_displayable(It)

    # combined = np.hstack((Ix_vis, Iy_vis, It_vis))
    # cv2.imshow("Ix | Iy | It", combined)

    # build the five product images
    Ix_Ix = Ix*Ix
    Iy_Iy = Iy*Iy
    Ix_Iy = Ix*Iy
    Ix_It = Ix*It
    Iy_It = Iy*It

    # sum each product over a window
    sum_Ix_Ix = cv2.boxFilter(Ix_Ix, ddepth=-1, ksize=(WINDOW_SIZE,WINDOW_SIZE), normalize=True)
    sum_Iy_Iy = cv2.boxFilter(Iy_Iy, ddepth=-1, ksize=(WINDOW_SIZE,WINDOW_SIZE), normalize=True)
    sum_Ix_Iy = cv2.boxFilter(Ix_Iy, ddepth=-1, ksize=(WINDOW_SIZE,WINDOW_SIZE), normalize=True)
    sum_Ix_It = cv2.boxFilter(Ix_It, ddepth=-1, ksize=(WINDOW_SIZE,WINDOW_SIZE), normalize=True)
    sum_Iy_It = cv2.boxFilter(Iy_It, ddepth=-1, ksize=(WINDOW_SIZE,WINDOW_SIZE), normalize=True)

    # display the five summed images
    # sum_Ix_Ix_vis = make_displayable_positive(sum_Ix_Ix)
    # sum_Iy_Iy_vis = make_displayable_positive(sum_Iy_Iy)
    # sum_Ix_Iy_vis = make_displayable(sum_Ix_Iy)
    # sum_Ix_It_vis = make_displayable(sum_Ix_It)
    # sum_Iy_It_vis = make_displayable(sum_Iy_It)

    # combined = np.hstack((sum_Ix_Ix_vis, sum_Iy_Iy_vis, sum_Ix_Iy_vis, sum_Ix_It_vis, sum_Iy_It_vis))
    # cv2.imshow("sum_Ix_Ix | sum_Iy_Iy | sum_Ix_Iy | sum_Ix_It | sum_Iy_It", combined)

    # compute the determinant image (ad-bc) or (ad-b^2)
    a = sum_Ix_Ix
    b = sum_Ix_Iy
    d = sum_Iy_Iy

    determinant = (a*d) - (b**2)

    numerator_x = (-d*sum_Ix_It + b*sum_Iy_It)
    numerator_y = (b*sum_Ix_It - a*sum_Iy_It) 

    # The determinant is built from products of products, so its values span an enormous range, 
    # and a display can't show that range linearly. The square root squeezes the range so 
    # you can see the structure.
    # determinant_vis = make_displayable_positive(np.sqrt(np.maximum(determinant, 0)))
    # cv2.imshow("determinant", determinant_vis)

    # choose a threshold and build the mask
    # decide what fraction of the image to keep
    border = BORDER
    # look at the interior
    interior = determinant[border:-border, border:-border]

    # get the threshold from a percentile
    # for datamosh effect, you probably want 30 to 50, since flow in too few places
    # leaves most of the image unmoving
    keep_percent = KEEP_PERCENT
    threshold = np.percentile(interior, 100-keep_percent)
    print('threshold: ', threshold)

    # build the mask
    # this gives a true/false image, True where determinant beats threshold
    has_texture = determinant > threshold

    # due to np.roll and that the mask looks at the entire picture,
    # the outer pixels hold wrap-around junk, so we don't trust them/
    # this is the same issue we handle with interior of determinant
    has_texture[:border, :] = False # top rows
    has_texture[-border:, :] = False # bottom rows
    has_texture[:, :border] = False # left columns
    has_texture[:, -border:] = False # right columns

    # cv2.imshow("mask", has_texture.astype(np.float32))

    # compute the flow safely
    # make a denominator - copy the determinant but with every masked-out pixel replaced by 1
    # np.where(condition, value_if_true, value_if_false)
    safe_denominator = np.where(has_texture, determinant, 1.0)

    #compute both flows with it
    flow_x = numerator_x / safe_denominator
    flow_y = numerator_y / safe_denominator

    safe_flow_x = np.where(has_texture, flow_x, 0.0)
    safe_flow_y = np.where(has_texture, flow_y, 0.0)

    print(np.percentile(np.hypot(flow_x, flow_y), 99))

    return (safe_flow_x, safe_flow_y)

def flow_to_color(flow_x, flow_y):
    magnitude, angle = cv2.cartToPolar(flow_x, flow_y, angleInDegrees=True)
    normalized_speed = np.clip(magnitude / MAX_SPEED, 0, 1)
    saturation = np.ones_like(angle)

    # build hsv channel
    hsv = cv2.merge([angle, saturation, normalized_speed]).astype(np.float32)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr

# open the default webcam (0)
vid = cv2.VideoCapture(0)

# check if the webcam was opened successfully
if not vid.isOpened():
    sys.exit("Error: Could not access the webcam.")
else: 
    print("Webcam accessed successfully!")

# warm up: read and discard the first 30 frames
for _ in range(30):
    vid.read()

# take the first frame
ret, frame1 = vid.read()
if not ret:
    sys.exit("Error: Could not read a frame")
prev, mosh_buffer = prepare_frame(frame1)
    
h, w = prev.shape
grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
grid_x = grid_x.astype(np.float32)
grid_y = grid_y.astype(np.float32)

while True:
    # ret is true or false (if a frame was read successfully)
    # frame2 is the image itself as a NumPy array
    ret, frame2 = vid.read()
    if not ret:
        break

    curr, curr_small = prepare_frame(frame2)
    flow_x, flow_y = compute_flow(prev, curr)
    # bgr = flow_to_color(flow_x, flow_y)

    # subtract the flow from the grids
    map_x = grid_x - flow_x * STRENGTH
    map_y = grid_y - flow_y * STRENGTH

    mosh_buffer = cv2.remap(mosh_buffer, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    # combined = np.hstack((curr_small, mosh_buffer))
    cv2.imshow("Dense Optical Flow", mosh_buffer)
    if cv2.waitKey(1) & 0xFF == ord('r'):
        # prev, mosh_buffer = prepare_frame(frame1) - doing this kept the original frame but would restart the mosh (moshing the same image over and over)
        mosh_buffer = curr_small
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    prev = curr

vid.release()
cv2.destroyAllWindows()