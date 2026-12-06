import cv2
import numpy as np
import sys

TARGET_WIDTH = 640

img = cv2.imread('./assets/IMG_2699.jpeg')
if img is None:
    sys.exit("Image not found")

# keep the aspect ratio: compute the height from the original shape
h, w = img.shape[:2]
new_h = round(h * TARGET_WIDTH / w)
img = cv2.resize(img, (TARGET_WIDTH, new_h), interpolation=cv2.INTER_AREA)
 
# grayscale first (one channel instead of three), then float in 0..1
prev = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
# add Gaussian blur
prev = cv2.GaussianBlur(prev, (3,3), 0)

# shift right by exactly 1 pixel: content moves +x, so true flow is about (+1, 0)
curr = np.roll(prev, 1, axis=1)

# sanity check
# print(prev.dtype, prev.shape, prev.min(), prev.max())

# border setting says how many pixels to ignore around the outside egde of the image
def make_displayable(signed_image, border=5):
    # rescale an image that has negative values to 0 to 1, so zero shows as mid-gray

    # np.roll wraps pixels around the edge, which creates junk values there, so we
    # measure the scale from the interior only
    interior = signed_image[border:-border, border:-border]

    lowest_value = np.abs(np.min(interior))
    highest_value = np.abs(np.max(interior))
    biggest_magnitude = max(lowest_value, highest_value)

    # edge case - a completely blank image would divide by zero, so just show gray
    if biggest_magnitude == 0:
        return np.full_like(signed_image, 0.5)
    
    # this is the same as writing something like: Ix_vis = ((Ix / IxMaxMag) * 0.5) + 0.5
    scaled = signed_image / biggest_magnitude # roughly -1 to +1
    squeezed = scaled * 0.5 # roughly -0.5 to 0.5
    shifted = squeezed + 0.5 # roughly 0 to 1, zero is now gray
    # Because the scale is measured from the interior only, 
    # the border pixels can be larger than the "biggest magnitude" you divided by. 
    # After scaling, those pixels land outside 0 to 1, for example 1.4 or -0.3. np.clip caps them at 1 and 0.
    return np.clip(shifted, 0, 1) 

# below function is for images that can never be negative, like Ix*Iy where zero should simply be black
def make_displayable_positive(positive_image, border=5):
    interior = positive_image[border:-border, border:-border]
    biggest_value = np.max(interior)

    if biggest_value == 0:
        return np.zeros_like(positive_image)

    scaled = positive_image / biggest_value # roughly 0 to 1
    return np.clip(scaled, 0, 1) 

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
sum_Ix_Ix = cv2.boxFilter(Ix_Ix, ddepth=-1, ksize=(5,5), normalize=True)
sum_Iy_Iy = cv2.boxFilter(Iy_Iy, ddepth=-1, ksize=(5,5), normalize=True)
sum_Ix_Iy = cv2.boxFilter(Ix_Iy, ddepth=-1, ksize=(5,5), normalize=True)
sum_Ix_It = cv2.boxFilter(Ix_It, ddepth=-1, ksize=(5,5), normalize=True)
sum_Iy_It = cv2.boxFilter(Iy_It, ddepth=-1, ksize=(5,5), normalize=True)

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
border = 5
# look at the interior
interior = determinant[border:-border, border:-border]

# get the threshold from a percentile
# for datamosh effect, you probably want 30 to 50, since flow in too few places
# leaves most of the image unmoving
keep_percent = 30
threshold = np.percentile(interior, 100-keep_percent)
print(threshold)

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

# print(np.median(safe_flow_x[has_texture]))
# print(np.median(safe_flow_y[has_texture]))

# visualize the flow
# safe_flow_x_vis = make_displayable(safe_flow_x)
# safe_flow_y_vis = make_displayable(safe_flow_y)

# cv2.imshow("safe_flow_x", safe_flow_x_vis)
# cv2.imshow("safe_flow_y", safe_flow_y_vis)

magnitude, angle = cv2.cartToPolar(safe_flow_x, safe_flow_y, angleInDegrees=True)
max_speed = 2.0 # pixels per frame that count as "full brightness"
normalized_speed = np.clip(magnitude / max_speed, 0, 1)
saturation = np.ones_like(angle)

# build hsv channel
hsv = cv2.merge([angle, saturation, normalized_speed]).astype(np.float32)
bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
cv2.imshow("flow color", bgr)

cv2.waitKey(0)
cv2.destroyAllWindows()