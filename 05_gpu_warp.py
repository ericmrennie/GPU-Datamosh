import cv2
import numpy as np
import sys
import moderngl
import glfw

TARGET_WIDTH = 1020
WINDOW_SIZE = 5
BORDER = WINDOW_SIZE // 2 + 2
KEEP_PERCENT = 30
MAX_SPEED = 3.0  # pixels per frame that count as "full brightness"
STRENGTH = 1.0 # multiplier on the flow - controls how hard each frames motion drags the buffer
MAX_DRAG = 4.0

def prepare_frame(frame):
    frame = cv2.flip(frame, 1) # mirror here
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
    # print(threshold)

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

    # print(np.percentile(np.hypot(flow_x, flow_y), 99))

    return (safe_flow_x, safe_flow_y)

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

# the following block does the job of cv2.VideoCapture plus cv2.imshow, but for an OpenGL window
glfw.init() # GLFW creates the window, reads the keyboard, and gives OpenGL somewhere to draw
# Hints are requests you make before the window exists. These two ask for OpenGL 3.3, which matches the #version 330 
# at the top of your shaders. They have to come before create_window, because they describe the window you're about to make.
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
# Asks for the core profile, the modern OpenGL that works with shaders and drops the old fixed-function features.
glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE) # OpenGL is the graphics API that runs your shaders on the GPU
# This one is macOS-specific. macOS only hands out a modern OpenGL context if you set this flag. 
# Without it you get an old 2.1 context, and your 330 shaders won't compile.
glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
# Creates the window. The arguments are width, height, title, then two options you don't need: the first None means windowed 
# (not fullscreen), and the second means the window doesn't share resources with another context.
window = glfw.create_window(w * 2, h * 2, "gpu mosh", None, None)
# OpenGL is a state machine, and its commands apply to whatever context is "current". This line says that this window's 
# context is the one to use. Nothing you do on the GPU works before it.
glfw.make_context_current(window)
# Wraps that current context in a moderngl object. Because it looks for the current context, 
# it must come after make_context_current. From here on, ctx is how you make textures, shader programs, and buffers.
ctx = moderngl.create_context() # modernGL is a Python-friendly wrapper around OpenGL, so you don't have to write raw OpenGL calls
# On a Retina display, the window's pixel size is double what you asked for, and without this the picture may fill only part 
# of the window. Put it right after ctx = moderngl.create_context():
fb_w, fb_h = glfw.get_framebuffer_size(window)
ctx.viewport = (0, 0, fb_w, fb_h)

with open("shaders/quad.vert") as f:
    vertex_source = f.read()

with open("shaders/show.frag") as f:
    frag_source = f.read()
    
# The vertex shader runs once for each of the quad's 4 corners and decides where each corner lands on screen.
# The GPU fills in the triangles between the corners and interpolates any values the vertex shader passed along.
# The fragment shader runs once for every pixel inside the quad and decides that pixel's color.

prog = ctx.program(vertex_shader=vertex_source,fragment_shader=frag_source)

# four corners of a full-screen quad: x, y (clip space) and u, v (texture coords)
# quad is a flat array of 16 numbers: 4 corners, each with 4 values. Positions at ±1 cover the whole window, 
# and the uv values say which part of the texture each corner shows.
# dtype='f4' means 32-bit floats, which is what the GPU expects.
# vbo (vertex buffer object) is that array copied into GPU memory.
# vao (vertex array object) tells OpenGL how to read the buffer for a given shader program: the first 2 floats 
# of each vertex go to in_pos, and the next 2 go to in_uv. The names in that line have to match the in variables 
# in quad.vert exactly, or you'll get an error about an unknown attribute.
# TRIANGLE_STRIP in your loop means "treat 4 vertices as two triangles sharing an edge". The corner order above 
# (top-left, bottom-left, top-right, bottom-right) forms the right two triangles.
quad = np.array([
    # x,    y,    u,   v
    -1.0,  1.0,  0.0, 0.0,   # top-left
    -1.0, -1.0,  0.0, 1.0,   # bottom-left
     1.0,  1.0,  1.0, 0.0,   # top-right
     1.0, -1.0,  1.0, 1.0,   # bottom-right
], dtype='f4')

# vertex buffer object
vbo_show = ctx.buffer(quad.tobytes())
# vertex array object
# 4 values: first 2 are in_pos and second 2 are in_uv
vao_show = ctx.vertex_array(prog, [(vbo_show, '2f 2f', 'in_pos', 'in_uv')])

# warp program
with open("shaders/warp.frag") as f:
    warp_frag_source = f.read()

# load warp.frag with exisiting quad.vert, then set constant uniforms once
warp_prog = ctx.program(vertex_shader=vertex_source, fragment_shader=warp_frag_source)

warp_prog['buf'].value = 0
warp_prog['flow'].value = 1
warp_prog['texel'].value = (1.0 / w, 1.0 / h)
warp_prog['strength'].value = STRENGTH
warp_prog['max_drag'].value = MAX_DRAG

quad_offscreen = np.array([
    -1.0,  1.0,  0.0, 1.0,
    -1.0, -1.0,  0.0, 0.0,
     1.0,  1.0,  1.0, 1.0,
     1.0, -1.0,  1.0, 0.0,
], dtype='f4')

vbo_warp = ctx.buffer(quad_offscreen.tobytes())
vao_warp = ctx.vertex_array(warp_prog, [(vbo_warp, '2f 2f', 'in_pos', 'in_uv')])

# flow texture: two float channels, rewritten every frame
flow_tex = ctx.texture((w, h), 2, dtype='f4')
flow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

# buffer texture
# a list of two textures, each w by h with 4 channels (RGBA)
# one holds the picture from the last frame, and the other is where the frame's warp gets written
buf_tex = [ctx.texture((w,h), 4) for _ in range(2)]
# wrap each texture in a framebuffer
buf_fbo = [ctx.framebuffer(color_attachments=[t]) for t in buf_tex]
# sets nearest-neighbor sampling, so the buffer stays crisp, like INTER_NEAREST in CPU version
for t in buf_tex:
    t.filter = (moderngl.NEAREST, moderngl.NEAREST)
# an index (0 or 1), that says which of the two currently holds the latest picture
# flipped inside the loop with read = 1 - read after each warp
read = 0
buf_tex[read].write(cv2.cvtColor(mosh_buffer, cv2.COLOR_BGR2RGBA).tobytes())

while not glfw.window_should_close(window):
    ret, frame = vid.read()
    if not ret:
        break

    curr, small = prepare_frame(frame)
    flow_x, flow_y = compute_flow(prev, curr)
    # upload the flow - stacks two (h,w) arrays into one (h,w,2) arrays
    # flow_x becomes channel 0 (red) and flow_y becomes channel 1(green), which is what the shader reads as .xy
    # tobytes flattens the array into raw bytes, row by row, with each pixel's two floats side by side
    # flow_tex.write copies those bytes from CPU memory to GPU memory
    flow_tex.write(np.dstack((flow_x, flow_y)).astype('f4').tobytes())

    # warp: read from one buffer, write to the other
    # chooses the render target
    buf_fbo[1 - read].use()
    # binds the two input textures to texture units 0 and 1
    buf_tex[read].use(0)
    flow_tex.use(1)
    # the draw call - 4 corners go through vertex shader, then the gpu generates a fragment for every pixel the quad covers
    # which here is every pixel in the buffer. For each one, warp.frag reads the flow at that position, clamps it, and fetches the old picture 
    # from one flow-length away
    vao_warp.render(moderngl.TRIANGLE_STRIP)
    # flips 0 and 1. The buffer you just wrote in is now the one called read, so it holds the latest picture
    read = 1 - read

    # show the result
    # switches the render target back to the window. setting the viewport after switching makes the picture fill the window
    ctx.screen.use()
    ctx.screen.viewport = (0, 0, fb_w, fb_h)
    # binds the newest picture to unit 0, where show.frag reads its tex uniform
    # because read was flipped above, this is the buffer that was just written
    buf_tex[read].use(0)
    # clears whatever framebuffer is currently bound 
    ctx.clear()
    # the second draw call. It runs show.frag on every window pixel, copying the texture color
    # it uses vao_show, whose quad has the uv layout that makes the image appear upright on screen
    vao_show.render(moderngl.TRIANGLE_STRIP)

    # the window is double buffered and this call swaps it with the visible one
    glfw.swap_buffers(window)
    # lets GLFW process keyboard, mouse, and window events
    glfw.poll_events()

    prev = curr    # last, so the next pass compares against this frame

    if glfw.get_key(window, glfw.KEY_Q) == glfw.PRESS:
        break

    if glfw.get_key(window, glfw.KEY_R) == glfw.PRESS:
        buf_tex[read].write(cv2.cvtColor(small, cv2.COLOR_BGR2RGBA).tobytes())

vid.release()
glfw.terminate()