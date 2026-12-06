import cv2
import numpy as np
import sys
import moderngl
import glfw

TARGET_WIDTH = 320
WINDOW_SIZE = 5
BORDER = WINDOW_SIZE // 2 + 2
KEEP_PERCENT = 30
MAX_SPEED = 3.0  # pixels per frame that count as "full brightness"
STRENGTH = 5.0 # multiplier on the flow - controls how hard each frames motion drags the buffer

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

vbo = ctx.buffer(quad.tobytes())
vao = ctx.vertex_array(prog, [(vbo, '2f 2f', 'in_pos', 'in_uv')])
tex = ctx.texture((w,h), 3) # (width, height), 3 channels, 8-bit by default
tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

while not glfw.window_should_close(window):
    ret, frame = vid.read()
    if not ret:
        break

    prev, small = prepare_frame(frame)
    # OpenCV stores colors as blue, green, red, and OpenGL expects red, green, blue
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    # copies the pixel bytes into the GPU texture, which happens every frame
    tex.write(rgb.tobytes())
    
    # binds the texture to unit 0, which is the unit a sampler2D reads from by default
    tex.use(0)
    ctx.clear()
    vao.render(moderngl.TRIANGLE_STRIP)
    glfw.swap_buffers(window)
    glfw.poll_events()
    if glfw.get_key(window, glfw.KEY_Q) == glfw.PRESS:
        break

vid.release()
glfw.terminate()