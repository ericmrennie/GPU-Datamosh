import cv2
import numpy as np
import sys
import moderngl
import glfw

TARGET_WIDTH = 320
WINDOW_SIZE = 5
BORDER = WINDOW_SIZE // 2 + 2
STRENGTH = 1.0 # multiplier on the flow - controls how hard each frames motion drags the buffer
MAX_DRAG = 4.0
DET_THRESHOLD = 2e-11 # decides which pixels are allowed to move the buffer (is there enough texture to track?)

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

# gray texture - one channel, 32-bit float, same 0 to 1 gray values as numpy curr
# the variable cur says which slot receives the newest frame
gray_tex = [ctx.texture((w,h), 1, dtype='f4') for _ in range(2)]
for t in gray_tex:
    t.filter = (moderngl.NEAREST, moderngl.NEAREST)
    t.repeat_x = False # clamp at the edges instead of wrapping
    t.repeat_y = False
cur = 0
gray_tex[1-cur].write(prev.tobytes())

# flow texture: two float channels, not drawn into the by the flow shader
flow_tex = ctx.texture((w, h), 2, dtype='f4')
flow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

# framebuffer wrapping the texture, so a draw call can write into the texture
flow_fbo = ctx.framebuffer(color_attachments=[flow_tex])

with open("shaders/flow.frag") as f:
    flow_frag_source = f.read()

flow_prog = ctx.program(vertex_shader=vertex_source, fragment_shader=flow_frag_source)
# a vertex buffer (vbo) is just data: 16 floats describing 4 corners. A vertex array (vao) says how one particular program
# should read that data, with the first two floats going to in_pos and the next two to in_uv. Because the buffer and the program
# are separate, the flow pass can reuse vbo_warp without copying it, and only the new VAO is needed.

# it uses the offscreen quad, vbo_warp, and not vbo_show, because this pass draws into a framebuffer, as the warp does. That keeps the
# texture coordinates lined up with the storage rows, which is also why the flow's y sign comes out matching the numpy version
vao_flow = ctx.vertex_array(flow_prog, [(vbo_warp, '2f 2f', 'in_pos', 'in_uv')])

# the uniforms - values the shader reads but doesn't change
# the texture unit numbers - tell the shader that curr_tex reads from unit 0 and and prev_tex from unit 1
flow_prog['curr_tex'].value = 0
flow_prog['prev_tex'].value = 1
# the size of one pixel in texture coordinates (texture lookups use 0 to 1)
flow_prog['texel'].value = (1.0 / w, 1.0 / h)
# how far the window reaches from the center
flow_prog['radius'].value = WINDOW_SIZE // 2
# number of edge pixels to zero out
flow_prog['border'].value = float(BORDER)
# replaces percentile mask. a pixel only keeps its flow if its determinant is above this number
flow_prog['det_threshold'].value = DET_THRESHOLD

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

    # send the new gray frame to the GPU
    gray_tex[cur].write(curr.tobytes())

    # flow pass: draws into flow_tex
    flow_fbo.use()
    gray_tex[cur].use(0) # curr_tex
    gray_tex[1 - cur].use(1) # prev_tex
    vao_flow.render(moderngl.TRIANGLE_STRIP)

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

    cur = 1 - cur # the frame we just wrote becomes "previous"

    if glfw.get_key(window, glfw.KEY_Q) == glfw.PRESS:
        break

    if glfw.get_key(window, glfw.KEY_R) == glfw.PRESS:
        buf_tex[read].write(cv2.cvtColor(small, cv2.COLOR_BGR2RGBA).tobytes())

vid.release()
glfw.terminate()