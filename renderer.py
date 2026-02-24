"""renderer.py – PyOpenGL + GLFW renderer for strokes AND primitive shapes."""

import ctypes
import numpy as np
import cv2
import glfw

from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader

from stroke_recorder import Stroke
from object_manager  import SceneObject
from mesh_generator  import build_tube_mesh
from shapes          import SHAPE_BUILDERS


# ── Shaders ───────────────────────────────────────────────────────────
_VERT = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
uniform mat4 uMVP;
uniform mat4 uModel;
out vec3 vNormal;
out vec3 vWorldPos;
void main(){
    vec4 wp   = uModel * vec4(aPos, 1.0);
    vWorldPos  = wp.xyz;
    vNormal    = mat3(transpose(inverse(uModel))) * aNormal;
    gl_Position= uMVP * vec4(aPos, 1.0);
}
"""
_FRAG = """
#version 330 core
in  vec3 vNormal;
in  vec3 vWorldPos;
out vec4 FragColor;
uniform vec3 uColor;
uniform float uEmissive;
void main(){
    vec3 N   = normalize(vNormal);
    vec3 L   = normalize(vec3(1.2, 2.0, 2.5));
    vec3 V   = normalize(vec3(0,0,2.5) - vWorldPos);
    vec3 H   = normalize(L + V);
    float d  = max(dot(N,L),0.0);
    float s  = pow(max(dot(N,H),0.0),64.0);
    float r  = pow(1.0-max(dot(N,V),0.0),2.5);
    vec3 col = (0.18 + 0.72*d)*uColor + 0.6*s*vec3(1.0) + 0.25*r*uColor;
    col      = mix(col, uColor, uEmissive);
    FragColor= vec4(col, 1.0);
}
"""
_BG_VERT = """
#version 330 core
layout(location=0) in vec2 aPos;
layout(location=1) in vec2 aUV;
out vec2 vUV;
void main(){ vUV=aUV; gl_Position=vec4(aPos,0.0,1.0); }
"""
_BG_FRAG = """
#version 330 core
in vec2 vUV; out vec4 FragColor;
uniform sampler2D uTex;
void main(){ FragColor = texture(uTex, vUV); }
"""
_LINE_VERT = """
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main(){ gl_Position=uMVP*vec4(aPos,1.0); }
"""
_LINE_FRAG = """
#version 330 core
uniform vec3 uColor; out vec4 FragColor;
void main(){ FragColor=vec4(uColor,1.0); }
"""


# ── Matrix helpers (row-major, upload with GL_TRUE) ───────────────────
def _persp(fov, aspect, near, far):
    f  = 1.0 / np.tan(np.radians(fov) * 0.5)
    nf = 1.0 / (near - far)
    m  = np.zeros((4,4), dtype=np.float32)
    m[0,0]=f/aspect; m[1,1]=f
    m[2,2]=(far+near)*nf; m[2,3]=2*far*near*nf; m[3,2]=-1.0
    return m

def _lookat(eye, center, up):
    f=center-eye; f/=np.linalg.norm(f)+1e-9
    r=np.cross(f,up); r/=np.linalg.norm(r)+1e-9
    u=np.cross(r,f)
    m=np.eye(4, dtype=np.float32)
    m[0,:3]=r;  m[0,3]=-np.dot(r,eye)
    m[1,:3]=u;  m[1,3]=-np.dot(u,eye)
    m[2,:3]=-f; m[2,3]= np.dot(f,eye)
    return m

def _roty(d):
    c,s=np.cos(np.radians(d)),np.sin(np.radians(d))
    m=np.eye(4, dtype=np.float32); m[0,0]=c;m[0,2]=s;m[2,0]=-s;m[2,2]=c; return m

def _rotx(d):
    c,s=np.cos(np.radians(d)),np.sin(np.radians(d))
    m=np.eye(4, dtype=np.float32); m[1,1]=c;m[1,2]=-s;m[2,1]=s;m[2,2]=c; return m

def _sc(s):
    m=np.eye(4, dtype=np.float32); m[0,0]=m[1,1]=m[2,2]=s; return m

def _trans(tx,ty,tz):
    m=np.eye(4, dtype=np.float32); m[0,3]=tx;m[1,3]=ty;m[2,3]=tz; return m

def _up(prog, name, m):
    glUniformMatrix4fv(glGetUniformLocation(prog, name), 1, GL_TRUE, m)


def _make_vao(verts, norms, indices):
    """Upload interleaved pos+normal VBO + EBO, return (vao,vbo,ebo,count)."""
    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)
    data = np.hstack([verts, norms]).astype(np.float32).flatten()
    vbo  = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
    stride = 6*4
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,stride,ctypes.c_void_p(0))
    glEnableVertexAttribArray(1)
    glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,stride,ctypes.c_void_p(12))
    ebo = glGenBuffers(1)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices.flatten(), GL_STATIC_DRAW)
    glBindVertexArray(0)
    return int(vao), int(vbo), int(ebo), int(len(indices))


class Renderer:
    WIN_W, WIN_H = 1280, 720

    def __init__(self):
        self.yaw   = 0.0
        self.pitch = 10.0
        self.scale = 1.0
        self._shape_vaos: dict = {}   # shape_name → (vao,vbo,ebo,count)

        self._init_glfw()
        self._mesh_p = compileProgram(
            compileShader(_VERT,     GL_VERTEX_SHADER),
            compileShader(_FRAG,     GL_FRAGMENT_SHADER))
        self._bg_p   = compileProgram(
            compileShader(_BG_VERT,  GL_VERTEX_SHADER),
            compileShader(_BG_FRAG,  GL_FRAGMENT_SHADER))
        self._line_p = compileProgram(
            compileShader(_LINE_VERT,GL_VERTEX_SHADER),
            compileShader(_LINE_FRAG,GL_FRAGMENT_SHADER))
        self._init_bg()

    def should_close(self): return glfw.window_should_close(self._win)

    def update_background(self, bgr):
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); h,w=rgb.shape[:2]
        glBindTexture(GL_TEXTURE_2D,self._bg_tex)
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGB,w,h,0,GL_RGB,GL_UNSIGNED_BYTE,rgb.tobytes())
        glBindTexture(GL_TEXTURE_2D,0)

    def reset_view(self):
        self.yaw   = 0.0
        self.scale = 1.0

    def draw_scene(self, strokes, objects, live_pts=None, preview_obj=None,
                   duster_pos=None, yaw_delta=0.0, scale_delta=0.0):
        if self.should_close(): return False
        glfw.poll_events()
        self.yaw   = (self.yaw + yaw_delta) % 360.0
        self.scale = float(np.clip(self.scale + scale_delta, 0.05, 12.0))

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._draw_bg()

        eye   = np.array([0,0,2.5], np.float32)
        proj  = _persp(55, self.WIN_W/self.WIN_H, 0.005, 50.0)
        view  = _lookat(eye, np.zeros(3, dtype=np.float32), np.array([0,1,0], dtype=np.float32))
        model = _sc(self.scale) @ _rotx(self.pitch) @ _roty(self.yaw)
        mvp   = proj @ view @ model

        glEnable(GL_DEPTH_TEST)
        glUseProgram(self._mesh_p)
        _up(self._mesh_p,"uMVP",   mvp)
        _up(self._mesh_p,"uModel", model)
        glUniform1f(glGetUniformLocation(self._mesh_p,"uEmissive"), 0.0)

        # Draw strokes
        for s in strokes:
            self._draw_stroke(s)

        # Draw placed objects (each has its own model = scene_model × local_transform)
        for obj in objects:
            obj_model = model @ _trans(*obj.position) @ _sc(obj.scale) @ _roty(obj.yaw)
            obj_mvp   = proj @ view @ obj_model
            _up(self._mesh_p,"uMVP",   obj_mvp)
            _up(self._mesh_p,"uModel", obj_model)
            self._draw_object(obj)

        # Draw preview object (ghost)
        if preview_obj:
            glUniform1f(glGetUniformLocation(self._mesh_p,"uEmissive"), 0.3)
            # Use original model matrix (unscaled/unrotated by scene view for placement)
            # We want preview at the current hand position in scene world space
            p_model = model @ _trans(*preview_obj.position) @ _sc(preview_obj.scale) @ _roty(preview_obj.yaw)
            p_mvp   = proj @ view @ p_model
            _up(self._mesh_p,"uMVP",   p_mvp)
            _up(self._mesh_p,"uModel", p_model)
            # Translucent color
            r,g,b = preview_obj.color
            glUniform3f(glGetUniformLocation(self._mesh_p,"uColor"), r, g, b)
            self._draw_object(preview_obj)
            glUniform1f(glGetUniformLocation(self._mesh_p,"uEmissive"), 0.0)

        # Draw duster gizmo (translucent rectangular block)
        if duster_pos is not None:
            glUniform1f(glGetUniformLocation(self._mesh_p,"uEmissive"), 0.5)
            # Duster is a block. Scale: x=0.25, y=0.15, z=0.1
            d_model = model @ _trans(*duster_pos) @ np.diag([0.25, 0.15, 0.1, 1.0]).astype(np.float32)
            d_mvp   = proj @ view @ d_model
            _up(self._mesh_p,"uMVP",   d_mvp)
            _up(self._mesh_p,"uModel", d_model)
            glUniform3f(glGetUniformLocation(self._mesh_p,"uColor"), 0.8, 0.8, 0.9) # Light gray / blue
            
            # Lazy load cube for duster block
            if "cube_gizmo" not in self._shape_vaos:
                from shapes import cube_mesh
                v, n, idx = cube_mesh(size=1.0)
                self._shape_vaos["cube_gizmo"] = _make_vao(v, n, idx)
            
            vao, vbo, ebo, count = self._shape_vaos["cube_gizmo"]
            glBindVertexArray(vao)
            glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)
            glUniform1f(glGetUniformLocation(self._mesh_p,"uEmissive"), 0.0)

        # Live line
        if live_pts and len(live_pts) >= 2:
            arr=np.array(live_pts,np.float32)
            self._draw_lines(arr,mvp,(1.0,1.0,0.15))

        glfw.swap_buffers(self._win)
        return True

    def destroy(self):
        glfw.destroy_window(self._win)
        glfw.terminate()

    # ── Stroke VBO ───────────────────────────────────────────────────
    def _draw_stroke(self, s: Stroke):
        if s.vao_id == -1:
            if len(s.points) < 4: return
            v,n,idx = build_tube_mesh(s.points, radius=s.thickness)
            if len(v)==0 or len(idx)==0: return
            s.vao_id,s.vbo_id,s.ebo_id,s.idx_count = _make_vao(v,n,idx)
        r,g,b=s.color
        glUniform3f(glGetUniformLocation(self._mesh_p,"uColor"),r,g,b)
        glBindVertexArray(s.vao_id)
        glDrawElements(GL_TRIANGLES,s.idx_count,GL_UNSIGNED_INT,None)
        glBindVertexArray(0)

    # ── Shape VBO ────────────────────────────────────────────────────
    def _draw_object(self, obj: SceneObject):
        if obj.vao_id == -1:
            builder = SHAPE_BUILDERS.get(obj.shape_name)
            if builder is None: return
            v,n,idx = builder()
            obj.vao_id,obj.vbo_id,obj.ebo_id,obj.idx_count = _make_vao(v,n,idx)
        r,g,b=obj.color
        glUniform3f(glGetUniformLocation(self._mesh_p,"uColor"),r,g,b)
        glBindVertexArray(obj.vao_id)
        glDrawElements(GL_TRIANGLES,obj.idx_count,GL_UNSIGNED_INT,None)
        glBindVertexArray(0)

    # ── Live line ────────────────────────────────────────────────────
    def _draw_lines(self, pts, mvp, color):
        vao=glGenVertexArrays(1); vbo=glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER,vbo)
        flat=pts.flatten()
        glBufferData(GL_ARRAY_BUFFER,flat.nbytes,flat,GL_STREAM_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,None)
        glUseProgram(self._line_p)
        _up(self._line_p,"uMVP",mvp)
        glUniform3f(glGetUniformLocation(self._line_p,"uColor"),*color)
        glLineWidth(3.0); glDrawArrays(GL_LINE_STRIP,0,len(pts))
        glBindVertexArray(0)
        glDeleteVertexArrays(1,[int(vao)]); glDeleteBuffers(1,[int(vbo)])
        glUseProgram(self._mesh_p)

    # ── Background ───────────────────────────────────────────────────
    def _init_bg(self):
        q=np.array([-1,-1,0,1, 1,-1,1,1, 1,1,1,0,
                    -1,-1,0,1, 1,1,1,0, -1,1,0,0],np.float32)
        self._bg_vao=glGenVertexArrays(1); self._bg_vbo=glGenBuffers(1)
        glBindVertexArray(self._bg_vao)
        glBindBuffer(GL_ARRAY_BUFFER,self._bg_vbo)
        glBufferData(GL_ARRAY_BUFFER,q.nbytes,q.flatten(),GL_STATIC_DRAW)
        stride=4*4
        glEnableVertexAttribArray(0); glVertexAttribPointer(0,2,GL_FLOAT,GL_FALSE,stride,ctypes.c_void_p(0))
        glEnableVertexAttribArray(1); glVertexAttribPointer(1,2,GL_FLOAT,GL_FALSE,stride,ctypes.c_void_p(8))
        glBindVertexArray(0)
        self._bg_tex=glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D,self._bg_tex)
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGB,1,1,0,GL_RGB,GL_UNSIGNED_BYTE,bytes([15,15,30]))
        glBindTexture(GL_TEXTURE_2D,0)

    def _draw_bg(self):
        glDisable(GL_DEPTH_TEST)
        glUseProgram(self._bg_p)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D,self._bg_tex)
        glBindVertexArray(self._bg_vao)
        glDrawArrays(GL_TRIANGLES,0,6)
        glBindVertexArray(0)

    def _init_glfw(self):
        if not glfw.init(): raise RuntimeError("GLFW init failed")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR,3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR,3)
        glfw.window_hint(glfw.OPENGL_PROFILE,glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.SAMPLES,4)
        self._win=glfw.create_window(self.WIN_W,self.WIN_H,"✋ 3D Air Sculpting",None,None)
        if not self._win: glfw.terminate(); raise RuntimeError("Window failed")
        glfw.make_context_current(self._win)
        glfw.swap_interval(0)
        glEnable(GL_MULTISAMPLE); glEnable(GL_LINE_SMOOTH); glEnable(GL_DEPTH_TEST)
        glClearColor(0.04,0.04,0.1,1.0)
