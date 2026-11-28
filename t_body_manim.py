"""
T-shaped rigid body: Manim presentation animation for the intermediate-axis theorem.
Manim Community Edition 0.22+

Render:
  ./.venv/bin/python -m manim -pql t_body_manim.py TBodyIntermediateAxis
  ./.venv/bin/python -m manim -pqh t_body_manim.py TBodyIntermediateAxis

This is the cinematic/rendered companion. For live sliders, use t_body_interactive.html.
"""
from manim import *
import numpy as np

# Uniform-density T made from two non-overlapping cuboids in the x-y plane.
LX, LY, T = 4.0, 3.0, 0.30
DEPTH = T
m_cross = LX*T*DEPTH
m_stem = T*LY*DEPTH
y_stem = -(T/2 + LY/2)
y_com = (m_cross*0 + m_stem*y_stem)/(m_cross+m_stem)

def cuboid_inertia(m, dx, dy, dz, yc):
    shift = yc-y_com
    return np.array([
        m*(dy**2+dz**2)/12 + m*shift**2,
        m*(dx**2+dz**2)/12,
        m*(dx**2+dy**2)/12 + m*shift**2
    ])

I_BODY = cuboid_inertia(m_cross,LX,T,DEPTH,0) + cuboid_inertia(m_stem,T,LY,DEPTH,y_stem)
IX,IY,IZ = I_BODY

def qmul(a,b):
    aw,ax,ay,az=a; bw,bx,by,bz=b
    return np.array([aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw])

def qmat(q):
    q=q/np.linalg.norm(q); w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def deriv(s):
    wx,wy,wz=s[:3]; q=s[3:]
    dw=np.array([((IY-IZ)/IX)*wy*wz,
                 ((IZ-IX)/IY)*wz*wx,
                 ((IX-IY)/IZ)*wx*wy])
    dq=.5*qmul(q,np.array([0.,wx,wy,wz]))
    return np.r_[dw,dq]

def rk4(s,h):
    k1=deriv(s); k2=deriv(s+h*k1/2); k3=deriv(s+h*k2/2); k4=deriv(s+h*k3)
    out=s+h*(k1+2*k2+2*k3+k4)/6
    out[3:]/=np.linalg.norm(out[3:])
    return out

def make_t_body():
    # Geometry is translated so the combined centre of mass is at the origin.
    cross=Prism(dimensions=[LX,T,DEPTH],fill_color=ORANGE,fill_opacity=1,stroke_color=WHITE)
    cross.move_to([0,-y_com,0])
    stem=Prism(dimensions=[T,LY,DEPTH],fill_color=BLUE_D,fill_opacity=1,stroke_color=WHITE)
    stem.move_to([0,y_stem-y_com,0])
    body=VGroup(cross,stem)
    # Principal axes attached to the rigid body: x red, y green, z blue.
    body.add(Arrow3D([-2.5,0,0],[2.5,0,0],color=RED))
    body.add(Arrow3D([0,-2.4,0],[0,2.4,0],color=GREEN))
    body.add(Arrow3D([0,0,-1.4],[0,0,1.4],color=BLUE))
    return body

class TBodyIntermediateAxis(ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=68*DEGREES,theta=-48*DEGREES,zoom=.95)
        axes=ThreeDAxes(x_range=[-3,3,1],y_range=[-3,3,1],z_range=[-3,3,1],
                        x_length=6,y_length=6,z_length=5).set_opacity(.25)
        self.add(axes)
        body=make_t_body()
        self.add(body)

        # For these dimensions, I_y < I_x < I_z, so x is the intermediate axis.
        # Spin mainly about x, with small y and z perturbations.
        state=np.r_[np.array([3.0,.12,.08]),np.array([1.,0.,0.,0.])]
        title=Text("T-shaped rigid body — intermediate-axis instability",font_size=27,color=YELLOW).to_corner(UL)
        vals=MathTex(rf"I_x={IX:.3f},\quad I_y={IY:.3f},\quad I_z={IZ:.3f}",font_size=26).to_corner(UR)
        axes_note=VGroup(Text("x: intermediate",font_size=18,color=RED),
                         Text("y: minimum",font_size=18,color=GREEN),
                         Text("z: maximum",font_size=18,color=BLUE)).arrange(DOWN,aligned_edge=LEFT).to_corner(DL)
        self.add_fixed_in_frame_mobjects(title,vals,axes_note)

        def update(mob,dt):
            remaining=max(0.,dt)
            while remaining>1e-12:
                h=min(1/500,remaining)
                old=qmat(state[3:])
                state[:]=rk4(state,h)
                new=qmat(state[3:])
                mob.apply_matrix(new@old.T)
                remaining-=h
        body.add_updater(update)
        self.wait(12)
        body.remove_updater(update)

        note=Text("A small perturbation grows: the body repeatedly flips.",font_size=22,color=YELLOW).to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(note)
        self.wait(2)
