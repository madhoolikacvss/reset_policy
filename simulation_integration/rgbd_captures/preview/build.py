"""Visual-only model. Run in preview/ with the reset Python environment."""
import os
os.environ.setdefault('MUJOCO_GL','osmesa')
import cv2, mujoco as mj, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import SIMULATOR, TrainingConfig
from motor_dynamics import XL330Adapter
def vec(v):return ' '.join(f'{x:.7g}' for x in v)
# Map inner plywood edges onto the measured playing surface. Sample adjacent
# wood where the static cube and its four lines occlude the surface.
im=cv2.imread('reference.png')
y,x=np.indices((605,905),dtype=np.float32)
h=cv2.getPerspectiveTransform(np.float32([[0,0],[904,0],[904,604],[0,604]]),np.float32([[333,104],[1200,115],[1089,666],[390,645]]))
uv=cv2.perspectiveTransform(np.dstack((x,y)),h)
u,v=cv2.split(uv)
mask=np.zeros_like(x,np.uint8)
mask[((u-553)/58)**2+((v-372)/82)**2<1]=255
for a,b in [((551,345),(662,100)),((550,415),(581,660)),((340,379),(555,379)),((575,382),(1150,397))]:
 cv2.line(mask,tuple(np.int32(cv2.perspectiveTransform(np.float32([[a,b]]),np.linalg.inv(h))[0,0])),tuple(np.int32(cv2.perspectiveTransform(np.float32([[a,b]]),np.linalg.inv(h))[0,1])),255,9)
wood=cv2.remap(im,u,v,cv2.INTER_LINEAR).astype(float)
w=cv2.GaussianBlur(cv2.dilate(mask,np.ones((11,11),np.uint8)),(23,23),4)[:,:,None]/255
# For nearly horizontal strings sample wood above the line. Other
# occlusions use a bare patch below the cube or across the grain.
sx=np.where(v<280,u+33,u-30)
sy=v.copy()
band=abs(v-385)<40
sx[band]=u[band]
sy[band]-=70
patch=(u>480)&(u<621)&(v>255)&(v<477)
sx[patch]=u[patch]
sy[patch]=v[patch]*.55+305
sample=cv2.remap(im,sx.astype('float32'),sy.astype('float32'),cv2.INTER_LINEAR)
wood=wood*(1-w)+sample*w
wood*=np.clip(180/cv2.GaussianBlur(cv2.resize(wood,(91,61)).mean(2),(31,31),10),.83,1.32).repeat(10,0).repeat(10,1)[:605,:905,None]
cv2.imwrite('plywood.png',wood.clip(0,255).astype('uint8'))
parts=[]
def geom(t,p,s,col,extra=''):
 parts.append(f'<geom type="{t}" pos="{vec(p)}" size="{vec(s)}" rgba="{col} 1" {extra}/>')
def box(p,s,c):geom('box',p,s,c)
def cyl(p,r,l,c,axis=(0,0,1)):geom('cylinder',p,[r,l],c,f'zaxis="{vec(axis)}"')
def line(a,b,r,c):parts.append(f'<geom type="capsule" fromto="{vec(a)} {vec(b)}" size="{r}" rgba="{c} 1"/>')
black='.035 .049 .063'; edge='.085 .117 .14'; white='.86 .9 .94'; silver='.55 .6 .62'; red='.79 .028 .043'
box([0,1.45,.1],[3,.01,1.2],'.055 .075 .08')
box([1.7,0,.1],[.01,2,1.2],'.4 .41 .42')
box([0,0,-.81],[3,3,.02],'.35 .35 .33')
box([0,0,-.011],[.4525,.3025,.0109],'.58 .43 .295')
parts.append('<geom type="plane" size=".4525 .3025 .001" material="wood"/>')
for sign in [-1,1]:
 box([sign*.476,0,-.011],[.0235,.303,.0115],black)
 for x in [-.57,.592]:
  box([x,sign*.44,-.415],[.021,.021,.375],black)
 for j in range(2):
  y=[-.32,.4575][j]
  for k in range(2 if j else 5):
   z=y+(1 if j else -1)*.041*k
   box([.01,z,-.043],[.61,.0198,.02],black)
   for offset in [-.011,.011]:box([.01,z+offset,-.0228],[.61,.007,.0006],edge)
 for x in [-.32,.135,.37]:
  box([x,.02,-.082],[.02,.489,.02],black)
  for offset in [-.011,.011]:box([x+offset,.02,-.061],[.007,.489,.001],edge)
# Side rails sit between the cross rails, with the same top height.
for x in [-.573,.592]:
 box([x,.06875,-.043],[.02,.36875,.02],black)
 for offset in [-.011,.011]:box([x+offset,.06875,-.0228],[.007,.36875,.0006],edge)
box([-.482,.20,.001],[.037,.043,.0004],'.15 .76 .89')
for j in range(3):box([-.482+.012*j,.2,.0016],[.001,.032-j*.005,.0002],'.08 .52 .64')
# Partial robot pedestal on the near rail
cyl([.015,-.406,-.015],.088,.009,'.018 .18 .34')
cyl([.015,-.406,.001],.071,.009,silver)
cyl([.015,-.406,.034],.062,.026,white)
cyl([.015,-.406,.07],.059,.01,black)
for a in np.arange(8)*np.pi/4:cyl([.015+.066*np.cos(a),-.406+.066*np.sin(a),.012],.003,.002,black)
# Hardware X increases upward and Y rightward. The adapter already centers
# the board, so the landscape scene needs only an axis swap, no sign flip.
sim=XL330Adapter(SIMULATOR/'params.yaml',TrainingConfig().legacy_anchor_order)
anchors=sim.anchors[:, ::-1].copy()
motor1_x,motor1_y=anchors[0]
motor2_x,motor2_y=anchors[1]
center=np.array([-.223,.01,.03])
# STL dimensions are in mm. Keep the CAD geometry visual only.
assets = []
for name in ("cube", "motor_horn_big", "motor_mount_big"):
 assets.append(f'<mesh name="{name}" file="../../{name}.stl" scale=".001 .001 .001"/>')

def cad(name, pos, local_x, local_y, color):
 axes = vec([*local_x, *local_y])
 parts.append(f'<geom type="mesh" mesh="{name}" pos="{vec(pos)}" xyaxes="{axes}" '
              f'rgba="{color} 1" contype="0" conaffinity="0" mass="0"/>')

up=np.array([0.,0.,1.])
cad("cube",center-.03*up,[1,0,0],up,red)
for motor_id,(x,y) in enumerate(anchors,1):
 direction=np.array([np.sign(x),0.,0.]) if abs(x)>.4 else np.array([0.,np.sign(y),0.])
 # Local mount Y is vertical. Estimate motor seating and facing from the side views.
 loop=center+direction*.034-.021*up
 # motor2.bag, color samples 294 and 660: the mount bolt is inboard
 # of the shaft, with the wheel left of the case when facing the board.
 # Use nominal square alignment; the handheld views are perspective images.
 if motor_id in (1,2):
  radial=-direction
 else:
  radial=np.array([x,y,0.])-(loop+.006*direction)*[1,1,0]
  radial/=np.linalg.norm(radial)
 axis=np.cross(up,radial)
 rail_top=-.0222
 hub=np.array([x,y,rail_top+.036])
 base=hub-axis*.0185
 cad("motor_mount_big",base-.01405*axis-.036*up-.010*radial,axis,up,white)
 # Groove minimum is 3 mm from the CAD origin along local Y.
 cad("motor_horn_big",hub+.003*axis,up,-axis,white)
 cyl(hub+.003*axis,.002,.001,silver,axis)
 cyl(hub+.004*axis,.0009,.0002,black,axis)
 # Approximate servo case until the XL330 mesh is available.
 case=base+.007*radial
 orientation=f'xyaxes="{vec([*axis,*up])}"'
 geom("box",case,[.0115,.010,.0168],black,orientation)
 geom('box',base+.0102*up,[.007,.0002,.004],'.1 .6 .69',orientation)
 for offset in [-.008,.022]:
  cyl(base+offset*radial-.008*up,.0015,.0144,silver,axis)
 wire=case+.017*radial
 line(wire,wire+.012*radial-.018*axis-.012*up,.0013,black)
 line(wire+.012*radial-.018*axis-.012*up,wire-.071*axis-.031*up,.0013,black)
 pts=[loop+.006*(direction*np.cos(a)+np.array([0,0,np.sin(a)])) for a in np.linspace(0,2*np.pi,17)]
 for a,b in zip(pts,pts[1:]):line(a,b,.0017,red)
 start=loop+direction*.006
 radius=.020225
 # Route the displayed line over the inboard rim if it exits sideways.
 # This is a visual approximation, not a contact or friction solver.
 if motor_id in (1,2):
  side=np.sign((start-hub)@axis)
  rim=hub+side*.00325*axis+radial*.029+up*.0205
  line(start,rim,.000225,'.82 .85 .87')
  start=rim
 gap=np.linalg.norm((hub-start)[:2])
 angle=np.arctan2(hub[2]-start[2],gap)+np.arcsin(radius/np.linalg.norm(hub-start))
 contact=hub+radius*(np.cos(angle)*up+(1 if motor_id in (1,2) else -1)*np.sin(angle)*radial)
 line(start,contact,.000225,'.82 .85 .87')
xml=f'''<mujoco model="RGBD visual study"><visual><global offwidth="1920" offheight="1200"/><quality shadowsize="4096" offsamples="4"/><headlight ambient=".53 .55 .6" diffuse=".22 .22 .22" specular=".1 .1 .1"/><map znear=".002"/></visual>
<asset>{"".join(assets)}<texture name="ply" type="2d" file="plywood.png"/><material name="wood" texture="ply" texrepeat="1 1" specular=".05"/></asset>
<worldbody><light pos="-.55 .35 1.7" dir=".3 -.2 -1" diffuse=".39 .37 .34" specular=".34 .36 .38" cutoff="48" attenuation="1 0 0"/>
{chr(10).join(parts)}</worldbody></mujoco>'''
Path('scene.xml').write_text(xml)
m=mj.MjModel.from_xml_path('scene.xml');d=mj.MjData(m);mj.mj_forward(m,d)
with mj.Renderer(m,1200,1920) as renderer:
 for name,az,el,dist,target in [('mount',-35,-24,.17,[motor2_x+.0125,motor2_y-.0065,.005]),('spool',215,-20,.16,[motor2_x+.0025,motor2_y-.0055,.013]),('overview',64,-51,1.55,[0,.014,0]),('overhead',90,-90,1.43,[0,.006,0]),('motor1_top',270,-90,.155,[motor1_x-.0165,motor1_y-.0125,0]),('motor2_top',90,-90,.155,[motor2_x+.0175,motor2_y+.0125,0]),('detail',36,-21,.51,[-.346,.016,.022])]:
  cam=mj.MjvCamera();cam.azimuth=az;cam.elevation=el;cam.distance=dist;cam.lookat[:]=target
  renderer.update_scene(d,camera=cam)
  if name in ('overhead','motor1_top','motor2_top'):
   height=1.105 if name=='overhead' else .115
   for eye in renderer.scene.camera:
    eye.orthographic=True
    eye.frustum_bottom=-height/2
    eye.frustum_top=height/2
    eye.frustum_center=0
  img=renderer.render()[:,:,::-1]
  cv2.imwrite(name+'.png',img)
