"""Sakura — interactive, true-colour ASCII rendered from a living 3D tree.

Run: python qp_updated.py  # installs missing dependencies on first run
     python qp_updated.py             # high-resolution character window
     python qp_updated.py --terminal  # ANSI characters inside the terminal
Drag or use arrows to orbit. Wheel or +/- zoom. P toggles auto-orbit,
G calls a petal gust, B toggles the mountain lake scenery, Space pauses time, R grows a different tree, Esc or Q exits.
"""
from functools import lru_cache
import argparse
import math
import os
import shutil
import sys
import time
import importlib.util
import subprocess


def ensure_dependencies():
    packages = [("numpy", "numpy"), ("PIL", "pillow")]
    missing = [package for module, package in packages
               if importlib.util.find_spec(module) is None]
    if missing:
        print("Installing required packages: " + ", ".join(missing), flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit("Dependency installation failed. Run: python -m pip install numpy pillow") from exc


if __name__ == "__main__":
    ensure_dependencies()

# Small vector operations draw one frame at a time. Avoid a threaded BLAS
# launch for each dot product on machines with many cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TAU = math.tau
UP = np.array([0., 1., 0.])
LIGHT = np.array([-.74, .60, .30])
LIGHT /= np.linalg.norm(LIGHT)


def unit(v):
    return v / max(1e-9, np.linalg.norm(v))


def basis(direction):
    side = unit(np.cross(direction, UP if abs(direction[1]) < .93 else [1, 0, 0]))
    return side, np.cross(direction, side)


def normalize_rows(a):
    return a / np.maximum(1e-8, np.linalg.norm(a, axis=1, keepdims=True))


class Tree:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.parts = []
        self.spurs = []
        r = self.rng
        lean = r.uniform(-.32, .32, 2)
        trunk = self.limb(np.zeros(3), np.array([lean[0], 1., lean[1]]),
                          2.85, .46, .19, 0, 0., True)
        # Limbs emerge at staggered collars, instead of one umbrella-like fork.
        turn = r.uniform(0, TAU)
        for k, pos in enumerate([.47, .61, .69, .81, .90, 1.]):
            a = turn + k * 2.39996 + r.uniform(-.26, .26)
            rise = .28 + .18 * k + r.uniform(-.12, .14)
            direction = unit(np.array([math.cos(a), rise, math.sin(a)]))
            at = int(pos * (len(trunk)-1))
            self.fork(trunk[at], direction, r.uniform(1.9, 2.45),
                      .225 - .015*k, 1, 2.85*pos)
        for k in range(9):
            a = turn + k*TAU/9 + r.uniform(-.18,.18)
            d = np.array([math.cos(a), -.17, math.sin(a)])
            self.limb(np.array([0., .17, 0.]), d, r.uniform(.65, 1.0),
                      .14, .012, 0, 0.)
        self.flowers()
        pts, colors, birth, kind, mark = zip(*self.parts)
        self.xyz = np.concatenate(pts).astype('f')
        self.rgb = np.concatenate(colors).astype('f')
        self.birth = np.concatenate(birth).astype('f')
        self.kind = np.concatenate(kind)
        self.mark = np.concatenate(mark)
        self.tint_shadow()
        del self.parts
        self.top = float(self.xyz[:,1].max())
        radii = np.hypot(self.xyz[:, 0], self.xyz[:, 2])
        self.radius = float(np.percentile(radii, 99.8))
        self.flex = (np.maximum(self.xyz[:,1], 0.) / self.top)**1.75
        self.phase = (self.xyz[:,0]*.73 + self.xyz[:,2]*.48).astype('f')
        self.emitters = np.flatnonzero((self.kind == 1) & (self.mark % 17 == 0))

    def record(self, pts, rgb, birth, kind, mark):
        count = len(pts)
        self.parts.append((pts, np.broadcast_to(rgb, (count, 3)).copy(),
                           np.broadcast_to(birth, (count,)).copy(),
                           np.full(count, kind, 'B'), np.asarray(mark, dtype='uint16')))

    def limb(self, start, direction, length, radius, tip_radius, level, distance, trunk=False):
        r = self.rng
        steps = max(5, int(length*17))
        direction = unit(direction)
        side, across = basis(direction)
        bend = side*r.uniform(-.33,.33) + across*r.uniform(-.29,.29)
        curve = (UP*.17 if level == 1 else -UP*r.uniform(.08,.43)) if level else UP*0.
        u = np.linspace(0., 1., steps+1)
        path = (start + length*(u[:,None]*direction
                + (np.sin(np.pi*u)*.46)[:,None]*bend + u[:,None]**2*curve))
        # Rings have stable ridges along their length and transverse lenticels.
        rings = max(6, int(length*(46 if level < 3 else 23)))
        sides = max(4, int(radius*155))
        f = np.linspace(0.,1.,rings)
        centers = np.stack([np.interp(f,u,path[:,j]) for j in range(3)], axis=1)
        tangents = normalize_rows(np.gradient(centers, axis=0))
        side = normalize_rows(np.cross(tangents, across))
        other = np.cross(tangents, side)
        a = np.arange(sides)*TAU/sides
        ridge = np.cos(a*7+.7) + .45*np.sin(a*11)
        normal = np.cos(a)[None,:,None]*side[:,None,:] + np.sin(a)[None,:,None]*other[:,None,:]
        width = radius*(1-f)**1.2 + tip_radius*(1-(1-f)**1.2)
        if trunk:
            width += .21*np.exp(-f*14)
        width = width[:,None]*(1+.082*ridge)
        pts = (centers[:,None,:]+normal*width[:,:,None]).reshape(-1,3)
        lit = np.maximum(0.,normal@LIGHT)
        bark = .70 + .38*lit + .058*ridge[None,:] + r.normal(0,.06,lit.shape)
        scars = np.sin(f[:,None]*length*83 + 1.1*np.sin(a*4 + f[:,None]*9)) > .91
        bark += scars * (r.random(lit.shape)>.45)*.30
        color = np.array([151,111,97]) if level < 3 else np.array([132,91,82])
        rgb = (bark[:,:,None]*color).reshape(-1,3)
        t = .68*(distance+length*f)
        self.record(pts,rgb,np.repeat(t,sides),0,r.integers(0,65000,len(pts)))
        return path

    def fork(self, start, d, length, radius, level, dist):
        r = self.rng
        path = self.limb(start, d, length, radius, radius*.52, level, dist)
        if level >= 3:
            for f in np.linspace(.22,1., 4 if level == 3 else 6):
                idx = int(f*(len(path)-1))
                self.spurs.append((path[idx],dist+length*f))
        if level >= 5:
            return
        tangent = unit(path[-1]-path[-2])
        side, across = basis(tangent)
        spin = r.uniform(0,TAU)
        for k,f in enumerate([1., r.uniform(.53,.79), r.uniform(.29,.60)]):
            if k == 2 and r.random() < (.13 if level < 3 else .30):
                continue
            a = spin + 2.4*k
            radial = side*math.cos(a) + across*math.sin(a)
            child = unit(tangent*r.uniform(.48,.9) + radial*r.uniform(.52,1.05)
                         + UP*(.57 if level <= 2 else .19))
            idx = int(f*(len(path)-1))
            self.fork(path[idx], child, length*r.uniform(.55,.79),
                      radius*(.56 if k == 0 else .41), level+1, dist+length*f)

    def flowers(self):
        r = self.rng
        # Pedicels radiate from real twig locations. Every flower is a little
        # bowl with five notched petals, a dark calyx and golden anthers.
        sites = np.array([p for p,_ in self.spurs])
        distances = np.array([d for _,d in self.spurs])
        ids = np.repeat(np.arange(len(sites)), r.integers(2,6,len(sites)))
        n = len(ids)
        axes = normalize_rows(r.normal(size=(n,3)) + [0,.17,0])
        centers = sites[ids] + axes*r.uniform(.045,.19,(n,1))
        side = normalize_rows(np.cross(axes,np.array([.003,.999,.019])))
        across = np.cross(axes,side)
        size = r.uniform(.055,.112,(n,1))
        angle = r.uniform(0,TAU,(n,1))
        petal = np.repeat(np.arange(5),5)[None,:]
        radial = np.tile([.34,.68,.88,.85,1.0],5)[None,:]
        offset = np.tile([0.,-.27,-.22,.23,.13],5)[None,:]
        a = angle + TAU*petal/5 + offset
        tangent = np.cos(a)[:,:,None]*side[:,None,:] + np.sin(a)[:,:,None]*across[:,None,:]
        pts = centers[:,None,:] + size[:,:,None]*(tangent*radial[:,:,None]
                    + axes[:,None,:]*(.07 + .34*radial**2)[:,:,None])
        edge = np.broadcast_to(radial,(n,25))
        shade = (.86 + .18*np.maximum(0,axes@LIGHT) + r.uniform(-.07,.09,n))[:,None,None]
        color = np.array([210,107,143]) + edge[:,:,None]**1.5*np.array([41,116,88])
        color = color*shade + r.normal(0,2.8,(n,25,1))
        birth = .68*distances[ids] + 1.15 + r.uniform(0,2.0,n)
        # Each bloom opens from its centre towards its petal rims.
        self.record(pts.reshape(-1,3),color.reshape(-1,3),
                    (birth[:,None]+edge*.52).ravel(),1,r.integers(0,65000,n*25))
        self.record(centers,[202,143,115],birth,2,r.integers(0,65000,n))
        self.record((centers+sites[ids])*.5,[157,89,98],birth-.45,0,r.integers(0,65000,n))

    def tint_shadow(self):
        # Depth from the sun gives each spray a place in the canopy's shadow.
        u,v = basis(LIGHT)
        coords = np.floor(np.stack((np.einsum("ij,j->i",self.xyz,u),np.einsum("ij,j->i",self.xyz,v)),axis=1)*3.8).astype(int)
        coords -= coords.min(axis=0)
        ids = coords[:,0]+(coords[:,0].max()+1)*coords[:,1]
        depth = np.einsum("ij,j->i",self.xyz,LIGHT)
        front = np.full(ids.max()+1,-1e6,'f')
        np.maximum.at(front,ids,depth)
        shade = 1.-np.exp(-np.maximum(0,front[ids]-depth)*.88)
        self.rgb *= 1-shade[:,None]*np.array([.27,.39,.31])


# The still shore is drawn once. Each frame samples it twice: directly for the
# mountains, and through a moving wave field for the reflection in the lake.
ATLAS_W, ATLAS_H = 960, 540
WATERLINE = .705


@lru_cache(maxsize=1)
def night_shore():
    rng = np.random.default_rng(13071)
    w,h = ATLAS_W, ATLAS_H
    image = np.zeros((h,w,3),'B')
    x = np.arange(w)/w

    def terrain_noise(xx,zz,freq,seed):
        def lattice(i,j):
            k = np.sin(i*127.1+j*311.7+seed*29.3)*43758.5453
            return k-np.floor(k)
        a,b = xx*freq,zz*freq
        i,j = np.floor(a),np.floor(b)
        u,v = a-i,b-j
        u,v = u*u*(3-2*u),v*v*(3-2*v)
        return ((1-u)*lattice(i,j)+u*lattice(i+1,j))*(1-v)+((1-u)*lattice(i,j+1)+u*lattice(i+1,j+1))*v

    # A crescent-lit gibbous moon with circular crater rims and low, dark maria.
    yy,xx=np.mgrid[:h,:w]
    mx=(xx-w*.174)/(h*.079)
    my=(yy-h*.196)/(h*.079)
    rr=mx*mx+my*my
    disc=rr<1
    mz=np.sqrt(np.maximum(0,1-rr))
    litho=terrain_noise(mx,my,2.5,2)*.46+terrain_noise(mx,my,9,3)*.25
    for _ in range(60):
        cx,cy=rng.uniform(-1,1,2)
        radius=rng.uniform(.02,.17)
        distance=np.hypot(mx-cx,my-cy)/radius
        litho+=.11*np.exp(-((distance-1)*5)**2)-.13*np.exp(-distance**2*2)
    sun=np.maximum(0,-.44*mx-.39*my+.78*mz)
    moon=(.11+.89*sun)*(.66+.62*litho)
    image[disc]=np.clip(moon[disc,None]*[227,215,193],0,255).astype('B')

    # Project rows of a ridged height field from far to near. The slope normal
    # and elevation control the exposed rock and snow on each individual face.
    depth=np.linspace(0,1,235)
    X,Z=np.meshgrid(x,depth)
    warp=terrain_noise(X,Z,3.8,3)-.5
    xx=X+warp*.095+.014*np.sin(13.4*Z+6*X)
    height=np.zeros_like(X)
    for cx,cz,width,leng,peak in ((.075,.43,.19,.60,.25),(.208,.22,.14,.49,.21),(.292,.18,.17,.39,.25),
                                   (.52,.32,.20,.63,.24),(.77,.38,.14,.55,.40),
                                   (.828,.29,.11,.49,.32),(.955,.22,.17,.55,.245)):
        cone=np.maximum(0,1-np.sqrt(((xx-cx)/width)**2+((Z-cz)/leng)**2))
        height=np.maximum(height,peak*cone**.84)
    relief=np.zeros_like(X)
    for freq,weight in [(5,.084),(12,.044),(28,.023),(58,.012),(132,.005)]:
        ridged=1-abs(2*terrain_noise(xx,Z*.39,freq,17)-1)
        relief+=(ridged-.42)*weight
    height=np.maximum(0,height+relief*1.38+.012)
    dz,dx=np.gradient(height,depth,x)
    lit=np.clip((-.70*dx-.95*dz+.63)/np.sqrt(1+dx*dx+dz*dz),-.6,1)
    fine=terrain_noise(X,Z*.4,155,8)
    snow=np.clip((height-.10)*7+(lit-.32)*1.05+(fine-.5)*.64,0,1)
    rock=(np.clip(.36+.53*lit,.08,1)[...,None]*[58,84,126]+[6,10,24])
    color=rock*(1-snow[...,None])+np.array([145,164,197])*snow[...,None]*(.63+.35*lit[...,None])
    for k,z in enumerate(depth):
        top=np.clip(((.637+.056*z)-height[k])*h,0,h-1).astype(int)
        if k==0:
            bottom=np.full(w,int(.705*h))
        else:
            # Connect complete successive silhouettes (including descents), so
            # the sampled surface is watertight when a closer ridge dips away.
            bottom=previous
        lower=np.minimum(top,bottom)
        upper=np.maximum(top,bottom)
        for dy in range(int(np.max(upper-lower))+1):
            visible=lower+dy<=upper
            image[lower[visible]+dy,np.flatnonzero(visible)]=color[k,visible].clip(0,255)
        previous=top
    canvas=Image.fromarray(image)
    d=ImageDraw.Draw(canvas)
    water=int(WATERLINE*h)
    # Two forested headlands. Each conifer has a trunk and tiered branch fans.
    for layer,(base,amp,trees) in enumerate([(.681,.042,390),(.705,.024,275)]):
        top=base-amp*(.65+.36*np.sin(11*x+layer)+.25*np.cos(23*x-layer))
        top+=.004*np.sin(x*61+layer)
        edge=(top*h).astype(int)
        d.polygon([(i,int(y)) for i,y in enumerate(edge)]+[(w,water),(0,water)],
                  fill=(19,33,52) if not layer else (13,25,33))
        for _ in range(trees):
            i=int(rng.integers(w));y=edge[i]+2
            size=float(rng.uniform(2,9) if layer==0 else rng.uniform(3,12))
            tint=float(rng.uniform(.55,1.25))
            ink=tuple(int(v*tint) for v in ((42,63,81) if not layer else (35,55,60)))
            for tier in (.43,.70,1):
                root=y-size+size*tier
                d.polygon([(i,y-size+size*(tier-.53)),(i-size*.26*tier,root),
                           (i+size*.26*tier,root)],fill=ink)

    # A lakeside pagoda, with curved eaves, a finial, and warm light between columns.
    cx=int(.891*w);floor=water-3
    for tier in range(3):
        half=32-tier*6
        d.rectangle((cx-half*.62,floor-8,cx+half*.62,floor), fill=(118,65,49))
        for i in range(-2,3):
            xx=cx+i*half*.235
            d.rectangle((xx-1,floor-6,xx+1,floor-2),fill=(244,164,88))
        roof=floor-8
        polygon=[(cx-half-3,roof-3),(cx-half*.73,roof-2),(cx-half*.36,roof-5),
                 (cx,roof-12),(cx+half*.36,roof-5),(cx+half*.73,roof-2),
                 (cx+half+3,roof-3),(cx+half*.76,roof+1),(cx-half*.76,roof+1)]
        d.polygon(polygon,fill=(52,42,53))
        d.line(polygon[:7],fill=(162,132,129),width=2)
        floor-=14
    d.line((cx,floor-11,cx,floor-2),fill=(191,148,104),width=2)

    # A dark foreground island sits below the reflected shore. Reeds and stones
    # give the roots a physical bank and leave the rest of the lake visible.
    shore=.878+.045*np.sin(x*8.7+1.8)+.018*np.sin(x*26+.8)
    bank=(h*shore).astype(int)
    d.polygon([(i,int(y)) for i,y in enumerate(bank)]+[(w,h),(0,h)],fill=(2,4,6))
    for _ in range(1700):
        i=int(rng.integers(w));top=int(bank[i])
        y=int(rng.integers(top,h))
        if rng.random()<.53: y=top+int(rng.exponential(3))
        c=float(rng.uniform(.3,1))
        ink=tuple(int(v*c) for v in (55,63,61))
        length=int(rng.integers(2,7))
        d.line((i,y,i+length,y-1),fill=ink)
        if rng.random()<.17:
            d.line((i,y,i-2,y-rng.integers(3,9)),fill=(42,58,52))
    img=np.array(canvas)
    # Fourth channel distinguishes undrawn sky, shore art, open water and land.
    iy=np.arange(h)[:,None]
    material=np.where(iy>=bank[None,:],3,np.where(iy>=water,2,
                      np.where(img.max(axis=2)>0,1,0))).astype('B')
    material[disc & (material==1)] = 4  # Keep the moon round as the mountains rise.
    return np.dstack((img,material))


@lru_cache(maxsize=4)
def night_grid(cols,rows,aspect):
    y,x=np.mgrid[:rows,:cols]
    # Fit the landscape horizontally; preserve the moon's proportions within
    # the normal range of landscape window sizes.
    return (x+.5)/cols,(y+.5)/rows


def paint_night(chars,colors,cols,rows,aspect,t,yaw,growth):
    u,screen_y=night_grid(cols,rows,aspect)
    rise=.14+.86*growth
    v=WATERLINE+(screen_y-WATERLINE)/rise
    atlas=night_shore()
    drift=.009*math.sin(yaw+.14)
    px=np.clip(((u+drift)*ATLAS_W).astype(int),0,ATLAS_W-1)
    py=np.clip((v*ATLAS_H).astype(int),0,ATLAS_H-1)
    samples=atlas[py,px]
    rgb=samples[:,:,:3].astype('f')
    mat=samples[:,:,3]
    rgb[(v<0)|(v>=1)|(mat==4)] = 0
    sky=atlas[(screen_y*ATLAS_H).astype(int),px]
    moon=(sky[:,:,3]==4)&((mat==0)|(mat==4)|(v<0))
    rgb[moon]=sky[moon,:3]
    water=(mat==2)&(v>=0)&(v<1)
    if water.any():
        x=u[water];z=v[water]-WATERLINE
        phase=118*z+9*x
        waves=np.sin(phase*2.7+t*2.2)+.52*np.sin(phase*5.3-t*1.8)
        rx=np.clip(((x+drift+(.002+z*.033)*waves)*ATLAS_W).astype(int),0,ATLAS_W-1)
        ry=np.clip(((WATERLINE-z*1.52+.003*waves)*ATLAS_H).astype(int),0,ATLAS_H-1)
        reflected=atlas[ry,rx,:3]
        shine=np.clip(.5+.5*np.sin(phase*2.8+1.1*np.sin(19*x+1.3*t)+1.9*t),0,1)
        path=np.exp(-((x-.174+drift)/(.024+.28*z))**2)
        rgb[water]=reflected*(.21+.47*shine[:,None])+shine[:,None]**4*(
            np.array([23,43,66])+path[:,None]*[96,93,84])
    light=rgb[:,:,0]*.26+rgb[:,:,1]*.56+rgb[:,:,2]*.18
    ramp=np.array(list("  .,:;i+rxsoah%MW@"))
    glyph=ramp[np.minimum((np.sqrt(light/255)*len(ramp)).astype(int),len(ramp)-1)]
    glyph[water]=np.array(list("   .,_-~=+"))[np.minimum((np.sqrt(light[water]/155)*10).astype(int),9)]
    chars[:]=glyph.ravel()
    # The lake spreads from beneath the tree as the far ridges rise.
    reveal=np.clip((growth-.42*np.abs(u-.5)-.24*np.abs(screen_y-WATERLINE))*2.4,0,1)
    reveal=min(1.,1.9*math.sqrt(growth))*(.28+.72*reveal)
    dim=(.54+.27*np.abs(u-.5)*2)*reveal
    colors[:]=np.clip(rgb*dim[:,:,None],0,255).astype('B').reshape(-1,3)


def sky_lights(cols,rows,t):
    """Screen-space trajectories for starlight, a meteor and lakeside fireflies."""
    i=np.arange(126,dtype=float)+1
    x=np.mod(i*.61803399+np.sin(i*17.1)*.13,1)
    y=.012+.38*np.mod(i*.75487766+np.cos(i*9.3)*.17,1)
    pulse=.5+.5*np.sin(.69*t+i*2.1)
    out=[(int(a*cols),int(b*rows),'+' if k%27==0 else '.',int(44+57*v),
          int(55+59*v),int(81+69*v)) for k,(a,b,v) in enumerate(zip(x,y,pulse))]
    phase=(t+1.0)%15.5
    if phase<1.9:
        for j in range(20):
            u=phase/1.9-j*.009
            if u<0:continue
            a=.58+.35*u;b=.042+.233*u
            val=(1-j/20)**1.8
            out.append((int(a*cols),int(b*rows),'*' if j==0 else '.',
                        int(219*val),int(221*val),int(246*val)))
    for k in range(33):
        a=(k*.61803399+.021*math.sin(t*.38+k))%1
        b=.73+.15*math.sin(k*13.7)+.019*math.sin(t*.66+k*3)
        pulse=max(0,math.sin(t*1.3+k*7.7))**3
        if pulse>.13:
            out.append((int(a*cols),int(b*rows),'*' if pulse>.83 else '.',
                        int(237*pulse),int(161*pulse),int(69*pulse)))
    return out


def close_petals(cols,rows,t,wind):
    """A few petals pass close to the camera, turning from a cup to a sliver."""
    for i in range(16):
        period=8.8+(i%5)*1.09
        u=(t/period+i*.61803399)%1
        depth=(i*.75487766+.14)%1
        x=(-.13+1.28*u+.045*math.sin(8*u+i))*cols
        y=(-.07+.86*((i*.381966)%1)+.21*u+.060*math.sin(9*u+i))*rows
        if not (-9<x<cols+9 and -6<y<rows+6):
            continue
        spin=t*(1.5+.9*depth)+i*2.9
        scale=max(.4,rows/115)*(.55+1.5*depth)
        wide=(.38+1.05*abs(math.cos(spin)))*scale
        tilt=.8*math.sin(spin*.55)
        radius=math.ceil(2.4*scale)
        for dy in range(-radius,radius+1):
            for dx in range(-radius*2,radius*2+1):
                a=(dx*.56*math.cos(tilt)+dy*math.sin(tilt))/wide
                b=(-dx*.56*math.sin(tilt)+dy*math.cos(tilt))/scale
                # Taper the base, with a small notch on the opposing rim.
                if abs(b)>=1: continue
                edge=(a/(.85+.21*b))**2+b*b
                if edge>=1 or (b>.72 and abs(a)<.17): continue
                xx,yy=int(x)+dx,int(y)+dy
                if not (0<=xx<cols and 0<=yy<rows): continue
                rim=max(0,1-edge)
                tint=.51+.34*rim+.12*math.cos(spin)+.05*wind
                glyph="'" if edge>.76 else (';' if abs(a)<.23 else 'c')
                yield yy*cols+xx,glyph,(int(251*tint),int((139+60*b)*tint),int((202+25*b)*tint))


class Scene:
    def __init__(self,seed=27):
        self.yaw = -.14
        self.pitch = .08
        self.zoom = 1.
        self.scenery = True
        self.spin = True
        self.paused = False
        self.air = []
        self.landed = []
        self.carry = 0.
        self.gust_time = 0.
        self.regrow(seed)

    def regrow(self,seed=None):
        self.tree = Tree(seed)
        self.age = 0.
        self.paused = False
        self.duration = max(.1,float(self.tree.birth.max()))
        self.framing_points = self.tree.xyz[::max(1,len(self.tree.xyz)//6000)]
        self.air.clear()
        self.landed.clear()
        self.carry = 0.
        self.gust_time = 0.

    def tick(self,dt,drag=False):
        if self.paused:
            return
        dt = min(dt,.1)
        self.age += dt
        self.gust_time = max(0,self.gust_time-dt)
        if self.spin and not drag:
            self.yaw += .030*dt
        gust = self.wind()
        self.carry += dt*(10 + 145*gust) if self.age > 5 else 0
        r = self.tree.rng
        while self.carry >= 1:
            self.carry -= 1
            i = int(r.choice(self.tree.emitters))
            if self.tree.birth[i] > self.age:
                continue
            x,y,z = self.tree.xyz[i]
            s = self.sway(self.tree.phase[i],self.tree.flex[i])
            self.air.append([x+s,y,z+.47*s,r.uniform(0,TAU),r.uniform(.38,.71),0.])
        alive = []
        for p in self.air:
            p[5] += dt
            flutter = p[3]+p[5]*3.7
            p[0] += dt*(.24 + 2.5*gust + (.23+.82*gust)*math.sin(flutter))
            p[1] -= dt*(p[4]*(.91+.26*math.cos(flutter))-gust*(.66+1.12*math.sin(flutter*.63)))
            p[2] += dt*(.11 + (.28+1.5*gust)*math.cos(flutter*.83))
            if p[1] > .018:
                alive.append(p)
            else:
                self.landed.append((p[0],.018,p[2],p[3]))
        self.air = alive
        self.landed = self.landed[-480:]

    def ribbon(self):
        """A travelling spiral of loose petals, depth-tested against the canopy."""
        phase=self.burst()
        if not 0<phase<1 or self.age<6:
            return np.empty((0,5))
        i=np.arange(410)
        tail=(i*.61803398875)%1
        strand=(i%3)-1
        lead=1.38*phase-tail*.53
        keep=(lead>0)&(lead<1)
        u=lead[keep];j=i[keep];tail=tail[keep];strand=strand[keep]
        grain=np.sin(j*21.357)
        angle=8.9*u+self.age*.28+.21*strand+.12*grain
        radius=self.tree.radius*(.27+.66*u+.045*np.sin(9*u+strand))
        x=radius*np.cos(angle)+.19*np.sin(j*2.404)
        z=radius*np.sin(angle)+.17*np.sin(j*15.37)
        y=self.tree.top*(.22+.63*u)+.19*strand+.16*grain
        weight=np.sqrt(np.maximum(0,np.sin(np.pi*u)))*(.93-.48*tail)
        return np.column_stack((x,y,z,angle+j,weight))

    def burst(self):
        if self.gust_time>0:
            return 1-self.gust_time/4.8
        return ((self.age+5)%14)/4.8

    def wind(self):
        phase=self.burst()
        natural=math.sin(math.pi*phase)**2 if 0<phase<1 and self.age>5 else .03
        manual = math.sin(math.pi*self.gust_time/4.8)**.7 if self.gust_time>0 else 0.
        return max(natural,manual)

    def sway(self,phase,flex):
        return (.23*self.wind() + (.055+.135*self.wind())*np.sin(self.age*1.25 + phase*.38)
                + .026*np.sin(self.age*2.23 + phase))*flex

    def frame(self,cols,rows,aspect):
        tree = self.tree
        progress=min(1.,self.age/self.duration)
        growth=progress*progress*(3-2*progress)
        cosine,sine=math.cos(self.yaw),math.sin(self.yaw)
        cp,sp=math.cos(self.pitch),math.sin(self.pitch)
        pivot=tree.top*.45
        # Fit the actual projected crown. A wide or leaning tree gets its own
        # centre, and the same framing works when the user orbits or resizes.
        x,y,z=self.framing_points.T
        sideways=x*cosine+z*sine
        deep=-x*sine+z*cosine
        norm=20/(20+deep*cp-(y-pivot)*sp)
        horizontal=sideways*norm/aspect
        vertical=((y-pivot)*cp+deep*sp)*norm
        left,right=horizontal.min(),horizontal.max()
        floor,top=vertical.min(),vertical.max()
        fit=min(.94*cols/max(.1,right-left),.935*rows/max(.1,top-floor))
        scale=fit*(.74+.26*growth)*self.zoom
        focal=20*scale
        cx=cols*.5-(left+right)*.5*scale*growth
        # Initially anchor the roots. Ease the centre of attention upward as
        # the canopy opens; manual zoom stays centred on the mature tree.
        cy=(1-growth)*(rows*.92+floor*scale)+growth*(rows*.5+(top+floor)*.5*scale)

        def project(x,y,z):
            lateral = x*cosine + z*sine
            deep = -x*sine + z*cosine
            dy = y-pivot
            depth = 20 + deep*cp - dy*sp
            factor = focal / np.maximum(2,depth)
            return cx+lateral*factor/aspect, cy-(dy*cp+deep*sp)*factor, depth

        chars = np.full(cols*rows,' ',dtype='U1')
        colors = np.zeros((cols*rows,3),'B')
        if self.scenery:
            paint_night(chars,colors,cols,rows,aspect,self.age,self.yaw,growth)
            for xx,yy,glyph,r,g,b in sky_lights(cols,rows,self.age):
                if 0<=xx<cols and 0<=yy<rows:
                    j=yy*cols+xx
                    if yy>rows*.5 or chars[j]==' ':
                        chars[j]=glyph
                        colors[j]=(r*.58*growth,g*.58*growth,b*.58*growth)
        sway = self.sway(tree.phase,tree.flex)
        x,y,z = tree.xyz.T
        sx,sy,d = project(x+sway,y,z+.47*sway)
        ix,iy = np.floor(sx).astype('i'),np.floor(sy).astype('i')
        valid = ((tree.birth<=self.age)&(d>2)&(ix>=0)&(ix<cols)&(iy>=0)&(iy<rows)&(y>=-.03))
        idx = np.flatnonzero(valid)
        cells = iy[idx]*cols+ix[idx]
        # Each cell takes its nearest sample; write only from that sample.
        db = np.full(rows*cols,np.inf,'f')
        np.minimum.at(db,cells,d[idx])
        front = d[idx]<=db[cells]
        vis = idx[front]
        cells = cells[front]
        k = tree.kind[vis]
        rgb = tree.rgb[vis].copy()
        blossom = k==1
        # Warm shadows at first opening fade into the mature blossom colour.
        opening = np.clip(1-(self.age-tree.birth[vis])*1.1,0,1)
        rgb[:,1] *= 1.-.28*opening*blossom
        rgb[:,2] *= 1.-.14*opening*blossom
        intensity = rgb[:,0]*.28 + rgb[:,1]*.54 + rgb[:,2]*.18
        wood = np.array(list("!|itjfxzwh%#M"))
        flower = np.array(list(":+*crsaoeS8%"))
        marks = tree.mark[vis]
        grain = 1.2 + 1.3*np.sin(tree.xyz[vis,0]*15.1 + tree.xyz[vis,1]*13.7)
        wi = np.clip((intensity-45)*.10+grain,0,len(wood)-1).astype(int)
        fi = np.clip((intensity-110)*.076+grain*.65,0,len(flower)-1).astype(int)
        c = np.where(blossom,flower[fi],wood[wi])
        # Continuous runs of lettering follow the horizontal highlight bands.
        xx,yy = cells%cols,cells//cols
        phrase = blossom & (intensity>162) & ((yy%7==2)|(yy%7==3))
        letters = np.array(list("sakura bloom let it bloom "))
        c[phrase] = letters[(xx[phrase]+(yy[phrase]//3)*7)%len(letters)]
        c[k==2] = '*'
        chars[cells] = c
        if self.wind()>.03:
            wave=(.5+.5*np.cos(tree.phase[vis]*1.2-tree.xyz[vis,1]*1.4+self.age*2.4))**6
            rgb[blossom]+=wave[blossom,None]*self.wind()*[60,44,55]
        rgb[blossom,1] *= .84
        colors[cells] = np.clip(rgb*1.12,0,255).astype('B')
        if self.air or self.landed:
            loose = [(p[0],p[1],p[2],p[3]+p[5]*4) for p in self.air]
            pts = np.asarray(self.landed+loose)
            sx,sy,depth = project(*pts[:,:3].T)
            for i in np.argsort(depth)[::-1]:
                xx,yy = int(math.floor(sx[i])),int(math.floor(sy[i]))
                if not (0<=xx<cols and 0<=yy<rows):
                    continue
                j = yy*cols+xx
                if depth[i] >= db[j]:
                    continue
                db[j]=depth[i]
                angle = math.sin(pts[i,3])
                grounded = i<len(self.landed)
                chars[j] = ',' if grounded else ("'" if angle<-.4 else '~' if angle>.4 else ',')
                colors[j] = (152,107,119) if grounded else (247,197+int(15*angle),209)
        ribbon=self.ribbon()
        if len(ribbon):
            xx,yy,depth=project(*ribbon[:,:3].T)
            for i in np.argsort(depth)[::-1]:
                u,v=math.floor(xx[i]),math.floor(yy[i])
                if 0<=u<cols and 0<=v<rows:
                    j=v*cols+u
                    if depth[i]<db[j]:
                        spin=math.sin(ribbon[i,3]+self.age*3.4)
                        chars[j]="'" if spin<-.4 else ('~' if spin>.5 else ',')
                        colors[j]=np.array([255,176+44*spin,214+28*spin])*ribbon[i,4]
                        db[j]=depth[i]
        if self.age>7:
            for j,glyph,color in close_petals(cols,rows,self.age,self.wind()):
                chars[j]=glyph
                colors[j]=color
        return chars.reshape(rows,cols),colors.reshape(rows,cols,3)


def get_font(size):
    for name in ('consolab.ttf','DejaVuSansMono-Bold.ttf','Menlo.ttc','cour.ttf'):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class FontRenderer:
    def __init__(self,size=10):
        font = get_font(size)
        self.w = max(3,round(font.getlength("M")))
        self.h = size+1
        self.masks = np.zeros((128,self.h,self.w),'B')
        for code in range(32,127):
            tile = Image.new('L',(self.w,self.h))
            draw = ImageDraw.Draw(tile)
            draw.text((0,-1),chr(code),font=font,fill=255,stroke_width=0)
            self.masks[code] = np.asarray(tile)
        # Antialias the strokes while keeping unmarked pixels exactly black.
        alpha = np.arange(256,dtype='f')[:,None]/255
        val = np.arange(256,dtype='f')[None,:]
        self.ink = ((alpha**.58)*val).astype('B')

    def image(self,scene,width,height):
        cols,rows = max(12,width//self.w),max(8,height//self.h)
        ch,rgb = scene.frame(cols,rows,self.w/self.h)
        codes = ch.astype('S1').view('B')
        mask = self.masks[codes]
        img = self.ink[mask[...,None],rgb[:,:,None,None,:]]
        img = img.transpose(0,2,1,3,4).reshape(rows*self.h,cols*self.w,3)
        return Image.fromarray(img)


def command(scene,key):
    if key in ('q','escape'):
        return False
    if key=='r':
        scene.regrow()
    elif key=='g':
        scene.paused=False
        scene.gust_time=4.8
    elif key=='b':
        scene.scenery = not scene.scenery
    elif key=='p':
        scene.spin = not scene.spin
    elif key=='space':
        scene.paused = not scene.paused
    elif key in ('+','=','plus','equal','-','minus'):
        scene.zoom = float(np.clip(scene.zoom*(1.10 if key not in ('-','minus') else 1/1.10),.5,3.8))
    elif key in ('left','right','a','d'):
        scene.yaw += -.10 if key in ('left','a') else .10
    elif key in ('up','down','w','s'):
        scene.pitch = float(np.clip(scene.pitch+(.055 if key in ('up','w') else -.055),-.20,.58))
    return True


def window(scene,size):
    import tkinter as tk
    from PIL import ImageTk
    root = tk.Tk()
    root.title('Sakura  |  Drag to orbit   ·   Scroll to zoom   ·   R to regrow   ·   G for wind   ·   B for scenery   ·   P to hold camera   ·   Space to pause')
    width = min(1920,root.winfo_screenwidth()-30)
    height = min(1080,root.winfo_screenheight()-80)
    root.geometry(f'{width}x{height}')
    canvas = tk.Canvas(root,background='black',highlightthickness=0)
    canvas.pack(fill='both',expand=True)
    item = canvas.create_image(0,0,anchor='nw')
    drawer = FontRenderer(size)
    last = time.perf_counter()
    anchor = None

    def press(e):
        nonlocal anchor
        anchor = (e.x,e.y)

    def drag(e):
        nonlocal anchor
        if anchor:
            scene.yaw += (e.x-anchor[0])*.006
            scene.pitch = float(np.clip(scene.pitch+(e.y-anchor[1])*.003,-.20,.58))
        anchor = (e.x,e.y)

    def release(_):
        nonlocal anchor
        anchor = None

    def wheel(e):
        command(scene,'+' if getattr(e,'num',None)==4 or e.delta>0 else '-')

    def frame():
        nonlocal last
        now = time.perf_counter()
        scene.tick(now-last,anchor is not None)
        last = now
        w,h = canvas.winfo_width(),canvas.winfo_height()
        if w>=100 and h>=100:
            image = drawer.image(scene,w,h)
            canvas.photo = ImageTk.PhotoImage(image)
            canvas.itemconfig(item,image=canvas.photo)
        root.after(max(1,int(1000/30-1000*(time.perf_counter()-now))),frame)

    root.bind('<KeyPress>',lambda e: None if command(scene,e.keysym.lower()) else root.destroy())
    canvas.bind('<ButtonPress-1>',press)
    canvas.bind('<B1-Motion>',drag)
    canvas.bind('<ButtonRelease-1>',release)
    for event in ('<MouseWheel>','<Button-4>','<Button-5>'):
        canvas.bind(event,wheel)
    root.after(25,frame)
    root.mainloop()


class TerminalKeys:
    def __enter__(self):
        if os.name=='nt':
            import ctypes
            import msvcrt
            from ctypes import wintypes
            self.lib = ctypes.windll.kernel32
            self.handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdout.fileno()))
            self.mode = wintypes.DWORD()
            if not self.lib.GetConsoleMode(self.handle,ctypes.byref(self.mode)):
                raise RuntimeError('Open Windows Terminal or use the default window mode.')
            if not self.lib.SetConsoleMode(self.handle,self.mode.value|4):
                raise RuntimeError('This console does not support ANSI colour.')
        else:
            import termios,tty
            self.mode = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        sys.stdout.write('\033[?1049h\033[?25l\033[48;2;0;0;0m\033[2J')
        sys.stdout.flush()
        return self

    def read(self):
        if os.name=='nt':
            import msvcrt
            if not msvcrt.kbhit():
                return ''
            key = msvcrt.getwch()
            if key in ('\x00','\xe0'):
                return {'K':'left','M':'right','H':'up','P':'down'}.get(msvcrt.getwch(),'')
        else:
            import select
            if not select.select([sys.stdin],[],[],0)[0]:
                return ''
            key = os.read(sys.stdin.fileno(),32).decode(errors='ignore')
            if key.startswith('\x1b['):
                return {'A':'up','B':'down','C':'right','D':'left'}.get(key[2:3],'')
        return {' ':'space','\x1b':'escape','\x03':'q'}.get(key,key.lower())

    def __exit__(self,*exc):
        sys.stdout.write('\033[0m\033[?25h\033[?1049l')
        sys.stdout.flush()
        if os.name=='nt':
            self.lib.SetConsoleMode(self.handle,self.mode.value)
        else:
            import termios
            termios.tcsetattr(sys.stdin,termios.TCSADRAIN,self.mode)


def terminal(scene):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit('Run --terminal in an interactive terminal.')
    last = time.perf_counter()
    with TerminalKeys() as keys:
        while command(scene,keys.read()):
            now = time.perf_counter()
            scene.tick(now-last)
            last = now
            width,height = shutil.get_terminal_size()
            if width<12 or height<6:
                time.sleep(.1)
                continue
            chars,rgb = scene.frame(width-1,height-1,.48)
            # Group adjacent colours. Absolute row placement prevents scroll.
            lines = []
            for row,(c,ink) in enumerate(zip(chars,rgb),1):
                lines.append(f'\033[{row};1H')
                old = None
                for char,col in zip(c,ink):
                    color = tuple((col>>3)<<3)
                    if color != old:
                        lines.append('\033[38;2;%d;%d;%dm'%color)
                        old = color
                    lines.append(char)
            sys.stdout.write(''.join(lines))
            sys.stdout.flush()
            time.sleep(max(0,1/24-(time.perf_counter()-now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--terminal',action='store_true',help='draw into this ANSI terminal')
    parser.add_argument('--seed',type=int,default=27,help='repeat a tree shape')
    parser.add_argument('--grow',action='store_true',help='start from the roots (default)')
    parser.add_argument('--font-size',type=int,choices=range(7,23),default=8,metavar='7..22')
    args = parser.parse_args()
    scene = Scene(args.seed)
    if args.grow:
        scene.age = 0.
    if args.terminal:
        try:
            terminal(scene)
        except KeyboardInterrupt:
            pass
    else:
        window(scene,args.font_size)


if __name__ == '__main__':
    main()
