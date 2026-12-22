"""Illustrative atlas motions. Y up, +Z forward. Coordinates are scene units only."""
import math
import numpy as np

X, Y, Z = np.eye(3)
HOME = {0:0, -1:90, 1:8, 2:9, 3:74, 4:13, 5:57, 6:62, 7:57, 8:53, 9:27, 10:28, 11:53}
def training_views(m):
    # Keep the near face of the plinth out of the camera path.
    if m==3:
        return (74,239,119)
    return (HOME[m],HOME[m]+145,HOME[m]-62)


def cycle_frames(m):
    return {1:96,2:96,3:96,4:144,5:192,6:96,7:168,8:168,9:120,10:96,11:108}[m]


FLOOR = {7, 8, 9, 11}
BENCH = .66


def unit(a):
    return a / max(1e-8, np.linalg.norm(a))


def hinge(start, end, forward, a=.44, b=.45):
    d = np.linalg.norm(end-start)
    line = unit(end-start)
    n = unit(forward - line * (forward @ line))
    u = (a*a-b*b+d*d) / (2*max(d, 1e-6))
    return start + line*u + n*math.sqrt(max(0, a*a-u*u))


def pose(move, t):
    # One closed cosine excursion. Unilateral drills alternate across the loop.
    v = .5-.5*math.cos(2*math.pi*t)
    u = .5-.5*math.cos(4*math.pi*t)
    p = {}
    origin, up, front, right = Y.copy(), Y, Z, X
    if move == -2:
        origin = .974*Y
    elif move == -1:
        up, front = Z, -Y
        origin = .98*Y-.145*Z
    elif move == 3:
        # Rotate the straight trunk about the toes. Hand contact never moves.
        angle = .74-.235*v
        up = Y*math.sin(angle)+Z*math.cos(angle)
        front = Z*math.sin(angle)-Y*math.cos(angle)
        origin = .14*Y-.75*Z+.91*up
    elif move == 5:
        origin = (1-.34*v)*Y-.025*Z
        up = unit(Y+Z*.105*v)
        front = unit(Z-Y*.105*v)
    elif move == 6:
        origin = (1-.43*v)*Y-.316*v*Z
        angle = .65*v
        up = math.cos(angle)*Y+math.sin(angle)*Z
        front = math.cos(angle)*Z-math.sin(angle)*Y
    elif move in (7, 11):
        angle = (.46*v if move==11 else 0.)
        up = -math.cos(angle)*Z-math.sin(angle)*Y
        front = math.cos(angle)*Y-math.sin(angle)*Z
        origin = (.106+.44*math.sin(angle))*Y+.014*Z
    elif move == 8:
        origin, up, front = .525*Y,Z,-Y
    elif move == 9:
        up=unit(X+Y*(.57-.44*v))
        right=unit(-Y+X*(.57-.44*v))
        origin=Y*(.212+.193*v)
    elif move == 10:
        origin=Y+.09*Z
    p.update(pelvis=origin, right=right, front=front, chest=origin+.4*up,
             neck=origin+.53*up,head=origin+.661*up+.019*front)
    if move==-1:
        p['head']-=.044*Y
    if move in (7,11):
        p['neck']=.128*Y-.53*Z
        p['head']=.108*Y-.673*Z
    for s, k in [(-1,'l'),(1,'r')]:
        lateral=s*right
        phase=u if s==(1 if t<.5 else -1) else 0
        other=u-phase
        sh=origin+.44*up+.202*lateral
        hip=origin-.03*up+.096*lateral
        ankle=.08*Y+s*.104*X
        sole=-Y
        toe=ankle+.178*Z-.05*Y
        palm=-lateral
        if move==-2:
            ankle+=s*.21*Z
            toe+=s*.21*Z
            if s<0:ankle+=.056*Y
        elif move==3:
            ankle=.14*Y-.75*Z+lateral*.112
            toe=ankle-.110*Y+.122*Z
            sole=unit(-Z-1.1*Y)
        elif move==4:
            ankle+=lateral*.46*phase+Y*.145*phase
            toe+=lateral*.46*phase+Y*.145*phase
        elif move==5:
            ankle+=s*.36*v*Z
            if s<0:ankle+=.10*v*Y
            toe+=s*.36*v*Z
        elif move==6:
            ankle+=.075*lateral
            toe+=.125*lateral
        elif move==10:
            ankle+=.23*Z
            toe+=.23*Z
        knee=hinge(hip,ankle,front)
        if move in (0,-1,1,2,3,10):
            knee=(hip+ankle)*.5+.018*front
        if move==7:
            # Contralateral arm extends away from the thighs, never toward them.
            a=1.31*phase
            knee=hip+.44*(math.cos(a)*Y+math.sin(a)*Z)
            ankle=knee+.45*unit(Z-.18*phase*Y)
            toe=ankle+.165*Y+.058*Z
            sole=Z
        elif move==8:
            a=math.pi*phase/2
            # The bent knee bears weight on the mat. Keep the instep at
            # its own contact height while the shin pivots about the knee.
            knee=hip-.44*(math.cos(a)*Y+math.sin(a)*Z)
            ankle=knee-.44*Z+.013*Y
            knee-=.042*math.cos(a)*Y
            toe=ankle-.17*Z-.025*Y
            sole=-Y
        elif move==9:
            knee=-.412*X+(.05 if s==1 else .16)*Y
            ankle=knee-.11*X-.42*Z
            toe=ankle-.10*Z-.12*X
            sole=-X
        elif move==11:
            ankle=lateral*.128+.08*Y+.728*Z
            knee=hinge(hip,ankle,Y)
            toe=ankle+.178*Z-.05*Y
            sh=.102*Y-.434*Z+lateral*.202
        d=unit(-Y+.13*lateral)
        elbow=sh+.298*d
        wrist=elbow+.26*unit(d+.08*Z)
        hand=wrist+.17*d
        if move==-2:
            elbow=sh+.298*unit(d-.4*s*Z)
            wrist=elbow+.26*unit(d+(.27-.55*s)*Z)
            hand=wrist+.17*unit(wrist-elbow)
        elif move in (1,2,10):
            a=1.54*v+.08 if move==1 else (.99+1.59*v)
            d=math.sin(a)*lateral-math.cos(a)*Y
            e=d if move==1 else unit(Y+lateral*(-.22+.5*v))
            elbow=sh+.297*d
            wrist=elbow+.26*e
            hand=wrist+.17*e
            palm=-Y if move==1 and v>.5 else Z
            if move==10:
                for point in [elbow,wrist,hand]:point[2]=-.008
        elif move==3:
            wrist=.681*Y+.615*Z+.235*lateral
            hand=.679*Y+.778*Z+.235*lateral
            elbow=hinge(sh,wrist,-Z+.48*lateral,.297,.26)
            palm=-Y
        elif move==5:
            elbow=sh-.24*Y+.144*Z+.085*lateral
            wrist=hip+.087*lateral+.085*Y+.071*Z
            hand=hip+.073*lateral+.09*Z
        elif move==6:
            d=unit(Z*math.sin(1.57*v)-Y*math.cos(1.57*v)+lateral*.12)
            elbow=sh+.297*d
            wrist=elbow+.26*d
            hand=wrist+.17*d
        elif move==7:
            a=other*1.44
            d=Y*math.cos(a)-Z*math.sin(a)
            elbow=sh+.297*d
            wrist=elbow+.26*d
            hand=wrist+.17*d
        elif move==8:
            a=other*math.pi/2
            d=Z*math.sin(a)-Y*math.cos(a)
            elbow=sh+.265*d
            wrist=elbow+.239*d
            hand=wrist+.16*Z-.005*Y
            palm=-Y
        elif move==9:
            if s==1:
                elbow=.441*X+.042*Y
                wrist=elbow+.254*Z-.019*Y
                hand=wrist+.163*Z-.01*Y
                palm=-Y
            else:
                elbow=sh-.271*up+.111*lateral
                wrist=hip+.093*lateral+.075*Z
                hand=wrist-.122*up
        elif move==11:
            elbow=sh+.26*Z-.057*Y+.07*lateral
            wrist=elbow+.245*Z-.021*Y
            hand=wrist+.17*Z-.004*Y
            palm=-Y
        for name,val in zip(('hip','knee','ankle','toe','elbow','wrist','hand','palm','sole','shoulder'),
                            (hip,knee,ankle,toe,elbow,wrist,hand,palm,sole,sh)):
            p[k+name]=val
    return p
