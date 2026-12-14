"""Find a solid object inside the wrist image before ranking its exposures."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


ANALYSIS_LONG_EDGE = 560


@dataclass(frozen=True)
class Candidate:
    stamp: float
    center: np.ndarray
    area: int
    color: np.ndarray
    shape: np.ndarray
    evidence: float
    margin: float
    strong_outline: bool
    crop: tuple
    mask: np.ndarray


def candidates(bgr, stamp, roi):
    h, w = bgr.shape[:2]
    x0,y0,x1,y1 = (round(a*b) for a,b in zip(roi,(w,h,w,h)))
    crop = bgr[y0:y1,x0:x1]
    if not crop.size:
        return []
    scale = min(1.,ANALYSIS_LONG_EDGE/max(crop.shape[:2]))
    small = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else crop
    sh,sw = small.shape[:2]
    hsv = cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small,cv2.COLOR_BGR2LAB)
    hue, sat, value = cv2.split(hsv)
    belt_hue = (hue>=28)&(hue<=99)
    belt = belt_hue & (sat>=22)
    # Extend the green belt mask through the low-saturation part of a halo.
    # Preserve saturated whites: a true white body can have a large lit face.
    weak_belt = belt_hue & (sat>=10) & (value<229)
    solid = ~belt & ~weak_belt & (value>=48)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    mask = cv2.morphologyEx(cv2.morphologyEx(np.uint8(solid),cv2.MORPH_OPEN,k),cv2.MORPH_CLOSE,k)
    # Reject soft edges common around specular spots without excluding every
    # saturated white workpiece. Lab gradients include brightness and color.
    color_image = lab.astype(np.float32)
    gx = cv2.Sobel(color_image,cv2.CV_32F,1,0) / 8.
    gy = cv2.Sobel(color_image,cv2.CV_32F,0,1) / 8.
    edges = np.sqrt(np.einsum('ijk,ijk->ij',gx,gx)+np.einsum('ijk,ijk->ij',gy,gy))
    bounds = (x0, y0, x1, y1)
    result, glare = _components(mask, hsv, lab, belt, edges, bounds, stamp)
    if not glare:
        return result

    # A reflection touching the part can extend its contour to the search
    # boundary. Split bright bridges on the analysis mask, keeping native RGB.
    core = mask & np.uint8(value < 235)
    radius = max(2, round(.016 * max(sw, sh)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, kernel)
    # The removed halo can occupy part of the green surround. Require a
    # strong body outline when accepting a component from this second pass.
    recovered, _ = _components(core, hsv, lab, belt, edges, bounds, stamp, green_fraction=.15)
    return [part for part in recovered if part.strong_outline] or result


def _components(mask, hsv, lab, belt, edges, bounds, stamp, *, green_fraction=.38):
    x0,y0,x1,y1 = bounds
    sh,sw = mask.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    glare = False
    result=[]
    for i in np.argsort(-stats[1:,cv2.CC_STAT_AREA])[:22]+1:
        x,y,bw,bh,n = map(int,stats[i])
        if (n < max(50, .0016*sw*sh) or min(bw,bh)<7
                or x<2 or y<2 or x+bw>sw-2 or y+bh>sh-2
                or bw>.7*sw or bh>.85*sh or min(bw,bh)<.14*max(bw,bh)):
            continue
        block = labels[y:y+bh,x:x+bw]==i
        color = np.median(lab[y:y+bh,x:x+bw][block][::2],axis=0)
        if color[0]<54.:  # Exclude dark jaw surfaces and belt shadows.
            continue
        fill = n/(bw*bh)
        contours,_ = cv2.findContours(np.uint8(block),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        outline = max(contours,key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(outline))
        compact = min(1., cv2.contourArea(outline)/max(1.,hull_area))
        if fill<.32 or compact<.62:
            continue
        inside = cv2.erode(np.uint8(block), k,borderType=cv2.BORDER_CONSTANT,borderValue=0) != 0
        rim = block & ~inside
        boundary = edges[y:y+bh,x:x+bw][rim]
        if not boundary.size:
            continue
        distinct = float(np.mean(boundary>=9.))
        if distinct<.20:
            continue
        # A local green surround establishes that this is on the belt, rather
        # than somewhere behind the fingers. Measure it outside the contour.
        pad = max(3,round(.11*max(bw,bh)))
        a,b,c,d = max(0,x-pad),max(0,y-pad),min(sw,x+bw+pad),min(sh,y+bh+pad)
        body = labels[b:d,a:c]==i
        surround = cv2.dilate(np.uint8(body),k,iterations=min(5,pad)) != 0
        surround &= ~body
        if not surround.any() or belt[b:d,a:c][surround].mean()<green_fraction:
            continue
        perimeter = cv2.arcLength(outline,True)
        polygon = cv2.approxPolyDP(outline,.025*perimeter,True)
        rectangle = 0.
        if len(polygon)==4 and cv2.isContourConvex(polygon):
            q=polygon[:,0].astype(float)
            a0=np.roll(q,1,axis=0)-q
            a1=np.roll(q,-1,axis=0)-q
            rectangle = max(0.,1.-float(np.max(np.abs(np.sum(a0*a1,axis=1)) /
                np.maximum(1.,np.linalg.norm(a0,axis=1)*np.linalg.norm(a1,axis=1)))))
        # A long bright spot with no corners is weaker than a closed part face.
        brightness = hsv[y:y+bh,x:x+bw][block]
        clipped = float(np.mean((brightness[:,2]>=238)&(brightness[:,1]<65)))
        # A tilted reflection may look square in its axis-aligned bounding box.
        # Require a bright core and a much dimmer rim to protect narrow solid parts.
        sides = cv2.minAreaRect(outline)[1]
        if rectangle < .5 and min(sides) < .40*max(sides):
            light = hsv[y:y+bh,x:x+bw,2]
            if np.percentile(light[block],90) >= 225 and np.median(light[rim]) + 40 < np.median(light[block]):
                glare = True
                continue
        if clipped>.18 and rectangle<.5:
            aspect = min(bw,bh)/max(bw,bh)
            if aspect<.62 or (n < .025*sw*sh and clipped>.30):
                continue
        # Dim fringe shapes near the edge did not pass the visible-object
        # test in the archived scene. Still leave the center of the frame
        # and the side entry open for small, intact workpieces.
        if n < .009*sw*sh and centers[i][1] > .86*sh:
            continue
        shape = cv2.resize(np.uint8(block),(24,24),interpolation=cv2.INTER_AREA) != 0
        # Keep the separation mask for descriptors, while the native crop
        # includes the entire silhouette and thin edges with a small border.
        qa,qb,qc,qd = (x0+round(a*(x1-x0)/sw),y0+round(b*(y1-y0)/sh),
                      x0+round(c*(x1-x0)/sw),y0+round(d*(y1-y0)/sh))
        result.append(Candidate(stamp,centers[i]/[sw,sh],n,color,shape,
            (.52+.48*distinct)*compact*(.8+.20*rectangle),
            min(x,y,sw-x-bw,sh-y-bh)/min(bw,bh),
            bool(n>=.023*sw*sh and distinct>=.31 and clipped<.72 and compact>=.76),
            (qa,qb,qc,qd),body))
    return result, glare


def compatible(a,b, *, full_approach=False):
    dt = b.stamp-a.stamp
    distance = np.linalg.norm(b.center-a.center)
    if not 0. < dt or (not full_approach and dt > .50) or distance > .04+1.05*dt:
        return 0.
    if distance < .009 and not (full_approach and a.strong_outline and b.strong_outline):
        return 0.
    color = np.linalg.norm((a.color-b.color)/[70.,12.,12.])
    scale = abs(math.log(a.area/b.area))
    mask_agreement = float(np.count_nonzero(a.shape & b.shape))/max(1,np.count_nonzero(a.shape | b.shape))
    if color > 1.1 or scale > 1.0+.9*dt or mask_agreement<.46:
        return 0.
    return math.exp(-.65*color**2-.3*scale)*mask_agreement


def associate_wrist(frames, roi, *, full_approach=False, expand_outline=False):
    """Associate one workpiece across frames, or keep a uniquely clear view."""
    history = []
    for stamp, bgr in sorted(frames.items()):
        if expand_outline:
            # The wrist can move a complete silhouette across the virtual ROI
            # boundary. Restrict the center, but find its outline in the sensor.
            objects = [c for c in candidates(bgr, stamp, (0., 0., 1., 1.))
                       if roi[0] <= c.center[0] <= roi[2] and roi[1] <= c.center[1] <= roi[3]]
        else:
            objects = candidates(bgr, stamp, roi)
        history.append(objects)
    tracks = {}
    for i, objects in enumerate(history):
        for j, obj in enumerate(objects):
            for k in range(max(0,i-2),i):
                for l, prior in enumerate(history[k]):
                    match = compatible(prior,obj,full_approach=full_approach)
                    if not match:
                        continue
                    track, weight = tracks.get((k,l),([prior],0.))
                    direction = obj.center-prior.center
                    delta = prior.center-track[0].center
                    if len(track)>1 and direction@delta<-.6*np.linalg.norm(direction)*np.linalg.norm(delta):
                        continue
                    size = min(1., math.sqrt(.5*(prior.area+obj.area)/950.))
                    score = weight + match * size * (prior.evidence+obj.evidence)/2
                    if score > tracks.get((i,j),([],0.))[1]:
                        tracks[i,j] = track+[obj],score
    ranked = sorted(tracks.values(),key=lambda p:p[1],reverse=True)
    if not ranked:
        # Permit one clear native exposure if the part only enters the view
        # at the last moment; keep higher evidence requirements than a track.
        for objects in reversed(history):
            visible = [obj for obj in objects if obj.strong_outline]
            if len(visible) == 1:
                return visible
            if len(visible) > 1:
                break
        return []
    accepted, score = ranked[0]
    owner = {id(a) for a in accepted}
    if any(other > .78*score and not any(id(a) in owner for a in track) for track,other in ranked[1:]):
        return []
    return accepted


def crop_wrist(bgr, candidate):
    x,y,u,v = candidate.crop
    rgb = cv2.cvtColor(bgr[y:v,x:u],cv2.COLOR_BGR2RGB)
    mask = cv2.resize(np.uint8(candidate.mask),rgb.shape[1::-1],interpolation=cv2.INTER_NEAREST)
    return rgb, mask.astype(bool)
