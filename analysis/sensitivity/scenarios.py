"""Hypothetical geometry directions, not measurements, bounds or probabilities."""
import numpy as np
from bootstrap import rg

MODES={
 'shared_z':'Both panels shift vertically by amplitude; completed +/-1.5-ft reference cases reused.',
 'differential_z':'3BL +amplitude/2 vertically; 4BL -amplitude/2. Amplitude is the change in 3BL-minus-4BL separation.',
 '3BL_z':'3BL shifts vertically by amplitude; 4BL stays fixed.',
 '4BL_z':'4BL shifts vertically by amplitude; 3BL stays fixed.',
 '3BL_slope_z':'Linear vertical change from -amplitude/2 at H1 to +amplitude/2 at H3 of 3BL; H2 follows station distance.',
 '4BL_slope_z':'Same H1-to-H3 vertical difference change on 4BL.',
 '3BL_H2_z':'3BL H2 moves vertically by amplitude; H1/H3 fixed; adjacent segment endpoints follow this node.',
 '4BL_H2_z':'4BL H2 moves vertically by amplitude; H1/H3 fixed.',
 '3BL_transverse':'3BL translates in its horizontal normal direction (positive x component), amplitude ft.',
 '4BL_transverse':'4BL translates in its horizontal normal direction (positive x component), amplitude ft.',
 '3BL_along':'3BL translates toward the pivot along its horizontal truss direction, amplitude ft.',
 '4BL_along':'4BL translates toward the pivot along its horizontal truss direction, amplitude ft.',
}

def geometry(mode,amplitude):
    nn={p:rg.nodes(p).copy() for p in ['3BL','4BL']}
    if mode=='shared_z':
        for n in nn.values():n[:,2]+=amplitude
    elif mode=='differential_z':
        nn['3BL'][:,2]+=amplitude/2;nn['4BL'][:,2]-=amplitude/2
    else:
        panel,kind=mode.split('_',1);n=nn[panel]
        if kind=='z':n[:,2]+=amplitude
        elif kind=='slope_z':
            s=np.r_[0,np.cumsum(rg.PROFILES[panel]['lengths'][1:])]
            n[:,2]+=amplitude*(s/s[2]-.5)
        elif kind=='H2_z':n[1,2]+=amplitude
        else:
            direction=n[2]-n[1];direction[2]=0;direction/=np.linalg.norm(direction)
            if kind=='transverse':
                direction=np.cross(direction,[0,0,1])
                if direction[0]<0:direction=-direction
            n+=amplitude*direction
    anchors=np.vstack([nn['3BL'][[2,1,0]],nn['4BL'][[2,1,0]]])
    ends=nn['3BL'][[1,2]];v=ends[1]-ends[0];normal=np.cross(v,[0,0,1]);normal/=np.linalg.norm(normal)
    if normal[0]<0:normal=-normal
    strands=np.array([ends+normal*a+[0,0,b] for a,b in [(1.5,1.5),(-1.5,1.5),(1.5,-1.5),(-1.5,-1.5)]])
    return anchors,strands,nn

def case_id(mode,amp):return mode+'_'+('p' if amp>=0 else 'm')+f'{abs(amp):g}'.replace('.','d')
