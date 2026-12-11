"""Dimension transcription from record sheets; conditional geometry, not an as-built survey."""
from pathlib import Path
import json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT/'project'
DATA = PROJECT/'data/reconstruction'
SOURCE = ROOT/'sources/ty_france_measured_geometry_packet'
FIELD_ELEVATION_FT = 601.0
HOME_PDF_PT = np.array([1441.91,928.35])
PLAN_PT_PER_FT = 2.25
OBSERVED = np.array([[956,80],[1150,473],[1277,730],[104,294],[317,638],[463,874]],float)

def dim(ft,inch=0,numerator=0,denominator=1):
    return ft+(inch+numerator/denominator)/12

PROFILES = {
 '2BL': dict(sheet='s602b.pdf', bearing=[1604.98,1802.55], angle=83.2811653864, baseline=dim(773,8),
    lengths=[dim(88,9,27,32),dim(80,4,29,32),dim(82,0,27,32),dim(81,11,3,4),dim(80,1,59,64),dim(80,1,31,64)],
    rises=[dim(3,4,1,4),dim(6,1,43,64),dim(8,5,45,64),dim(9,8,7,32),dim(8,9,15,16),dim(5,5,27,32)]),
 '3BL': dict(sheet='s603b.pdf', bearing=[1912.82,1702.49], angle=69.8503591235, baseline=dim(756,8),
    lengths=[dim(86,10,1,16),dim(78,2,15,16),dim(79,10,21,32),dim(79,8,59,64),dim(78,5,5,16),dim(77,9,27,64)],
    rises=[dim(3,2,17,64),dim(6,0,15,32),dim(8,3,35,64),dim(9,4,9,64),dim(8,3,47,64),dim(4,11,7,32)]),
 '4BL': dict(sheet='s604b.pdf', bearing=[2181.90,1544.60], angle=56.4313103262, baseline=740.,
    lengths=[dim(87,10,11,64),dim(75,8,59,64),dim(75,9,35,64),dim(75,9,49,64),dim(75,9,35,64),dim(75,8,59,64)],
    rises=[dim(4,10,3,4),dim(8,1,15,16),dim(9,9,35,64),dim(9,9,35,64),dim(8,1,15,16),dim(4,10,3,4)])
}

def nodes(name, include_bearing=False):
    p=PROFILES[name]; b=(np.array(p['bearing'])-HOME_PDF_PT)*[-1,1]/PLAN_PT_PER_FT
    a=np.deg2rad(p['angle']); along=np.array([np.cos(a),-np.sin(a)])
    xy=b+np.cumsum(p['lengths'])[:,None]*along
    z=p['baseline']-FIELD_ELEVATION_FT+np.array(p['rises'])
    xyz=np.c_[xy,z]
    return np.vstack([np.r_[b,p['baseline']-FIELD_ELEVATION_FT],xyz]) if include_bearing else xyz

def anchors(offset=0):
    xyz=np.vstack([nodes('3BL')[[2,1,0]],nodes('4BL')[[2,1,0]]]);xyz[:,2]+=offset
    return xyz

def strands(offset=0, member='3BL', indices=(1,2)):
    ends=nodes(member)[list(indices)].copy();ends[:,2]+=offset
    axis=ends[1]-ends[0];normal=np.cross(axis,[0,0,1]);normal/=np.linalg.norm(normal)
    if normal[0]<0:normal=-normal
    return np.array([ends+normal*a+[0,0,b] for a,b in [(1.5,1.5),(-1.5,1.5),(1.5,-1.5),(-1.5,-1.5)]])

def write_record():
    source_files=['structural_core/s207.pdf','structural_core/s603b.pdf','structural_core/s604b.pdf','structural_core/s682.pdf','architectural_plt/A3-12-Layout1.PLT','architectural_plt/A3-15-Layout1.PLT']
    out={'status':'candidate_geometry_pending_registration_and_contact_review','units':'feet','field_elevation_drawing_ft':601.,'world_axes':{'origin':'back tip of home plate','x':'right field','y':'center field','z':'up'},'plan_registration':{'home_pdf_point':HOME_PDF_PT.tolist(),'pdf_points_per_foot':2.25,'scale_basis':'S207 printed 1/32 inch = 1 foot; checked against dimensioned plan','xy_conversion':'(pdf_xy - home_pdf_xy) * [-1,+1] / 2.25'},'source_hashes':{p:hashlib.sha256((SOURCE/p).read_bytes()).hexdigest() for p in source_files},'profiles':PROFILES,'nodes':{k:nodes(k).tolist() for k in PROFILES},'new_structural_annotations':{'frame':368,'native_image_size':[1920,1080],'feature':'visible saddle assembly center, not ball','pixels':OBSERVED.tolist(),'node_order':['3BL_H3','3BL_H2','3BL_H1','4BL_H3','4BL_H2','4BL_H1'],'nominal_error_scale_px':5,'error_scale_is_assumption':True},'contact_geometry_caveats':['Single elevation profile interpreted as cable-group center; member-specific confirmation remains required.','S682 saddle arrangement has 3-foot separation in both directions.','4-inch cable diameter is nominal Arup information, not a member-specific measured diameter.','Straight segments between hanger stations; source does not establish loaded subspan sag.','Plan-bearing locations digitized from source vectors; not survey coordinates.'],'candidate_member':'Panel 3L / truss 3BL lower four-cable tie, between H2 and H3 counted from outfield bearing','candidate_strand':'upper center-field-side, pending replay registration'}
    (ROOT/'results/record_geometry_candidate.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':write_record()
