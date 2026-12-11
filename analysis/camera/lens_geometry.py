"""One-term radial lens geometry for conditional sensitivity experiments."""
import cv2
import numpy as np


def undistort_normalized(pixels, focal, center, k1=0.):
    pixels = np.asarray(pixels,dtype=float).reshape(-1,2)
    if k1 == 0:
        return (pixels-center)/focal
    K = np.array([[focal,0,center[0]],[0,focal,center[1]],[0,0,1.]])
    distortion = np.array([k1,0.,0.,0.,0.])
    criteria = (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,60,1e-12)
    if hasattr(cv2,'undistortPointsIter'):
        return cv2.undistortPointsIter(pixels[:,None],K,distortion,None,None,criteria)[:,0]
    return cv2.undistortPoints(pixels[:,None],K,distortion,criteria=criteria)[:,0]


def distort_project(normalized, focal, center, k1=0.):
    xy = np.asarray(normalized,dtype=float)
    return xy*(1+k1*np.sum(xy*xy,axis=-1,keepdims=True))*focal+center


def line_residual(pixels, line, focal, center, k1=0.):
    """Signed line distance with a local Jacobian conversion to native pixels.

The world line is straight in undistorted normalized coordinates. Raw distorted
images need not contain a straight projection. The residual is a first-order
pixel distance to that curve, exact for k1=0.
"""
    line = np.asarray(line,dtype=float)
    line = line/np.linalg.norm(line[:2])
    xy = undistort_normalized(pixels,focal,center,k1)
    signed = xy@line[:2]+line[2]
    r2 = np.sum(xy*xy,axis=1)
    J = (1+k1*r2)[:,None,None]*np.eye(2)+2*k1*xy[:,:,None]*xy[:,None,:]
    normals = np.linalg.solve(np.swapaxes(J,1,2),np.broadcast_to(line[:2],(len(xy),2))[:,:,None])[:,:,0]
    return signed*focal/np.linalg.norm(normals,axis=1)
