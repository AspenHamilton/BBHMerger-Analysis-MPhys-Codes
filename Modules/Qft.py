# -*- coding: utf-8 -*-
"""
Created on Tue Aug 11 12:30:06 2026

@author: Aspen
"""
# A MODULE FOR THE AGNOSTIC METHOD TO CALCULATE M, N, AND Q FOR 2 MODES

import numpy as np
from numpy import linalg as la
from omega import hc,hs

def Qft(fran, taran, data, time):
    #SETTING UP INDEX SYSTEM
    ixsize = len(fran)*len(taran)
    MI = np.zeros((ixsize,2), dtype=np.int32)
    k=0 #frequency index
    ix=0
    while k<len(fran):
        l=0 #damping time index
        while l<len(taran):
            MI[ix,:] = np.array([k,l])
            ix = ix+1
            l = l+1
        k=k+1
    
    #CALCULATING Q
    Q = np.zeros((len(fran),len(taran),len(fran),len(taran)))
    h = np.zeros((4,len(time)))
    N = np.zeros((1,4))
    i=0
    while i<ixsize:
        j = i+1
        while j<ixsize:
            hc1 = hc(time, taran[MI[i,1]], fran[MI[i,0]])
            hs1 = hs(time, taran[MI[i,1]], fran[MI[i,0]])
            hc2 = hc(time, taran[MI[j,1]], fran[MI[j,0]])
            hs2 = hs(time, taran[MI[j,1]], fran[MI[j,0]])
            
            h[0,:] = hc1
            h[1,:] = hs1
            h[2,:] = hc2
            h[3,:] = hs2
            
            M = h@np.transpose(h)

            N[0,0] = np.sum(data*hc1)
            N[0,1] = np.sum(data*hs1)
            N[0,2] = np.sum(data*hc2)
            N[0,3] = np.sum(data*hs2)
            
            Q[MI[i,0],MI[i,1],MI[j,0],MI[j,1]] = 0.5*(N@la.inv(M)@np.transpose(N))
            
            j = j+1
        i = i+1
    return Q

def MN(fest1, taest1, fest2, taest2, data, time):
    hc1 = hc(time, taest1, fest1)
    hs1 = hs(time, taest1, fest1)
    hc2 = hc(time, taest2, fest2)
    hs2 = hs(time, taest2, fest2)
    
    h = np.zeros((4,len(time)))
    N = np.zeros((1,4))
    
    h[0,:] = hc1
    h[1,:] = hs1
    h[2,:] = hc2
    h[3,:] = hs2
    
    M = h@np.transpose(h)
        
    N[0,0] = np.sum(data*hc1)
    N[0,1] = np.sum(data*hs1)
    N[0,2] = np.sum(data*hc2)
    N[0,3] = np.sum(data*hs2)
    
    return M, N
