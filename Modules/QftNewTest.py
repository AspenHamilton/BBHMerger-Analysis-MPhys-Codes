# -*- coding: utf-8 -*-
"""
Created on Tue Aug 11 12:30:06 2026

@author: Aspen
"""
# A MODULE FOR THE KERR METHOD TO CALCULATE M, N, AND Q FOR UP TO 3 MODES

import numpy as np
from numpy import linalg as la
from omega import hc,hs

def Qft1(fran, taran, data, time):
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
    Q = np.zeros((len(fran),len(taran)))
    h = np.zeros((2,len(time)))
    N = np.zeros((1,2))
    i=0
    while i<ixsize:
        
        hc1 = hc(time, taran[MI[i,1]], fran[MI[i,0]])
        hs1 = hs(time, taran[MI[i,1]], fran[MI[i,0]])
        
        h[0,:] = hc1
        h[1,:] = hs1
        
        M = h@np.transpose(h)

        N[0,0] = np.sum(data*hc1)
        N[0,1] = np.sum(data*hs1)
        
        Q[MI[i,0],MI[i,1]] = 0.5*(N@la.inv(M)@np.transpose(N))
                
        i = i+1
    return Q

def Qft2(fran, taran, data, time):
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

def Qft3(fran, taran, data, time):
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
    Q = np.zeros((len(fran),len(taran),len(fran),len(taran),len(fran),len(taran)))
    h = np.zeros((6,len(time)))
    N = np.zeros((1,6))
    i=0
    while i<ixsize:
        j = i+1
        while j<ixsize:
            k = j+1
            while k<ixsize:
                hc1 = hc(time, taran[MI[i,1]], fran[MI[i,0]])
                hs1 = hs(time, taran[MI[i,1]], fran[MI[i,0]])
                hc2 = hc(time, taran[MI[j,1]], fran[MI[j,0]])
                hs2 = hs(time, taran[MI[j,1]], fran[MI[j,0]])
                hc3 = hc(time, taran[MI[k,1]], fran[MI[k,0]])
                hs3 = hs(time, taran[MI[k,1]], fran[MI[k,0]])
                
                h[0,:] = hc1
                h[1,:] = hs1
                h[2,:] = hc2
                h[3,:] = hs2
                h[4,:] = hc3
                h[5,:] = hs3
                
                M = h@np.transpose(h)
    
                N[0,0] = np.sum(data*hc1)
                N[0,1] = np.sum(data*hs1)
                N[0,2] = np.sum(data*hc2)
                N[0,3] = np.sum(data*hs2)
                N[0,4] = np.sum(data*hc3)
                N[0,5] = np.sum(data*hs3)
                
                Q[MI[i,0],MI[i,1],MI[j,0],MI[j,1],MI[k,0],MI[k,1]] = 0.5*(N@la.inv(M)@np.transpose(N))
                
                k=k+1
            j = j+1
        i = i+1
    return Q

def MN1(fest1, taest1, data, time):
    hc1 = hc(time, taest1, fest1)
    hs1 = hs(time, taest1, fest1)
    
    h = np.zeros((2,len(time)))
    N = np.zeros((1,2))
    
    h[0,:] = hc1
    h[1,:] = hs1
    
    M = h@np.transpose(h)
        
    N[0,0] = np.sum(data*hc1)
    N[0,1] = np.sum(data*hs1)
    
    return M, N

def MN2(fest1, taest1, fest2, taest2, data, time):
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

def MN3(fest1, taest1, fest2, taest2, fest3, taest3, data, time):
    hc1 = hc(time, taest1, fest1)
    hs1 = hs(time, taest1, fest1)
    hc2 = hc(time, taest2, fest2)
    hs2 = hs(time, taest2, fest2)
    hc3 = hc(time, taest3, fest3)
    hs3 = hs(time, taest3, fest3)
    
    h = np.zeros((6,len(time)))
    N = np.zeros((1,6))
    
    h[0,:] = hc1
    h[1,:] = hs1
    h[2,:] = hc2
    h[3,:] = hs2
    h[4,:] = hc3
    h[5,:] = hs3
    
    M = h@np.transpose(h)
        
    N[0,0] = np.sum(data*hc1)
    N[0,1] = np.sum(data*hs1)
    N[0,2] = np.sum(data*hc2)
    N[0,3] = np.sum(data*hs2)
    N[0,4] = np.sum(data*hc3)
    N[0,5] = np.sum(data*hs3)
    
    return M, N



def Qftstat1(f,ta,data,time): # Q for only the fundamental mode at one set of parameters
    #CALCULATING Q
    h = np.zeros((2,len(time)))
    N = np.zeros((1,2))
    
    hc1 = hc(time, ta, f)
    hs1 = hs(time, ta, f)
    
    h[0,:] = hc1
    h[1,:] = hs1
    
    M = h@np.transpose(h)

    N[0,0] = np.sum(data*hc1)
    N[0,1] = np.sum(data*hs1)
    
    Q = 0.5*(N@la.inv(M)@np.transpose(N))
    
    return Q
