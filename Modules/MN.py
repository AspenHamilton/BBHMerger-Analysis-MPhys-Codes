# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 16:33:07 2026

@author: Aspen
"""
# A MODULE FOR THE KERR METHOD TO CALCULATE M, N, AND Q

import numpy as np
from numpy import linalg as la
from omega import w,hc,hs

def Mmat(modearr, Ms, aBH, f, ta, t):
    #DEFINING MATRIX M
    M = np.zeros((2*len(modearr), 2*len(modearr)))
    
    #M
    z=0 #row
    y=0 #column
    while z<len(M[0]) and y<len(M[0]):
        if y%2==0 and z%2==0:
            M[z,y] = np.dot(hc(t, ta[int(z/2)], f[int(z/2)]),hc(t, ta[int(y/2)], f[int(y/2)]))
        if y%2==0 and z%2!=0:
            M[z,y] = np.dot(hs(t, ta[int((z-1)/2)], f[int((z-1)/2)]),hc(t, ta[int(y/2)], f[int(y/2)]))
        if y%2!=0 and z%2==0:
            M[z,y] = np.dot(hc(t, ta[int(z/2)], f[int(z/2)]),hs(t, ta[int((y-1)/2)], f[int((y-1)/2)]))
        if y%2!=0 and z%2!=0:
            M[z,y] = np.dot(hs(t, ta[int((z-1)/2)], f[int((z-1)/2)]),hs(t, ta[int((y-1)/2)], f[int((y-1)/2)]))
        if y<len(M[0]):
            y=y+1
        if y==len(M[0]):
            z=z+1
            y=0
    return M

def Nmat(modearr, Ms, aBH, data, f, ta, t):    
    #DEFINING MATRIX N
    N = np.zeros((2*len(modearr),1))
    
    #N
    z=0#row
    while z<len(N):
        if z%2==0:
            N[z,0] = np.dot(data, hc(t, ta[int(z/2)], f[int(z/2)]))
        else:
            N[z,0] = np.dot(data, hs(t, ta[int((z-1)/2)], f[int((z-1)/2)]))
        z=z+1
    return N

def Qstat(modearr, Ms, aBH, data, f, ta, t):
    Q = np.zeros((len(aBH),len(Ms))) #Creating matrix for Q values to sit in
    j=0 #index for M
    k=0 #index for a

    #CALCULATING Q

    while k<len(aBH):
        j=0
        while j<len(Ms):
            M = Mmat(modearr, Ms[j], aBH[k], f[:,k,j], ta[:,k,j], t)
            N = Nmat(modearr, Ms[j], aBH[k], data, f[:,k,j], ta[:,k,j], t)
            
            #CALCULATING Q FOR THESE PARAMETERS
            Qp = 0.5*(np.transpose(N)@la.inv(M)@N)
            Q[k,j] = Qp
            
            j=j+1
        k=k+1
    return Q

def Qstat1(Ms, aBH, data, t): # for only the fundamental mode with one set of parameters
    omega = w(np.array([2,2,0]),aBH)
    f = omega.real/(2*np.pi*Ms) #frequency
    ta = -Ms/(omega.imag) #damping time

    #CALCULATING Q
    M = Mmat(np.array([[2,2,0]]), Ms, aBH, f, ta, t)
    N = Nmat(np.array([[2,2,0]]), Ms, aBH, data, f, ta, t)
            
    #CALCULATING Q FOR THESE PARAMETERS
    Q = 0.5*(np.transpose(N)@la.inv(M)@N)
 
    return Q
