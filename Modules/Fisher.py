# -*- coding: utf-8 -*-
"""
Created on Tue Jun 30 10:27:48 2026

@author: Aspen
"""
# MODULE TO CALCULATE THE STANDARD DEVIATIONS OF PARAMETERS FOR THE KERR OR AGNOSTIC METHODS AND THE SNR OF A SIGNAL

import numpy as np
from numpy import linalg as la
from astropy.constants import c, G, M_sun
from omega import w,hc,hs

def isnr(modearr, t, ta, f, A1, A2): # SNR of the signal
    hc1 = hc(t, ta[0], f[0])
    hs1 = hs(t, ta[0], f[0])

    if len(modearr)==2:
        hc2 = hc(t, ta[1], f[1])
        hs2 = hs(t, ta[1], f[1])
    if len(modearr)==3:
        hc2 = hc(t, ta[1], f[1])
        hs2 = hs(t, ta[1], f[1])
        hc3 = hc(t, ta[2], f[2])
        hs3 = hs(t, ta[2], f[2])
    i=0
    sumh=0
    if len(modearr)==1:
        h = A1[0]*hc1+A2[0]*hs1
        while i<len(h):
            sumh = sumh + h[i]*h[i]
            i=i+1
        snr = np.sqrt(sumh)
    if len(modearr)==2:
        h1 = A1[0]*hc1+A2[0]*hs1
        h2 = A1[1]*hc2+A2[1]*hs2
        while i<len(h1):
            sumh = sumh + (h1[i]+h2[i])**2
            i=i+1
        snr = np.sqrt(sumh)
    if len(modearr)==3:
        h1 = A1[0]*hc1+A2[0]*hs1
        h2 = A1[1]*hc2+A2[1]*hs2
        h3 = A1[2]*hc3+A2[2]*hs3
        while i<len(h1):
            sumh = sumh + (h1[i]+h2[i]+h3[i])**2
            i=i+1
        snr = np.sqrt(sumh)
    return snr
    

def FishMa(modearr, t, ta, f, dsnr, Ms, aBH, dt, A1, A2): # standard deviations of mass, spin, and amplitudes for up to 3 modes

    #MATRIX OF hc, hs, Sw, AND So to simplify process later

    hc1 = hc(t, ta[0], f[0])
    hs1 = hs(t, ta[0], f[0])
    so1 = -t*(A1[0]*hc1+A2[0]*hs1)/dt
    sw1 = t*(A2[0]*hc1-A1[0]*hs1)/dt

    if len(modearr)==1: # if one mode
        d = np.array([hc1, hs1, so1, sw1])
    if len(modearr)==2: # if 2 modes
        hc2 = hc(t, ta[1], f[1])
        hs2 = hs(t, ta[1], f[1])
        so2 = -t*(A1[1]*hc2+A2[1]*hs2)/dt
        sw2 = t*(A2[1]*hc2-A1[1]*hs2)/dt
        d = np.array([hc1, hs1, hc2, hs2, so1, sw1, so2, sw2])
    if len(modearr)==3: # if 3 modes
        hc2 = hc(t, ta[1], f[1])
        hs2 = hs(t, ta[1], f[1])
        so2 = -t*(A1[1]*hc2+A2[1]*hs2)/dt
        sw2 = t*(A2[1]*hc2-A1[1]*hs2)/dt
        hc3 = hc(t, ta[2], f[2])
        hs3 = hs(t, ta[2], f[2])
        so3 = -t*(A1[2]*hc3+A2[2]*hs3)/dt
        sw3 = t*(A2[2]*hc3-A1[2]*hs3)/dt
        d = np.array([hc1, hs1, hc2, hs2, hc3, hs3, so1, sw1, so2, sw2, so3, sw3])


    #CREATING MATRIX gam for calculating with later

    N = 4*len(modearr) #finding size of matrix
    gam = np.zeros((N,N))

    j=0
    k=0

    while j<N:
        k=0
        while k<N:
            if gam[j,k]==0:
                gam[j,k] = np.dot(d[j],d[k])
                gam[k,j] = gam[j,k]
            k=k+1
        j=j+1

    #FINDING jf AND j

    j = np.zeros((N,int((N/2)+2)))

    #differentiating omega wrt spin or Mass to find the j matrix
    spin = np.array([aBH-0.002, aBH-0.001, aBH, aBH+0.001, aBH+0.002])
    omeg0 = np.array([w(modearr[0], spin[0]), w(modearr[0], spin[1]), w(modearr[0], spin[2]), w(modearr[0], spin[3]), w(modearr[0], spin[4])])
    dM0 = w(modearr[0], aBH)/(Ms**2)
    da0 = np.gradient(omeg0, spin) #da0[2] is the derivative at aBH
    

    if len(modearr)==1: #if only one mode
        
        j[0,0] = 1
        j[1,1] = 1
        j[2,2] = (dM0.imag*M_sun.value*G.value*dt)/(c.value**3)
        j[2,3] = -da0[2].imag*dt/Ms
        j[3,2] = -(dM0.real*M_sun.value*G.value*dt)/(c.value**3)
        j[3,3] = da0[2].real*dt/Ms

    if len(modearr)==2: #if two modes
        
        #differentiationg for second mode
        omeg1 = np.array([w(modearr[1], spin[0]), w(modearr[1], spin[1]), w(modearr[1], spin[2]), w(modearr[1], spin[3]), w(modearr[1], spin[4])])
        da1 = np.gradient(omeg1, spin) #da0[1] is the derivative at aBH
        dM1 = w(modearr[1], aBH)/(Ms**2)
        
        j[0,0] = 1
        j[1,1] = 1
        j[2,2] = 1
        j[3,3] = 1
        j[4,4] = (dM0.imag*M_sun.value*G.value*dt)/(c.value**3)
        j[4,5] = -da0[2].imag*dt/Ms
        j[5,4] = -(dM0.real*M_sun.value*G.value*dt)/(c.value**3)
        j[5,5] = da0[2].real*dt/Ms
        j[6,4] = (dM1.imag*M_sun.value*G.value*dt)/(c.value**3)
        j[6,5] = -da1[2].imag*dt/Ms
        j[7,4] = -(dM1.real*M_sun.value*G.value*dt)/(c.value**3)
        j[7,5] = da1[2].real*dt/Ms

    if len(modearr)==3:
        
        #differentiationg for second mode
        omeg1 = np.array([w(modearr[1], spin[0]), w(modearr[1], spin[1]), w(modearr[1], spin[2]), w(modearr[1], spin[3]), w(modearr[1], spin[4])])
        da1 = np.gradient(omeg1, spin) #da1[1] is the derivative at aBH
        dM1 = w(modearr[1], aBH)/(Ms**2)
        
        #differentiationg for third mode
        omeg2 = np.array([w(modearr[2], spin[0]), w(modearr[2], spin[1]), w(modearr[2], spin[2]), w(modearr[2], spin[3]), w(modearr[2], spin[4])])
        da2 = np.gradient(omeg2, spin) #da2[1] is the derivative at aBH
        dM2 = w(modearr[2], aBH)/(Ms**2)
        
        j[0,0] = 1
        j[1,1] = 1
        j[2,2] = 1
        j[3,3] = 1
        j[4,4] = 1
        j[5,5] = 1
        j[6,6] = (dM0.imag*M_sun.value*G.value*dt)/(c.value**3)
        j[6,7] = -da0[2].imag*dt/Ms
        j[7,6] = -(dM0.real*M_sun.value*G.value*dt)/(c.value**3)
        j[7,7] = da0[2].real*dt/Ms
        j[8,6] = (dM1.imag*M_sun.value*G.value*dt)/(c.value**3)
        j[8,7] = -da1[2].imag*dt/Ms
        j[9,6] = -(dM1.real*M_sun.value*G.value*dt)/(c.value**3)
        j[9,7] = da1[2].real*dt/Ms
        j[10,6] = (dM2.imag*M_sun.value*G.value*dt)/(c.value**3)
        j[10,7] = -da2[2].imag*dt/Ms
        j[11,6] = -(dM2.real*M_sun.value*G.value*dt)/(c.value**3)
        j[11,7] = da2[2].real*dt/Ms

    #FISHER MATRIX AND COVAIANCE MATRIX

    fishMa = np.transpose(j)@gam@j #mass and spin as paramters

    covMa = la.inv(fishMa) #mass and spin as paramters

    i=0
    sumh=0
    if len(modearr)==1:
        h = A1[0]*hc1+A2[0]*hs1
        while i<len(h):
            sumh = sumh + h[i]*h[i]
            i=i+1
        snr = np.sqrt(sumh)
        sigM = np.sqrt(covMa[2,2])*snr/dsnr
        siga = np.sqrt(covMa[3,3])*snr/dsnr
        sigA1 = np.sqrt(covMa[0,0])*snr/dsnr
        sigA2 = np.sqrt(covMa[1,1])*snr/dsnr
    if len(modearr)==2:
        h1 = A1[0]*hc1+A2[0]*hs1
        h2 = A1[1]*hc2+A2[1]*hs2
        while i<len(h1):
            sumh = sumh + (h1[i]+h2[i])**2
            i=i+1
        snr = np.sqrt(sumh)
        sigM = np.sqrt(covMa[4,4])*snr/dsnr
        siga = np.sqrt(covMa[5,5])*snr/dsnr
        sigA1 = np.zeros((2))
        sigA2 = np.zeros((2))
        sigA1[0] = np.sqrt(covMa[0,0])*snr/dsnr
        sigA1[1] = np.sqrt(covMa[2,2])*snr/dsnr
        sigA2[0] = np.sqrt(covMa[1,1])*snr/dsnr
        sigA2[1] = np.sqrt(covMa[3,3])*snr/dsnr
    if len(modearr)==3:
        h1 = A1[0]*hc1+A2[0]*hs1
        h2 = A1[1]*hc2+A2[1]*hs2
        h3 = A1[2]*hc3+A2[2]*hs3
        while i<len(h1):
            sumh = sumh + (h1[i]+h2[i]+h3[i])**2
            i=i+1
        snr = np.sqrt(sumh)
        sigM = np.sqrt(covMa[6,6])*snr/dsnr
        siga = np.sqrt(covMa[7,7])*snr/dsnr
        sigA1 = np.zeros((3))
        sigA2 = np.zeros((3))
        sigA1[0] = np.sqrt(covMa[0,0])*snr/dsnr
        sigA1[1] = np.sqrt(covMa[2,2])*snr/dsnr
        sigA1[2] = np.sqrt(covMa[4,4])*snr/dsnr
        sigA2[0] = np.sqrt(covMa[1,1])*snr/dsnr
        sigA2[1] = np.sqrt(covMa[3,3])*snr/dsnr
        sigA2[2] = np.sqrt(covMa[5,5])*snr/dsnr
    return sigM, siga, sigA1, sigA2


def Fishft(t, ta, f, dsnr, A1, A2): # standard deviations of frequency, damping time, and amplitudes for 2 modes

    #MATRIX OF hc, hs, Sw, AND So to simplify process later

    hc1 = hc(t, ta[0], f[0])
    hs1 = hs(t, ta[0], f[0])
    so1 = -t*(A1[0]*hc1+A2[0]*hs1)
    sw1 = t*(A2[0]*hc1-A1[0]*hs1)

    hc2 = hc(t, ta[1], f[1])
    hs2 = hs(t, ta[1], f[1])
    so2 = -t*(A1[1]*hc2+A2[1]*hs2)
    sw2 = t*(A2[1]*hc2-A1[1]*hs2)
    
    d = np.array([hc1, hs1, hc2, hs2, so1, sw1, so2, sw2])

    #CREATING MATRIX gam for calculating with later

    N = 8 #finding size of matrix
    gam = np.zeros((N,N))

    j=0
    k=0

    while j<N:
        k=0
        while k<N:
            if gam[j,k]==0:
                gam[j,k] = np.dot(d[j],d[k])
                gam[k,j] = gam[j,k]
            k=k+1
        j=j+1

    #FINDING jf AND j - no simple way to dp this. this is most efficient

    jf = np.zeros((N,N))
    
    jf[0,0] = 1
    jf[1,1] = 1
    jf[2,2] = 1
    jf[3,3] = 1
    jf[4,4] = -1/(ta[0]**2)
    jf[5,5] = 2*np.pi
    jf[6,6] = -1/(ta[1]**2)
    jf[7,7] = 2*np.pi
        
    #FISHER MATRIX AND COVAIANCE MATRIX

    fishwt = np.transpose(jf)@gam@jf #frequency and damping time as parameters

    covwt = la.inv(fishwt) #frequency and damping time as parameters

    i=0
    sumh=0
    h1 = A1[0]*hc1+A2[0]*hs1
    h2 = A1[1]*hc2+A2[1]*hs2
    while i<len(h1):
        sumh = sumh + (h1[i]+h2[i])**2
        i=i+1
    snr = np.sqrt(sumh)
    sigta1 = np.sqrt(covwt[4,4])*snr/dsnr
    sigf1 = np.sqrt(covwt[5,5])*snr/dsnr
    sigta2 = np.sqrt(covwt[6,6])*snr/dsnr
    sigf2 = np.sqrt(covwt[7,7])*snr/dsnr
    sigA1 = np.zeros((2))
    sigA2 = np.zeros((2))
    sigA1[0] = np.sqrt(covwt[0,0])*snr/dsnr
    sigA1[1] = np.sqrt(covwt[2,2])*snr/dsnr
    sigA2[0] = np.sqrt(covwt[1,1])*snr/dsnr
    sigA2[1] = np.sqrt(covwt[3,3])*snr/dsnr
    
    return sigf1, sigta1, sigf2, sigta2, sigA1, sigA2

def Fishftall(t, ta, f, dsnr, A1, A2): # standard deviations of frequency, damping time, and amplitudes for up to 3 modes
    num = len(ta)
    #MATRIX OF hc, hs, Sw, AND So to simplify process later

    hc1 = hc(t, ta[0], f[0])
    hs1 = hs(t, ta[0], f[0])
    so1 = -t*(A1[0]*hc1+A2[0]*hs1)
    sw1 = t*(A2[0]*hc1-A1[0]*hs1)
    
    if num>1:
        hc2 = hc(t, ta[1], f[1])
        hs2 = hs(t, ta[1], f[1])
        so2 = -t*(A1[1]*hc2+A2[1]*hs2)
        sw2 = t*(A2[1]*hc2-A1[1]*hs2)
    
    if num>2:
        hc3 = hc(t, ta[2], f[2])
        hs3 = hs(t, ta[2], f[2])
        so3 = -t*(A1[2]*hc3+A2[2]*hs3)
        sw3 = t*(A2[2]*hc3-A1[2]*hs3)
    
    if num==1:
        d = np.array([hc1, hs1, so1, sw1])
    if num==2:
        d = np.array([hc1, hs1, hc2, hs2, so1, sw1, so2, sw2])
    if num==3:
        d = np.array([hc1, hs1, hc2, hs2, hc3, hs3, so1, sw1, so2, sw2, so3, sw3])
    
    #CREATING MATRIX gam for calculating with later

    N = num*4 #finding size of matrix
    gam = np.zeros((N,N))

    j=0
    k=0

    while j<N:
        k=0
        while k<N:
            if gam[j,k]==0:
                gam[j,k] = np.dot(d[j],d[k])
                gam[k,j] = gam[j,k]
            k=k+1
        j=j+1

    #FINDING jf AND j - no simple way to dp this. this is most efficient

    jf = np.zeros((N,N))
    
    jf[0,0] = 1
    jf[1,1] = 1
    jf[num*2,num*2] = -1/(ta[0]**2)
    jf[num*2+1,num*2+1] = 2*np.pi
    
    if num>1:
        jf[2,2] = 1
        jf[3,3] = 1
        jf[num*2+2,num*2+2] = -1/(ta[1]**2)
        jf[num*2+3,num*2+3] = 2*np.pi
        
        if num==3:
            jf[4,4] = 1
            jf[5,5] = 1
            jf[num*2+4,num*2+4] = -1/(ta[2]**2)
            jf[num*2+5,num*2+5] = 2*np.pi
        
    #FISHER MATRIX AND COVAIANCE MATRIX

    fishwt = np.transpose(jf)@gam@jf #frequency and damping time as parameters

    covwt = la.inv(fishwt) #frequency and damping time as parameters

    i=0
    sumh=0
    h1 = A1[0]*hc1+A2[0]*hs1
    if num>1:
        h2 = A1[1]*hc2+A2[1]*hs2
        if num==3:
            h3 = A1[2]*hc3+A2[2]*hs3
    while i<len(h1):
        if num==1:
            sumh = sumh + (h1[i])**2
        if num==2:
            sumh = sumh + (h1[i]+h2[i])**2
        if num==3:
            sumh = sumh + (h1[i]+h2[i]+h3[i])**2
        i=i+1
    snr = np.sqrt(sumh)
    sigta1 = np.sqrt(covwt[num*2,num*2])*snr/dsnr
    sigf1 = np.sqrt(covwt[num*2+1,num*2+1])*snr/dsnr
    sigta = np.array([sigta1])
    sigf = np.array([sigf1])
    if num>1:
        sigta2 = np.sqrt(covwt[num*2+2,num*2+2])*snr/dsnr
        sigf2 = np.sqrt(covwt[num*2+3,num*2+3])*snr/dsnr
        sigta = np.append(sigta, sigta2)
        sigf = np.append(sigf, sigf2)
        if num==3:
            sigta3 = np.sqrt(covwt[num*2+4,num*2+4])*snr/dsnr
            sigf3 = np.sqrt(covwt[num*2+5,num*2+5])*snr/dsnr
            sigta = np.append(sigta, sigta3)
            sigf = np.append(sigf, sigf3)
    sigA1 = np.zeros((num))
    sigA2 = np.zeros((num))
    sigA1[0] = np.sqrt(covwt[0,0])*snr/dsnr
    sigA2[0] = np.sqrt(covwt[1,1])*snr/dsnr
    if num>1:
        sigA1[1] = np.sqrt(covwt[2,2])*snr/dsnr
        sigA2[1] = np.sqrt(covwt[3,3])*snr/dsnr
        if num==3:
            sigA1[2] = np.sqrt(covwt[4,4])*snr/dsnr
            sigA2[2] = np.sqrt(covwt[5,5])*snr/dsnr
    
    return sigf, sigta, sigA1, sigA2
