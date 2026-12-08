# -*- coding: utf-8 -*-
"""
Created on Fri Aug 21 15:16:50 2026

@author: Aspen
"""
#A CODE TO SIMULATE NOISE THEN ANALYSE IT WITH THE Q-STATISTIC

import numpy as np
from numpy import linalg as la
from astropy.constants import c, G, M_sun
from omega import w
from Qft import Qft, MN

modes = np.array([ [2,2,0], [2,2,1], [2,1,0], [2,0,0], [3,3,0], [3,2,0], [4,4,0] ])

# Choosing black hole parameters - EDIT AS NEEDED
Mo = 68.343
aBH = 0.68
Ms = (Mo*M_sun.value*G.value)/(c.value**3) #mass of the BH in seconds

i=0
om = np.array([])
while i<len(modes):
    om = np.append(om, w(modes[i], aBH))
    i=i+1

f = om.real/(2*np.pi*Ms) #frequency
ta = -Ms/(om.imag) #damping time

fmax = np.max(f)+50 #search range chosen
fmin = np.min(f)-50
tamax = np.max(ta)*10**(3)+2
tamin = np.min(ta)*10**(3)-1
fstep = (fmax-fmin)/40
tastep = (tamax-tamin)/20

fran = np.arange(fmin, fmax+fstep, fstep)
taran = np.arange(tamin, tamax+tastep, tastep)*10**(-3)

#NOISE
dsnr = 0 #range of SNRs to trial
loop = 10000 #number of repeats per SNR

tmax = np.max(ta)*5
dt = 1/(2**12)
t = np.arange(0, tmax, dt) 

opout = np.zeros((loop,10))

i=0
while i<loop:
    row = i
    #MAKING NOISY DATA
    noise = np.random.normal(0,1,len(t))
    #CALCULATE Q
    Q = Qft(fran, taran, noise, t)
    Qmax = np.max(Q)
    
    #ESTIMATING f AND tau
    Qmax = np.max(Q)
    iind = np.argmax(Q) #index of maximum Q (as flattened array)
    si = Q.shape
    ind = np.unravel_index(iind, si)
    
    f1 = fran[ind[0]]
    ta1 = taran[ind[1]]*10**3
    f2 = fran[ind[2]]
    ta2 = taran[ind[3]]*10**3
    
    CalcSNR = np.sqrt(2*Qmax-2*1)
    
    opout[row,0] = CalcSNR
    opout[row,1] = Qmax
    opout[row,2] = f1
    opout[row,3] = ta1
    opout[row,4] = f2
    opout[row,5] = ta2
    
    M, N = MN(f1, ta1*10**(-3), f2, ta2*10**(-3), noise, t)
    ampest = (la.inv(M)@np.transpose(N))[:,0]
    
    opout[row,6] = ampest[0]
    opout[row,7] = ampest[2]
    opout[row,8] = ampest[1]
    opout[row,9] = ampest[3]
    
    i=i+1
header = 'Calc_SNR, Qmax, f1(Hz), ta1(ms), f2(Hz), ta2(ms), A1est1, A1est2, A2est1, A2est2'
np.savetxt(f'ftNoise_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
