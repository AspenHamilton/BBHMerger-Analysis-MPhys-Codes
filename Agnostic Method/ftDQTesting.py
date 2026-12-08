# -*- coding: utf-8 -*-
"""
Created on Fri Oct  2 10:54:09 2026

@author: Aspen
"""
#A CODE TO SIMULATE A SIGNAL THEN ANALYSE IT WITH THE DQ-STATISTIC

import numpy as np
from astropy.constants import c, G, M_sun
from omega import w,hc,hs
from QftNewTest import Qft1, Qft2
from Fisher import isnr
import sys

modes = np.array([ [2,2,0], [2,2,1], [2,1,0], [2,0,0], [3,3,0], [3,2,0], [4,4,0] ])

# Choosing black hole parameters - EDIT AS NEEDED
Mo = 68.343
aBH = 0.68
Ms = (Mo*M_sun.value*G.value)/(c.value**3) #mass of the BH in seconds

# Choosing modes - EDIT AS NEEDED
#Signal Modes
numsig = int(sys.argv[1]) #number of modes
x = int(sys.argv[2]) #which second mode
mult = float(sys.argv[3]) #which amplitude case 
if numsig==1:
    sigmode = np.array([ modes[0] ])
if numsig==2:
    sigmode = np.array([ modes[0], modes[x] ])

dsnrran = np.arange(5,55,5) #range of SNRs to trial
noi = 1 #0=clean, 1=noisy
loop = 1000 #number of repeats per SNR

# GENERATE THE SIGNAL
i=0
omega = np.array([])
while i<numsig:
    omega = np.append(omega, w(sigmode[i], aBH))
    i=i+1

fsig = omega.real/(2*np.pi*Ms) #frequency
tasig = -Ms/(omega.imag) #damping time

i=0
om = np.array([])
while i<len(modes):
    om = np.append(om, w(modes[i], aBH))
    i=i+1

f = om.real/(2*np.pi*Ms) #frequency
ta = -Ms/(om.imag) #damping time

fmax = np.max(f)+50 #serach range chosen
fmin = np.min(f)-50
tamax = np.max(ta)*10**(3)+2
tamin = np.min(ta)*10**(3)-1

fran = np.linspace(fmin, fmax, 40)
taran = np.linspace(tamin, tamax, 20)*10**(-3)

#DEFINING AMPLITUDES OF MODES
    
ph1 = np.pi/3.3
ph2 = np.pi/4.4
if numsig==1:
    A1 = np.array([np.cos(ph1)]) #amplitude, A+
    A2 = np.array([np.sin(ph1)]) #amplitude, A-
if numsig==2:
    A1 = np.array([np.cos(ph1), mult*np.cos(ph2)]) #amplitude, A+
    A2 = np.array([np.sin(ph1), mult*np.sin(ph2)]) #amplitude, A- 

#FULL SIGNAL

tmax = np.max(tasig)*5
dt = 1/(2**12)
t = np.arange(0, tmax, dt) 

i=0
signal = 0
while i<numsig:
    signal = signal + A1[i]*hc(t, tasig[i], fsig[i]) + A2[i]*hs(t, tasig[i], fsig[i])
    i=i+1

data = np.array([signal, t])

opout = np.zeros((loop*len(dsnrran),4))

#LOOP
j=0
while j<len(dsnrran):
    dsnr = (dsnrran[j])
    
    #SCALING AMPLITUDES TO DESIRED SNR
    sc = dsnr/isnr(sigmode, t, tasig, fsig, A1, A2)
    sigscale = data[0]*sc
    A1new = A1*sc
    A2new = A2*sc
    
    i=0
    while i<loop:
        row = i+j*loop
        
        #MAKING NOISY DATA
        #np.random.seed(0) #SETS SEED TO 0 - COMMENT OUT IF WANT RANDOM NOISE EACH TIME
        noise = np.random.normal(0,1,len(data[0]))
       
        noisy = sigscale + noise #noisy signal
        scdata = np.array([sigscale, noisy, t])
        
        #CALCULATE Q
        Q1 = Qft1(fran, taran, scdata[noi], scdata[2])
        Q2 = Qft2(fran, taran, scdata[noi], scdata[2])
        
        #ESTIMATING f AND tau
        Q1max = np.max(Q1)
        Q2max = np.max(Q2)
        
        D21 = Q2max-Q1max
        #NEED TO FIND THRESHOLDS TO DECIDE HOW MANY MODES PRESENT
        
        opout[row, 0] = dsnr
        opout[row, 1] = D21
        opout[row, 2] = Q2max
        opout[row, 3] = Q1max
        
        i=i+1
    j=j+1

headerin = 'SNR, D21, Q2max, Q1max'
if numsig==1:
    np.savetxt(f'ftDQTest{mult}rep_{sigmode[0]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=headerin, comments='')
if numsig==2:
    np.savetxt(f'ftDQTest{mult}rep_{sigmode[0]}{sigmode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=headerin, comments='')
