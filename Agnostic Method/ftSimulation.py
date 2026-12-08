# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 16:39:52 2026

@author: Aspen
"""
#A CODE TO SIMULATE A SIGNAL THEN ANALYSE IT WITH THE Q-STATISTIC

import numpy as np
from numpy import linalg as la
from astropy.constants import c, G, M_sun
from omega import w,hc,hs
from Qft import Qft, MN
from Fisher import Fishft, isnr

modes = np.array([ [2,2,0], [2,2,1], [2,1,0], [2,0,0], [3,3,0], [3,2,0], [4,4,0] ])

# Choosing black hole parameters - EDIT AS NEEDED
Mo = 68.343
aBH = 0.68
Ms = (Mo*M_sun.value*G.value)/(c.value**3) #mass of the BH in seconds

# Choosing modes - EDIT AS NEEDED
#Signal Modes
sigmode = np.array([ modes[0], modes[5] ]) #must be 2 modes
numsig = np.size(sigmode, axis=0)

dsnrran = np.arange(5,55,5) #range of SNRs to trial
noi = 1 #0=clean, 1=noisy
loop = 1 #number of repeats per SNR
mult = 1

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

# GENERATE THE SIGNAL
i=0
omega = np.array([])
while i<numsig:
    omega = np.append(omega, w(sigmode[i], aBH))
    i=i+1

fsig = omega.real/(2*np.pi*Ms) #frequency
tasig = -Ms/(omega.imag) #damping time

#DEFINING AMPLITUDES OF MODES
ph1 = np.pi/3.3
ph2 = np.pi/4.4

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

# ARRAY OF OUTPUTS - TO BE EDITED

#Rows are each repeat

#opin
    #Column 0: Desired SNR
    #Column 1: Amplitudes
    #Column 9: Sigf1
    #Column 10: Sigtau1
    #Column 11: Sigf2
    #Column 12: Sigtau2

#opout
    #Column 0: Calculated SNR
    #Column 1: Qmax
    #Column 2: f1
    #Column 3: ta1
    #Column 4: f2
    #Column 5: ta2
    #Column 6: Amplitudes

opin = np.zeros((len(dsnrran),13))
#Amp Columns are: A1new1, A1new2, A2new1, A2new2, SigA11, SigA12, SigA21, SigA22
opout = np.zeros((loop*len(dsnrran),10))
#Amp Columns are: A1est1, A1est2, A2est1, A2est2

#LOOP
j=0
while j<len(dsnrran):
    dsnr = (dsnrran[j])
    print(dsnr)
    
    opin[j,0] = dsnr
    
    #SCALING AMPLITUDES TO DESIRED SNR
    sc = dsnr/isnr(sigmode, t, tasig, fsig, A1, A2)
    sigscale = data[0]*sc
    A1new = A1*sc
    A2new = A2*sc
    
    opin[j,1] = A1new[0]
    opin[j,2] = A1new[1]
    opin[j,3] = A2new[0]
    opin[j,4] = A2new[1]
    
    sigf1, sigta1, sigf2, sigta2, sigA1, sigA2 = Fishft(data[1], tasig, fsig, dsnr, A1new, A2new)
    
    opin[j,5] = sigA1[0]
    opin[j,6] = sigA1[1]
    opin[j,7] = sigA2[0]
    opin[j,8] = sigA2[1]
    opin[j,9] = sigf1
    opin[j,10] = sigta1*10**3
    opin[j,11] = sigf2
    opin[j,12] = sigta2*10**3

    i=1
    while i<loop+1:
        row = (i-1)+j*loop
        
        #MAKING NOISY DATA
        #np.random.seed(0) #SETS SEED TO 0 - COMMENT OUT IF WANT RANDOM NOISE EACH TIME
        noise = np.random.normal(0,1,len(data[0]))
       
        noisy = sigscale + noise #noisy signal
        scdata = np.array([sigscale, noisy, t])
        
        #CALCULATE Q
        Q = Qft(fran, taran, scdata[noi], scdata[2])
        
        #ESTIMATING f AND tau
        Qmax = np.max(Q)
        iind = np.argmax(Q) #index of maximum Q (as flattened array)
        si = Q.shape
        ind = np.unravel_index(iind, si)
        
        f1 = fran[ind[0]]
        ta1 = taran[ind[1]]*10**3
        f2 = fran[ind[2]]
        ta2 = taran[ind[3]]*10**3
        
        CalcSNR = np.sqrt(2*Qmax-2*numsig)
        
        opout[row,0] = CalcSNR
        opout[row,1] = Qmax
        opout[row,2] = f1
        opout[row,3] = ta1
        opout[row,4] = f2
        opout[row,5] = ta2
        
        M, N = MN(f1, ta1*10**(-3), f2, ta2*10**(-3), scdata[noi], scdata[2])
        ampest = (la.inv(M)@np.transpose(N))[:,0]
        
        opout[row,6] = ampest[0]
        opout[row,7] = ampest[2]
        opout[row,8] = ampest[1]
        opout[row,9] = ampest[3]
        
        i=i+1
    j=j+1

# PUT IN CSV FILE

header = 'Calc_SNR, Qmax, f1(Hz), ta1(ms), f2(Hz), ta2(ms), A1est1, A1est2, A2est1, A2est2'
np.savetxt(f'ftOutput_{sigmode[0]}{sigmode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
headerin = 'Desired_SNR, A1new1, A1new2, A2new1, A2new2, SigA11, SigA12, SigA21, SigA22, Sigf1, Sigta1, Sigf2, Sigta2'
np.savetxt(f'ftInput_{sigmode[0]}{sigmode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
