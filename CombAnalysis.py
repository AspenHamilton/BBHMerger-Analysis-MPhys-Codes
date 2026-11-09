# -*- coding: utf-8 -*-
"""
Created on Thu Aug 13 14:20:55 2026

@author: Aspen
"""

import numpy as np
from numpy import linalg as la
from astropy.constants import c, G, M_sun
import matplotlib.pyplot as plt
from omega import w,hc,hs,ftran
from Qft import Qft, MN
from MN import Mmat, Nmat, Qstat, Qstat1
from Fisher import isnr
from Amp_Spec import AmpSpec

#IF SIMULATING DATA - use 2 modes

# Choosing black hole parameters - EDIT AS NEEDED
Mo = 68.343
aBH = 0.68
Ms = (Mo*M_sun.value*G.value)/(c.value**3) #mass of the BH in seconds

# Choosing modes - EDIT AS NEEDED
modes = np.array([ [2,2,0], [2,2,1], [2,1,0], [2,0,0], [3,3,0], [3,2,0], [4,4,0] ])
#Signal Modes
sigmode = np.array([ modes[0], modes[1] ])
numsig = np.size(sigmode, axis=0)

dsnr = 30 #range of SNRs to trial
noi = 1 #0=clean, 1=noisy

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

A1 = np.array([np.cos(ph1), np.cos(ph2)]) #amplitude, A+
A2 = np.array([np.sin(ph1), np.sin(ph2)]) #amplitude, A- 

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

#SCALING AMPLITUDES TO DESIRED SNR
sc = dsnr/isnr(sigmode, t, tasig, fsig, A1, A2)
sigscale = data[0]*sc
A1new = A1*sc
A2new = A2*sc

#MAKING NOISY DATA
noise = np.random.normal(0,1,len(data[0]))
noisy = sigscale + noise #noisy signal
scdata = np.array([sigscale, noisy, t])

output = np.zeros((1,21))

#SEARCHING FOR WHICH MODES TO USE AS FILTER

i=0
om = np.array([])
while i<len(modes):
    om = np.append(om, w(modes[i], aBH))
    i=i+1

f = om.real/(2*np.pi*Ms) #frequency
ta = -Ms/(om.imag) #damping time

fmax = np.max(f)+50
fmin = np.min(f)-50
tamax = np.max(ta)*10**(3)+0.5
tamin = np.min(ta)*10**(3)-0.5
fstep = (fmax-fmin)/40
tastep = (tamax-tamin)/40

fran = np.arange(fmin, fmax+fstep, fstep)
taran = np.arange(tamin, tamax+tastep, tastep)*10**(-3)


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

CalcSNR0 = np.sqrt(2*Qmax-2*numsig) 

M, N = MN(f1, ta1*10**(-3), f2, ta2*10**(-3), scdata[noi], scdata[2])
ampest0 = (la.inv(M)@np.transpose(N))[:,0]

output[0,0] = CalcSNR0
output[0,5] = f1
output[0,7] = f2
output[0,9] = ta1
output[0,11] = ta2
output[0,13] = ampest0[0]
output[0,15] = ampest0[2]
output[0,17] = ampest0[1]
output[0,19] = ampest0[3]

#FIGURE OPUT HOW TO ASSIGN f AND tau TO MODES

f1diff = abs(f1-f)
f2diff = abs(f2-f)
ta1diff = abs(ta1-(ta*10**3))
ta2diff = abs(ta2-(ta*10**3))

fm1est = np.argmin(f1diff)
fm2est = np.argmin(f2diff)
tam1est = np.argmin(ta1diff)
tam2est = np.argmin(ta2diff)

if fm1est==tam1est:
    m1=fm1est
if fm2est==tam2est:
    m2=fm2est

if fm1est!=tam1est:
    f1norm = f1diff[fm1est]/f[fm1est]
    ta1norm = ta1diff[tam1est]/(ta[tam1est]*10**3)
    if f1norm<=ta1norm:
        m1 = fm1est
    if f1norm>ta1norm:
        m1 = tam1est
if fm2est!=tam2est:
    f2norm = f2diff[fm2est]/f[fm2est]
    ta2norm = ta2diff[tam2est]/(ta[tam2est]*10**3)
    if f2norm<=ta2norm:
        m2 = fm2est
    if f2norm>ta2norm:
        m2 = tam2est

if m1==m2 and m1==0:
    m2=1

if m1!=0 and m2!=0:
    if m2==1 or m2==2:
        m2=0
    else:
        m1=0

mode = np.array([modes[m1], modes[m2]])
output[0,2] = m1
output[0,3] = m2

#ANALYSE WITH THESE MODES FOR PARAMETERS

MsoMin = Mo-100 #change depending on data
MsoMax = Mo+100
if MsoMin<=0:
    MsoMin = 1
aBHmin = aBH-0.5
aBHmax = aBH+0.5
if aBHmin<=0:
    aBHmin = 0.01
if aBHmax>=1:
    aBHmax = 0.99
Mstep = (MsoMax-MsoMin)/10
astep = (aBHmax-aBHmin)/10
Msoran = np.arange(MsoMin, MsoMax, Mstep)
Msran = (Msoran*M_sun.value*G.value)/(c.value**3)
aBHran = np.arange(aBHmin, aBHmax, astep)

#CALCULATING FREQUNCY AND DAMPING TIME FOR RANGE OF MASSES AND SPINS
fran1, taran1 = ftran(mode,Msran,aBHran)

#CALCULATE Q
Q = Qstat(mode, Msran, aBHran, scdata[noi], fran1, taran1, scdata[2])

#ESTIMATE M AND a
ind = np.argmax(Q) #index of maximum Q (as flattened array)
exind = np.unravel_index(ind, Q.shape)
rem = exind[1] #find mass index
spin = exind[0] #find spin index

Mest = np.array([Msoran[rem]])
aest = np.array([aBHran[spin]])

#ESTIMATE AMPLITUDES
k=0
omega = np.array([])
while k<2:
    omega = np.append(omega, w(mode[k], aBHran[spin]))
    k=k+1

fest = omega.real/(2*np.pi*Msran[rem]) #frequency
taest = -Msran[rem]/(omega.imag) #damping time

Mmax = Mmat(mode, fest, taest, scdata[2])
Nmax = Nmat(mode, scdata[noi], fest, taest, scdata[2])

ampest1 = (la.inv(Mmax)@Nmax)[:,0]

#DIFFERENCE STATISTIC
Q1max = Qstat1((Mest*M_sun.value*G.value)/(c.value**3), aest[0], scdata[noi], scdata[2])
Qmax = np.max(Q)

DQmax = Qmax - Q1max

#CALCULATING SNR
CalSNR1 = np.sqrt(2*Qmax-2*2)

output[0,1] = CalSNR1
output[0,4] = DQmax
output[0,6] = fest[0]
output[0,8] = fest[1]
output[0,10] = taest[0]
output[0,12] = taest[1]
output[0,14] = ampest1[0]
output[0,16] = ampest1[2]
output[0,18] = ampest1[1]
output[0,20] = ampest1[3]

#CHECK IF DQ LARGE ENOUGH - IF NOT THEN ANALYSE WITH FUNDAMENTAL MODE
#Threshold could change depending on the amplitude ratio. This threshold should be changed depending on use a researcher comfort with false alarm probability.
fund = 0
if m2==1 or m1==1:
    if DQmax<20:
        fund = 1
if m2==2 or m1==2:
    if DQmax<40:
        fund = 1
if m2==3 or m1==3:
    if CalSNR1<25:
        if DQmax<60:
            fund = 1
    else:
        if DQmax<11:
            fund = 1
if m2==4 or m1==4:
    if CalSNR1<15:
        if DQmax<30:
            fund = 1
    else:
        if DQmax<7:
            fund = 1
if m2==5 or m1==5:
    if CalSNR1<20:
        if DQmax<30:
            fund = 1
    else:
        if DQmax<8:
            fund = 1
if m2==6 or m1==6:
    if CalSNR1<10:
        if DQmax<15:
            fund = 1
    else:
        if DQmax<6:
            fund = 1

if fund==1:
    mode = np.array([[2,2,0]])
    
    output[0,2] = 0
    output[0,3] = 0
    
    #CALCULATING FREQUNCY AND DAMPING TIME FOR RANGE OF MASSES AND SPINS
    fran1, taran1 = ftran(mode,Msran,aBHran)
    
    #CALCULATE Q
    Q = Qstat(mode, Msran, aBHran, scdata[noi], fran1, taran1, scdata[2])
    
    #ESTIMATE M AND a
    ind = np.argmax(Q) #index of maximum Q (as flattened array)
    exind = np.unravel_index(ind, Q.shape)
    rem = exind[1] #find mass index
    spin = exind[0] #find spin index
    
    Mest = np.array([Msoran[rem]])
    aest = np.array([aBHran[spin]])
    
    #ESTIMATE AMPLITUDES
    omega = np.array([])
    omega = np.append(omega, w(mode[0], aBHran[spin]))
    
    fest = omega.real/(2*np.pi*Msran[rem]) #frequency
    taest = -Msran[rem]/(omega.imag) #damping time
    
    Mmax = Mmat(mode, fest, taest, scdata[2])
    Nmax = Nmat(mode, scdata[noi], fest, taest, scdata[2])
    
    ampest1 = (la.inv(Mmax)@Nmax)[:,0]
    
    #DIFFERENCE STATISTIC
    Q1max = Qstat1((Mest*M_sun.value*G.value)/(c.value**3), aest[0], scdata[noi], scdata[2])
    Qmax = np.max(Q)
    
    DQmax = Qmax - Q1max
    
    #CALCULATING SNR
    CalSNR1 = np.sqrt(2*Qmax-2)
    
    output[0,1] = CalSNR1
    output[0,6] = fest[0]
    output[0,8] = 0
    output[0,10] = taest[0]
    output[0,12] = 0
    output[0,14] = ampest1[0]
    output[0,16] = 0
    output[0,18] = ampest1[1]
    output[0,20] = 0

header = 'CalcSNR_ft, CalcSNR_Ma, mode1, mode2, DQ, f1_ft, f1_Ma, f2_ft, f2_Ma, t1_ft, t1_Ma, t2_ft, t2_Ma, A11_ft, A11_Ma, A12_ft, A12_Ma, A21_ft, A21_Ma, A22_ft, A22_Ma'
#np.savetxt(f'OutputCombine_{sigmode[0]}{sigmode[1]}_{dsnr}_{Mo}_{aBH}.csv', output, delimiter=',', header=header, comments='')


#PLOT Q
fig = plt.figure(figsize=(15,10))
plt.imshow(Q, cmap='plasma', origin="lower", extent=[MsoMin,MsoMax,aBHmin*100,aBHmax*100])
plt.colorbar()
plt.contour(Q, levels=[(((np.max(Q)-np.min(Q))/3)+np.min(Q)), ((np.max(Q)-np.min(Q))*(8/9)+np.min(Q)), ((np.max(Q)-np.min(Q))*(0.99)+np.min(Q))], colors="black", extent=[MsoMin,MsoMax,aBHmin*100,aBHmax*100])
plt.errorbar(Mest,
            aest*100,
            marker = "X",
            markersize = 8,
            color = "black",
            linestyle = "none",
            label = 'Estimate')
plt.errorbar(Mo,
            aBH*100,
            marker = "x",
            markersize = 8,
            color = "red",
            linestyle = "none",
            label = 'Input')
plt.xlabel("Mass")
plt.ylabel("Spinx100")
plt.title("Colour Map of Q")
plt.tick_params(direction = "in", length = 7)
plt.rcParams.update({"font.size":20})
plt.legend()
plt.show()

#PLOT AMPLITUDE SPECTRUM        
spec, peak = AmpSpec(scdata[noi],dt)
trspec, trpeak = AmpSpec(scdata[0],dt)
fig = plt.figure(figsize=(15,10))
ax = fig.add_subplot(1,1,1)
ax.errorbar(spec[1],
            spec[0],
            marker = "none",
            markersize = 4,
            color = "black",
            linestyle = "-",
            label = "Signal")
ax.errorbar(trspec[1],
            trspec[0],
            marker = "none",
            markersize = 4,
            color = "red",
            linestyle = "-",
            label = f'Peak at {trpeak}Hz')
ax.set_xlabel("Frequency (Hz)")
plt.title('Amplitude Spectrum')
ax.tick_params(direction = "in", length = 7)
plt.rcParams.update({"font.size":20})
plt.legend()
plt.show()

#PLOT RECONSTRUCTED SIGNAL
if fund==0:
    num=2
if fund==1:
    num=1
i=0
omega = np.array([])
while i<num:
    omega = np.append(omega, w(mode[i], aest[0]))
    i=i+1

fest = omega.real/(2*np.pi*(Mest*M_sun.value*G.value)/(c.value**3)) #frequency
taest = -(Mest*M_sun.value*G.value)/(c.value**3)/(omega.imag) #damping time

i=0
sig = np.zeros((num,len(t)))
recon = 0
while i<num:
    comp = ampest1[i]*hc(t, taest[i], fest[i]) + ampest1[num+i]*hs(t, taest[i], fest[i])
    sig[i] = comp
    recon = recon + comp
    i=i+1
i=0
omega = np.array([])
while i<num:
    omega = np.append(omega, w(mode[i], aBH))
    i=i+1

f = omega.real/(2*np.pi*Ms) #frequency
ta = -Ms/(omega.imag) #damping time

fig = plt.figure(figsize=(15,num*7))
if num==1:
    ax = fig.add_subplot(1,1,1)
if num>1:
    ax = fig.add_subplot(num+1,1,1)
ax.errorbar(t,
            scdata[0],
            marker = "none",
            markersize = 4,
            color = "black",
            linestyle = "-",
            label = "Original")
ax.errorbar(t,
            recon,
            marker = "none",
            markersize = 4,
            color = "red",
            linestyle = "-",
            label = "Reconstructed")
plt.legend()
ax.tick_params(direction = "in", length = 7)
if num>1:
    ax = fig.add_subplot(3,1,2)
    ax.errorbar(t,
                A1new[0]*hc(t, ta[0], f[0]) + A2new[0]*hs(t, ta[0], f[0]),
                marker = "none",
                markersize = 4,
                color = "black",
                linestyle = "-",
                    label = f"Original {mode[0]}")
    ax.errorbar(t,
                sig[0],
                marker = "none",
                markersize = 4,
                color = "red",
                linestyle = "-",
                label = f"Reconstructed {mode[0]}")
    plt.legend()
    ax.tick_params(direction = "in", length = 7)
    
    ax = fig.add_subplot(3,1,3)
    ax.errorbar(t,
                A1new[1]*hc(t, ta[1], f[1]) + A2new[1]*hs(t, ta[1], f[1]),
                marker = "none",
                markersize = 4,
                color = "black",
                linestyle = "-",
                label = f"Original {mode[1]}")
    ax.errorbar(t,
                sig[1],
                marker = "none",
                markersize = 4,
                color = "red",
                linestyle = "-",
                label = f"Reconstructed {mode[1]}")
plt.legend()
ax.tick_params(direction = "in", length = 7)

ax.set_xlabel("Time (s)")
plt.rcParams.update({"font.size":20})
plt.show()

