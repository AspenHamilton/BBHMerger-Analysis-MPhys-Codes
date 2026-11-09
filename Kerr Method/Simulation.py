# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 16:39:52 2026

@author: Aspen
"""
#A CODE TO SIMULATE A SIGNAL THEN ANALYSE IT WITH THE Q-STATISTIC

import numpy as np
from numpy import linalg as la
from astropy.constants import c, G, M_sun
import matplotlib.pyplot as plt
from omega import w,hc,hs,ftran
from MN import Mmat, Nmat, Qstat, Qstat1
from Fisher import FishMa, isnr
from Amp_Spec import AmpSpec

# Choosing black hole parameters - EDIT AS NEEDED
Mo = 68.343
aBH = 0.68
Ms = (Mo*M_sun.value*G.value)/(c.value**3) #mass of the BH in seconds

# Choosing modes - EDIT AS NEEDED
#Filter Modes
mode = np.array([ [2,2,0], [4,4,0] ]) #input up to 3 modes
num = np.size(mode, axis=0)
#Signal Modes
sigmode = mode #np.array([[2,2,0]])
numsig = np.size(sigmode, axis=0)

dsnrran = np.arange(5,55,5) #range of SNRs to trial
noi = 1 #0=clean, 1=noisy
loop = 5000 #number of repeats per SNR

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
ph3 = np.pi/5.5
if numsig==1:
    A1 = np.array([np.cos(ph1)]) #amplitude, A+
    A2 = np.array([np.sin(ph1)]) #amplitude, A-
if numsig==2:
    A1 = np.array([np.cos(ph1), np.cos(ph2)]) #amplitude, A+
    A2 = np.array([np.sin(ph1), np.sin(ph2)]) #amplitude, A- 
if numsig==3:
    A1 = np.array([np.cos(ph1), np.cos(ph2), np.cos(ph3)]) #amplitude, A+
    A2 = np.array([np.sin(ph1), np.sin(ph2), np.sin(ph3)]) #amplitude, A-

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

# ARRAY OF OUTPUTS

#Rows are each repeat

#opin
    #Column 0: Desired SNR
    #Column 1: SigM
    #Column 2: Siga
    #Column 3: Amplitudes

#opout
    #Column 0: Calculated SNR
    #Column 1: Estimated Mass
    #Column 2: Estimated Spin
    #Column 3: Qmax
    #Column 4: Q1max
    #Column 5: DQmax
    #Column 6: Amplitudes

if num==1:
    opin = np.zeros((len(dsnrran),7))
    #Amp Columns are: A1new, A2new, SigA1, SigA2
    opout = np.zeros((loop*len(dsnrran),8))
    #Amp Columns are: A1est, A2est
if num==2:
    if numsig==1:
        opin = np.zeros((len(dsnrran),7))
        #Amp Columns are: A1new1, A1new2, SigA11, SigA12
    if numsig==2:
        opin = np.zeros((len(dsnrran),11))
        #Amp Columns are: A1new1, A1new2, A2new1, A2new2, SigA11, SigA12, SigA21, SigA22
    opout = np.zeros((loop*len(dsnrran),10))
    #Amp Columns are: A1est1, A1est2, A2est1, A2est2
if num==3:
    if numsig==1:
        opin = np.zeros((len(dsnrran),7))
        #Amp Columns are: A1new1, A1new2, SigA11, SigA12
    if numsig==2:
        opin = np.zeros((len(dsnrran),11))
        #Amp Columns are: A1new1, A1new2, A2new1, A2new2, SigA11, SigA12, SigA21, SigA22
    opout = np.zeros((loop*len(dsnrran),12))
    #Amp Columns are: A1est1, A1est2, A1est3, A2est1, A2est2, A2est3

#%% LOOP
j=0
while j<len(dsnrran):
    dsnr = int(dsnrran[j])
    print(dsnr)
    
    opin[j,0] = dsnr
    
    #SCALING AMPLITUDES TO DESIRED SNR
    sc = dsnr/isnr(sigmode, t, tasig, fsig, A1, A2)
    sigscale = data[0]*sc
    A1new = A1*sc
    A2new = A2*sc
    
    if numsig==1:
        opin[j,3] = A1new
        opin[j,4] = A2new
    if numsig==2:
        opin[j,3] = A1new[0]
        opin[j,4] = A1new[1]
        opin[j,5] = A2new[0]
        opin[j,6] = A2new[1]
    if numsig==3:
        opin[j,3] = A1new[0]
        opin[j,4] = A1new[1]
        opin[j,5] = A1new[2]
        opin[j,6] = A2new[0]
        opin[j,7] = A2new[1]
        opin[j,8] = A2new[2]
    
    #CALCULATING STANDARD DEVIATIONS
    sigM, siga, sigA1, sigA2 = FishMa(sigmode, t, tasig, fsig, dsnr, Ms, aBH, dt, A1new, A2new)
    
    opin[j,1] = sigM
    opin[j,2] = siga
    if numsig==1:
        opin[j,5] = sigA1
        opin[j,6] = sigA2
    if numsig==2:
        opin[j,7] = sigA1[0]
        opin[j,8] = sigA1[1]
        opin[j,9] = sigA2[0]
        opin[j,10] = sigA2[1]
    if numsig==3:
        opin[j,9] = sigA1[0]
        opin[j,10] = sigA1[1]
        opin[j,11] = sigA1[2]
        opin[j,12] = sigA2[0]
        opin[j,13] = sigA2[1]
        opin[j,14] = sigA2[2]
    
    #CHOOSING RANGE OF MASSES AND SPINS TO TEST OVER
    MsoMin = Mo-2*sigM
    MsoMax = Mo+2*sigM
    if MsoMin<=0:
        MsoMin = 1
    aBHmin = aBH-2*siga
    aBHmax = aBH+2*siga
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
    fran, taran = ftran(mode,Msran,aBHran)
    
    i=1
    while i<loop+1:
        row = (i-1)+j*loop
        
        #MAKING NOISY DATA
        #np.random.seed(0) #SETS SEED TO 0 - COMMENT OUT IF WANT RANDOM NOISE EACH TIME
        noise = np.random.normal(0,1,len(data[0]))
    
        noisy = sigscale + noise #noisy signal
        scdata = np.array([sigscale, noisy, t])
        
        #CALCULATE Q
        Q = Qstat(mode, Msran, aBHran, scdata[noi], fran, taran, scdata[2])
        
        #ESTIMATE M AND a
        ind = np.argmax(Q) #index of maximum Q (as flattened array)
        rem = ind%len(Msran) #find mass index
        spin = int(ind/len(Msran)) #find spin index
    
        Mest = np.array([Msoran[rem]])
        aest = np.array([aBHran[spin]])
        
        opout[row,1] = Mest
        opout[row,2] = aest
    
        #ESTIMATE AMPLITUDES
        k=0
        omega = np.array([])
        while k<num:
            omega = np.append(omega, w(mode[k], aBHran[spin]))
            k=k+1

        fest = omega.real/(2*np.pi*Msran[rem]) #frequency
        taest = -Msran[rem]/(omega.imag) #damping time
        
        Mmax = Mmat(mode, Msran[rem], aBHran[spin], fest, taest, scdata[2])
        Nmax = Nmat(mode, Msran[rem], aBHran[spin], scdata[noi], fest, taest, scdata[2])
    
        ampest = la.inv(Mmax)@Nmax
        
        if num==1:
            opout[row,6] = ampest[0]
            opout[row,7] = ampest[1]
        if num==2:
            opout[row,6] = ampest[0]
            opout[row,7] = ampest[2]
            opout[row,8] = ampest[1]
            opout[row,9] = ampest[3]
        if num==3:
            opout[row,6] = ampest[0]
            opout[row,7] = ampest[2]
            opout[row,8] = ampest[4]
            opout[row,9] = ampest[1]
            opout[row,10] = ampest[3]
            opout[row,11] = ampest[5]
        
        #DIFFERENCE STATISTIC
        Q1max = Qstat1((Mest*M_sun.value*G.value)/(c.value**3), aest[0], scdata[noi], scdata[2])
        Qmax = np.max(Q)
    
        DQmax = Qmax - Q1max
        
        opout[row,3] = Qmax
        opout[row,4] = Q1max
        opout[row,5] = DQmax
        
        #CALCULATING SNR
        CalSNR = np.sqrt(2*Qmax-2*num)
        
        opout[row,0] = CalSNR
        
        i=i+1
    j=j+1

#%% PUT IN CSV FILE

if num==1:
    header = 'Calc_SNR, EstMass, EstSpin, Qmax, Q1max, DQmax, A1est, A2est'
    np.savetxt(f'Output_FilSig{mode[0]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')    
    headerin = 'Desired_SNR, SigM, Siga, A1new, A2new, SigA1, SigA2'
    np.savetxt(f'Input_FilSig{mode[0]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
if num==2:
    header = 'Calc_SNR, EstMass, EstSpin, Qmax, Q1max, DQmax, A1est1, A1est2, A2est1, A2est2'
    if numsig==1:
        np.savetxt(f'Output_Filter{mode[0]}{mode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
        headerin = 'Desired_SNR, SigM, Siga, A1new1, A1new2, SigA11, SigA12'
        np.savetxt(f'Input_Filter{mode[0]}{mode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
    if numsig==2:
        np.savetxt(f'Output_FilSig{mode[0]}{mode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
        headerin = 'Desired_SNR, SigM, Siga, A1new1, A1new2, A2new1, A2new2, SigA11, SigA12, SigA21, SigA22'
        np.savetxt(f'Input_FilSig{mode[0]}{mode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
    if numsig==3:
        np.savetxt(f'Output_FilSig{mode[0]}{mode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
        headerin = 'Desired_SNR, SigM, Siga, A1new1, A1new2, A1new3, A2new1, A2new2, A2new3, SigA11, SigA12, SigA13, SigA21, SigA22, SigA23'
        np.savetxt(f'Input_FilSig{mode[0]}{mode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
if num==3:
    header = 'Calc_SNR, EstMass, EstSpin, Qmax, Q1max, DQmax, A1est1, A1est2, A1est3, A2est1, A2est2, A2est3'
    if numsig==3:
        np.savetxt(f'Output_FilSig{mode[0]}{mode[1]}{mode[2]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
        headerin = 'Desired_SNR, SigM, Siga, A1new1, A1new2, A1new3, A2new1, A2new2, A2new3, SigA11, SigA12, SigA13, SigA21, SigA22, SigA23'
        np.savetxt(f'Input_FilSig{mode[0]}{mode[1]}{mode[2]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
    else:
        np.savetxt(f'Output_Filter{mode[0]}{mode[1]}{mode[2]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
    if numsig==2:
        headerin = 'Desired_SNR, SigM, Siga, A1new1, A1new2, A2new1, A2new2, SigA11, SigA12, SigA21, SigA22'
        np.savetxt(f'Input_Filter{mode[0]}{mode[1]}{mode[2]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
    if numsig==1:
        headerin = 'Desired_SNR, SigM, Siga, A1new1, A1new2, SigA11, SigA12'
        np.savetxt(f'Input_Filter{mode[0]}{mode[1]}{mode[2]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')

#%% PLOTTING FOR SINGLE OUTCOME

if len(dsnrran)==1 and loop==1:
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
    if num==1:
        fig.suptitle(f'{mode[0]}', fontsize=35)
        plt.savefig(f'Q_FilSig{mode[0]}_{Mo}_{aBH}.png', bbox_inches='tight')
    if num==2:
        fig.suptitle(f'{mode[0]} and {mode[1]}', fontsize=35)
        if num==numsig:
            plt.savefig(f'Q_FilSig{mode[0]}_{mode[1]}_{Mo}_{aBH}.png', bbox_inches='tight')
        else:
            plt.savefig(f'Q_Filter{mode[0]}_{mode[1]}_{Mo}_{aBH}.png', bbox_inches='tight')
    if num==3:
        fig.suptitle(f'{mode[0]}, {mode[1]}, and {mode[2]}', fontsize=35)
        if num==numsig:
            plt.savefig(f'Q_FilSig{mode[0]}_{mode[1]}_{mode[2]}_{Mo}_{aBH}.png', bbox_inches='tight')
        else:
            plt.savefig(f'Q_Filter{mode[0]}_{mode[1]}_{mode[2]}_{Mo}_{aBH}.png', bbox_inches='tight')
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
    if num==1:
        fig.suptitle(f'{mode[0]}', fontsize=35)
        plt.savefig(f'AmpSpec_FilSig{mode[0]}_{Mo}_{aBH}.png', bbox_inches='tight')
    if num==2:
        fig.suptitle(f'{mode[0]} and {mode[1]}', fontsize=35)
        if num==numsig:
            plt.savefig(f'AmpSpec_FilSig{mode[0]}_{mode[1]}_{Mo}_{aBH}.png', bbox_inches='tight')
        else:
            plt.savefig(f'AmpSpec_Filter{mode[0]}_{mode[1]}_{Mo}_{aBH}.png', bbox_inches='tight')
    if num==3:
        fig.suptitle(f'{mode[0]}, {mode[1]}, and {mode[2]}', fontsize=35)
        if num==numsig:
            plt.savefig(f'AmpSpec_FilSig{mode[0]}_{mode[1]}_{mode[2]}_{Mo}_{aBH}.png', bbox_inches='tight')
        else:
            plt.savefig(f'AmpSpec_Filter{mode[0]}_{mode[1]}_{mode[2]}_{Mo}_{aBH}.png', bbox_inches='tight')
    plt.show()
    
    #PLOT RECONSTRUCTED SIGNAL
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
        comp = ampest[i]*hc(t, taest[i], fest[i]) + ampest[num+i]*hs(t, taest[i], fest[i])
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
        ax = fig.add_subplot(num+1,1,2)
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
        
        ax = fig.add_subplot(num+1,1,3)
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
        if num==3:
            ax = fig.add_subplot(num+1,1,4)
            ax.errorbar(t,
                        A1new[2]*hc(t, ta[2], f[2]) + A2new[2]*hs(t, ta[2], f[2]),
                        marker = "none",
                        markersize = 4,
                        color = "black",
                        linestyle = "-",
                        label = f"Original {mode[1]}")
            ax.errorbar(t,
                        sig[2],
                        marker = "none",
                        markersize = 4,
                        color = "red",
                        linestyle = "-",
                        label = f"Reconstructed {mode[1]}")
            plt.legend()
            ax.tick_params(direction = "in", length = 7)

    ax.set_xlabel("Time (s)")
    plt.rcParams.update({"font.size":20})
    if num==1:
        fig.suptitle(f'{mode[0]}', fontsize=35)
        plt.savefig(f'Sig_FilSig{mode[0]}_{Mo}_{aBH}.png', bbox_inches='tight')
    if num==2:
        fig.suptitle(f'{mode[0]} and {mode[1]}', fontsize=35)
        if num==numsig:
            plt.savefig(f'Sig_FilSig{mode[0]}_{mode[1]}_{Mo}_{aBH}.png', bbox_inches='tight')
        else:
            plt.savefig(f'Sig_Filter{mode[0]}_{mode[1]}_{Mo}_{aBH}.png', bbox_inches='tight')
    if num==3:
        fig.suptitle(f'{mode[0]}, {mode[1]}, and {mode[2]}', fontsize=35)
        if num==numsig:
            plt.savefig(f'Sig_FilSig{mode[0]}_{mode[1]}_{mode[2]}_{Mo}_{aBH}.png', bbox_inches='tight')
        else:
            plt.savefig(f'Sig_Filter{mode[0]}_{mode[1]}_{mode[2]}_{Mo}_{aBH}.png', bbox_inches='tight')
    plt.show()
    
