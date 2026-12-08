# -*- coding: utf-8 -*-
"""
Created on Thu Aug 20 14:31:17 2026

@author: Aspen 
"""
# A CODE TO ANALYSE A SIMULATED RINGDOWN SIGNAL WITH A FULL METHOD COMBINING THE KERR AND AGNOSTIC METHODS

import numpy as np
from numpy import linalg as la
from astropy.constants import c, G, M_sun
from omega import w,hc,hs,ftran
from Qft import Qft, MN
from MN import Mmat, Nmat, Qstat, Qstat1
from Fisher import isnr

loop = 1000 # number of times to repeat simulation

# Choosing black hole parameters - EDIT AS NEEDED
Mo = 68.343 # mass of remnant BH in solar masses
aBH = 0.68 # spin of remnant BH
Ms = (Mo*M_sun.value*G.value)/(c.value**3) # Mo in seconds

dsnrran = np.arange(5,55,5) # range of SNRs to trial
noi = 1 #0=clean, 1=noisy # deciding whether to include noise in simulations

modes = np.array([ [2,2,0], [2,2,1], [2,1,0], [2,0,0], [3,3,0], [3,2,0], [4,4,0] ])

i=0
om = np.array([])
while i<len(modes):
    om = np.append(om, w(modes[i], aBH))
    i=i+1

f = om.real/(2*np.pi*Ms) #frequency
ta = -Ms/(om.imag) #damping time

fmax = np.max(f)+50 # frequency and damping time ranges to search
fmin = np.min(f)-50
tamax = np.max(ta)*10**(3)+2
tamin = np.min(ta)*10**(3)-1
fstep = (fmax-fmin)/40
tastep = (tamax-tamin)/20

fran = np.arange(fmin, fmax+fstep, fstep)
taran = np.arange(tamin, tamax+tastep, tastep)*10**(-3)

MsoMin = Mo-50 # mass and spin ranges to search
MsoMax = Mo+50
if MsoMin<=0:
    MsoMin = 1
aBHmin = aBH-0.5
aBHmax = aBH+0.5
if aBHmin<=0:
    aBHmin = 0.01
if aBHmax>=1:
    aBHmax = 0.99
Mstep = (MsoMax-MsoMin)/15
astep = (aBHmax-aBHmin)/15
Msoran = np.arange(MsoMin, MsoMax, Mstep)
Msran = (Msoran*M_sun.value*G.value)/(c.value**3)
aBHran = np.arange(aBHmin, aBHmax, astep)

y=1
while y<3:      # DO FOR HALF AMPLITUDE AND STANDARD
    mult = y/2
    
    ph1 = np.pi/3.3
    ph2 = np.pi/4.4
    A1 = np.array([np.cos(ph1), mult*np.cos(ph2)]) #amplitude, A+
    A2 = np.array([np.sin(ph1), mult*np.sin(ph2)]) #amplitude, A- 

    p=1
    while p<len(modes):     #DOR FOR ALL 2-MODE COMBINATIONS
        print(f"y={y}, p={p}")
        sigm1 = 0
        sigm2 = p
        sigmode = np.array([ modes[sigm1], modes[sigm2] ]) # modes of the signal
        numsig = 2
        
        fsig = np.array([f[sigm1],f[sigm2]]) # frequency of signal
        tasig = np.array([ta[sigm1],ta[sigm2]]) # damping time of signal
        
        #FULL SIGNAL SIMULATION
        tmax = np.max(tasig)*5 # length of the signal
        dt = 1/(2**12)
        t = np.arange(0, tmax, dt) 

        i=0
        signal = 0
        while i<numsig:
            signal = signal + A1[i]*hc(t, tasig[i], fsig[i]) + A2[i]*hs(t, tasig[i], fsig[i])
            i=i+1

        data = np.array([signal, t])
        
        opin = np.zeros((len(dsnrran), 7)) # storing input values
        opout = np.zeros((loop*len(dsnrran), 31)) # storing output values
        
        z=0
        while z<len(dsnrran): # for all SNRs
            dsnr = dsnrran[z] # desired SNR
            
            #SCALING AMPLITUDES TO DESIRED SNR
            sc = dsnr/isnr(sigmode, t, tasig, fsig, A1, A2)
            sigscale = data[0]*sc
            A1new = A1*sc
            A2new = A2*sc
            
            opin[z,0] = dsnr
            opin[z,1] = sigm1
            opin[z,2] = sigm2
            opin[z,3] = A1new[0]
            opin[z,4] = A1new[1]
            opin[z,5] = A2new[0]
            opin[z,6] = A2new[1]
            
            x=0
            while x<loop: # number of simulations
                row = x+z*loop
                
                #MAKING NOISY DATA
                noise = np.random.normal(0,1,len(data[0]))
                noisy = sigscale + noise #noisy signal
                scdata = np.array([sigscale, noisy, t])
                
                #SEARCHING FOR WHICH MODES TO USE AS FILTER - agnostic method
                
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
                ampest0 = (la.inv(M)@np.transpose(N))[:,0] # amplitude estimate

                opout[row,0] = CalcSNR0
                opout[row,1] = Qmax
                opout[row,2] = f1
                opout[row,3] = f2
                opout[row,4] = ta1
                opout[row,5] = ta2
                opout[row,6] = ampest0[0]
                opout[row,7] = ampest0[2]
                opout[row,8] = ampest0[1]
                opout[row,9] = ampest0[3]

                #ASSIGN f AND tau TO MODES

                f1diff = abs(f1-f) # difference from mode values
                f2diff = abs(f2-f)
                ta1diff = abs(ta1-(ta*10**3))
                ta2diff = abs(ta2-(ta*10**3))

                fm1est = np.argmin(f1diff) # mode with smallest difference
                fm2est = np.argmin(f2diff)
                tam1est = np.argmin(ta1diff)
                tam2est = np.argmin(ta2diff)

                if fm1est==tam1est: # select mode if f and tau match
                    m1=fm1est
                if fm2est==tam2est:
                    m2=fm2est

                if fm1est!=tam1est: # if f and tau do not match, find percentage difference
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

                opout[row,10] = m1
                opout[row,11] = m2                

                if m1==m2 and m1==0: # if fundamental mode chosen for m1 and m2
                    m2=1

                if m1!=0 and m2!=0: # if fundamnetal mode not chosen
                    if m2==1 or m2==2:
                        m2=0
                    else:
                        m1=0

                mode = np.array([modes[m1], modes[m2]])
                opout[row,12] = m1
                opout[row,13] = m2

                #ANALYSE WITH THESE MODES FOR PARAMETERS - Kerr method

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

                ampest1 = (la.inv(Mmax)@Nmax)[:,0] # amplitude estimate

                #DIFFERENCE STATISTIC
                Q1max = Qstat1((Mest*M_sun.value*G.value)/(c.value**3), aest[0], scdata[noi], scdata[2])
                Qmax = np.max(Q)

                DQmax = Qmax - Q1max

                #CALCULATING SNR
                CalSNR1 = np.sqrt(2*Qmax-2*2)

                opout[row,14] = CalSNR1
                opout[row,15] = Qmax
                opout[row,16] = Mest[0]
                opout[row,17] = aest[0]
                opout[row,18] = ampest1[0]
                opout[row,19] = ampest1[2]
                opout[row,20] = ampest1[1]
                opout[row,21] = ampest1[3]
                opout[row,22] = DQmax

                #CHECK IF DQ LARGE ENOUGH - IF NOT THEN ANALYSE WITH FUNDAMENTAL MODE
                
                fund = 0
                if m2==1 or m1==1: # thresholds
                    opout[row,23] = DQmax-20
                    if DQmax<20:
                        fund = 1
                if m2==2 or m1==2:
                    opout[row,23] = DQmax-40
                    if DQmax<40:
                        fund = 1
                if m2==3 or m1==3:
                    if CalSNR1<25:
                        opout[row,23] = DQmax-25
                        if DQmax<60:
                            fund = 1
                    else:
                        opout[row,23] = DQmax-11
                        if DQmax<11:
                            fund = 1
                if m2==4 or m1==4:
                    if CalSNR1<15:
                        opout[row,23] = DQmax-30
                        if DQmax<30:
                            fund = 1
                    else:
                        opout[row,23] = DQmax-7
                        if DQmax<7:
                            fund = 1
                if m2==5 or m1==5:
                    if CalSNR1<20:
                        opout[row,23] = DQmax-30
                        if DQmax<30:
                            fund = 1
                    else:
                        opout[row,23] = DQmax-8
                        if DQmax<8:
                            fund = 1
                if m2==6 or m1==6:
                    if CalSNR1<10:
                        opout[row,23] = DQmax-15
                        if DQmax<15:
                            fund = 1
                    else:
                        opout[row,23] = DQmax-6
                        if DQmax<6:
                            fund = 1
                
                opout[row,24] = fund
                
                if fund==1: # if below threshold, assume one mode - Kerr method
                    mode = np.array([[2,2,0]])
                    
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
                    
                    ampest1 = (la.inv(Mmax)@Nmax)[:,0] # amplitude estimate
                    
                    #DIFFERENCE STATISTIC
                    Qmax = np.max(Q)
                    
                    #CALCULATING SNR
                    CalSNR1 = np.sqrt(2*Qmax-2)
                    
                    opout[row,25] = CalSNR1
                    opout[row,26] = Qmax
                    opout[row,27] = Mest[0]
                    opout[row,28] = aest[0]
                    opout[row,29] = ampest1[0]
                    opout[row,30] = ampest1[1]
                x=x+1
            z=z+1
        
        header = 'ftCalc_SNR, ftQmax, f1, f2, ta1, ta2, ftA11, ftA12, ftA21, ftA22, initial_m1est, initial_m2est, final_m1est, final_m2est, MaCalc_SNR, MaQmax, Mest, aest, MaA11, MaA12, MaA21, MaA22, DQ, diffDQ, if_fund, fundCalc_SNR, fundQmax, fundMest, fundaest, fundA1, fundA2'
        np.savetxt(f'CombOutput{mult}_{sigmode[0]}{sigmode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
        headerin = 'Desires_SNR, m1, m2, A11, A12, A21, A22'
        np.savetxt(f'CombInput{mult}_{sigmode[0]}{sigmode[1]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
        
        p=p+1
    y=y+1

#FUNDAMENTAL
print("fund")
sigm1 = 0
sigmode = np.array([ modes[sigm1] ])
numsig = 1

fsig = np.array([f[sigm1]]) #frequency
tasig = np.array([ta[sigm1]]) #damping time

#DEFINING AMPLITUDES OF MODES
ph1 = np.pi/3.3

A1 = np.array([np.cos(ph1)]) #amplitude, A+
A2 = np.array([np.sin(ph1)]) #amplitude, A- 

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

opin = np.zeros((len(dsnrran), 7))
opout = np.zeros((loop*len(dsnrran), 31))

z=0
while z<len(dsnrran):
    dsnr = dsnrran[z]
    
    #SCALING AMPLITUDES TO DESIRED SNR
    sc = dsnr/isnr(sigmode, t, tasig, fsig, A1, A2)
    sigscale = data[0]*sc
    A1new = A1*sc
    A2new = A2*sc
    
    opin[z,0] = dsnr
    opin[z,1] = sigm1
    opin[z,2] = sigm1
    opin[z,3] = A1new[0]
    opin[z,5] = A2new[0]
    
    x=0
    while x<loop:
        row = x+z*loop
        
        #MAKING NOISY DATA
        noise = np.random.normal(0,1,len(data[0]))
        noisy = sigscale + noise #noisy signal
        scdata = np.array([sigscale, noisy, t])
        
        #SEARCHING FOR WHICH MODES TO USE AS FILTER - agnostic method
    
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

        opout[row,0] = CalcSNR0
        opout[row,1] = Qmax
        opout[row,2] = f1
        opout[row,3] = f2
        opout[row,4] = ta1
        opout[row,5] = ta2
        opout[row,6] = ampest0[0]
        opout[row,7] = ampest0[2]
        opout[row,8] = ampest0[1]
        opout[row,9] = ampest0[3]

        #ASSIGN f AND tau TO MODES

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
        
        opout[row,10] = m1
        opout[row,11] = m2                
        
        if m1==m2 and m1==0:
            m2=1
        
        if m1!=0 and m2!=0:
            if m2==1 or m2==2:
                m2=0
            else:
                m1=0
        
        mode = np.array([modes[m1], modes[m2]])
        opout[row,12] = m1
        opout[row,13] = m2
        
        #ANALYSE WITH THESE MODES FOR PARAMETERS - Kerr method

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

        opout[row,14] = CalSNR1
        opout[row,15] = Qmax
        opout[row,16] = Mest[0]
        opout[row,17] = aest[0]
        opout[row,18] = ampest1[0]
        opout[row,19] = ampest1[2]
        opout[row,20] = ampest1[1]
        opout[row,21] = ampest1[3]
        opout[row,22] = DQmax

        #CHECK IF DQ LARGE ENOUGH - IF NOT THEN ANALYSE WITH FUNDAMENTAL MODE

        fund = 0
        if m2==1 or m1==1:
            opout[row,23] = DQmax-20
            if DQmax<20:
                fund = 1
        if m2==2 or m1==2:
            opout[row,23] = DQmax-40
            if DQmax<40:
                fund = 1
        if m2==3 or m1==3:
            if CalSNR1<25:
                opout[row,23] = DQmax-25
                if DQmax<60:
                    fund = 1
            else:
                opout[row,23] = DQmax-11
                if DQmax<11:
                    fund = 1
        if m2==4 or m1==4:
            if CalSNR1<15:
                opout[row,23] = DQmax-30
                if DQmax<30:
                    fund = 1
            else:
                opout[row,23] = DQmax-7
                if DQmax<7:
                    fund = 1
        if m2==5 or m1==5:
            if CalSNR1<20:
                opout[row,23] = DQmax-30
                if DQmax<30:
                    fund = 1
            else:
                opout[row,23] = DQmax-8
                if DQmax<8:
                    fund = 1
        if m2==6 or m1==6:
            if CalSNR1<10:
                opout[row,23] = DQmax-15
                if DQmax<15:
                    fund = 1
            else:
                opout[row,23] = DQmax-6
                if DQmax<6:
                    fund = 1

        opout[row,24] = fund

        if fund==1:
            mode = np.array([[2,2,0]])
            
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
            Qmax = np.max(Q)
            
            #CALCULATING SNR
            CalSNR1 = np.sqrt(2*Qmax-2)
            
            opout[row,25] = CalSNR1
            opout[row,26] = Qmax
            opout[row,27] = Mest[0]
            opout[row,28] = aest[0]
            opout[row,29] = ampest1[0]
            opout[row,30] = ampest1[1]
        x=x+1
    z=z+1

header = 'ftCalc_SNR, ftQmax, f1, f2, ta1, ta2, ftA11, ftA12, ftA21, ftA22, initial_m1est, initial_m2est, final_m1est, final_m2est, MaCalc_SNR, MaQmax, Mest, aest, MaA11, MaA12, MaA21, MaA22, DQ, diffDQ, if_fund, fundCalc_SNR, fundQmax, fundMest, fundaest, fundA1, fundA2'
np.savetxt(f'CombOutput_{sigmode[0]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opout, delimiter=',', header=header, comments='')
headerin = 'Desires_SNR, m1, m2, A11, A12, A21, A22'
np.savetxt(f'CombInput_{sigmode[0]}_{np.min(dsnrran)}-{np.max(dsnrran)}_{loop}_{Mo}_{aBH}.csv', opin, delimiter=',', header=headerin, comments='')
