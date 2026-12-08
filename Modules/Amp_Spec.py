# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 14:24:20 2026

@author: Aspen
"""
# MODULE FOR FINDING THE AMPLITUDE SPECTRUM OF DATA

import numpy as np
import scipy

def AmpSpec(data,dt):
    #DEFINING FUNCTIONS

    def pow2(i): #finds smallest 2^n>=i
        x=1 
        while x<i:
            x = x*2
        return x

    #CALCULATING AMPLITUDE SPECTRUM

    P=3

    n = pow2(len(data))*(1+P) #number used for n-point FFT

    C = np.fft.fft(data, n) #transform of the signal
    A = abs(C[0:int(n/2)]) #absolute value of C (FFT is symmetric so only take half)
    v = np.arange(0, n/2)/(n*dt) #frequency range to be plot over
    spec = np.array([np.log10(A), v]) # spectrum and frequency to plot
    
    peaks = scipy.signal.find_peaks(np.log10(A))[0]
    valpeak = np.zeros((2,len(peaks)))
    i=0
    while i<len(peaks):
        valpeak[0,i] = np.log10(A[peaks[i]])
        valpeak[1,i] = v[peaks[i]]
        i=i+1

    Peak = np.array([np.argmax(valpeak[0])]) #array of indecies where peaks lie

    i=0
    while i<len(valpeak[0]):
        if valpeak[0,i]>np.max(valpeak[0])-0.1 and valpeak[1,i]>(valpeak[1,np.max(Peak)]+50):
            Peak = np.append(Peak, i)
        i=i+1

    peak = valpeak[1,Peak] # frequency at which peaks occur
    return spec, peak
