# BBHMerger-Analysis-MPhys-Codes
The simulation codes used to produce the MPhys report - "Evaluating a New Method for Analysing Binary Black Hole Merger Ringdowns"

### Modules
omega.py - A module that calculates the components of a ringdown signal and a range of frequencies and damping times depending on the modes and a range of remnant black holes parameters. 

MN.py - A module that calculates the Q statistic for up to 3 modes across a range of masses and spins. It also calculates the Q statistic for only the fundamental mode with a given mass and spin. Finally, it calculates the matricies N and M for a given mass and spin.

QftNewTest.py - A module to calculate the Q statistic using the agnostic method across a range of frequencies and damping times when assuming 1-3 modes to be present. Also calculates matricies N and M for given frequencies and damping times.

Fisher.py - A module that calculates the SNR of a signal and the standard deviations of the estimators for both the Kerr and agnostic method, using the Fisher matrix

Amp_Spec.py - A modules to calculate the amplitude spectrum of data and give the peaks of the spectrum.

### Simulation codes
#### Kerr Method:

Simulation.py - A code to simulate a signal with gaussian noise and analyse it using the Q and D statistics with the Kerr method over a range of SNRs.

NoiseSimulation.py - A code to analyse Gaussian noise with the Q and D statistic using the Kerr method.

#### Agnostic Method:

ftSimulation.py - A code to simulate a signal with gaussian noise and analyse it using the Q statistic with the agnostic method over a range of SNRs.

ftNoise.py - A code to analyse gaussian noise with the Q statistic using the agnostic method.

ftDQTesting.py - A code to simulate a signal in gaussian noise and analyse it using the D statistic at a range of SNRs

### Modes to be chosen from:
[2 2 0], [2 2 1], [2 1 0], [2 0 0], [3 3 0], [3 2 0], [4 4 0]

Corresponds to modecases of (0, 1, 2, 3, 4, 5, 6)
