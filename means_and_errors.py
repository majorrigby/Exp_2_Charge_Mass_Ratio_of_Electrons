import numpy as np
from scipy.stats import sem
import matplotlib.pyplot as plt

# Constants
mu_0 = (4*(np.pi))*10**(-7)
N_turns = 320
R_coils = 68*10**-3

# Importing data
I_coils, dI_coils, V_anode, dV_anode = np.loadtxt('values_for_B.txt', unpack=True)
x, y, dx, dy = np.loadtxt('values_for_r.txt', unpack=True)

# Convert to S.I units
x = x*10**-2
y = y*10**-2
dx = dx*10**-2
dy = dy*10**-2

# Defining functions for B and r
# As dB/di = constant, this can also be used to propagate dB
def B_func(i):
 B = ((4/5)**(3/2))*((mu_0*N_turns)/R_coils)*i
 return B

def r_func(x, y):
 r = (x**2 + y**2)/(2*y)
 return r

def dr_func(x, y):
 dr = np.sqrt(
  ((x/y)**2)*((dx)**2) +
  ((-(1/2)*(x**2/y**2)+(1/2))**2)*((dy)**2)
 )
 return dr

# Calculating values of B, dB, r and dr
B = B_func(I_coils)
dB = B_func(dI_coils)
r = r_func(x, y)
dr = dr_func(x, y)

# Anomalous values removed
remove_anom = [0, 1]
B = np.delete(B,remove_anom)
dB = np.delete(dB,remove_anom)
r = np.delete(r,remove_anom)
dr = np.delete(dr,remove_anom)
V_anode = np.delete(V_anode,remove_anom)
dV_anode = np.delete(dV_anode,remove_anom)

# Calculating values of 1/r and its error for graph
r_recip = 1/r
dr_recip = dr/r**2

# Defining functions for em and its error
def em_func(Va, B, r):
 em = (2*Va)/((B**2)*(r**2))
 return em

def dem_func(B, r):
 dem = np.sqrt(
  ((2/((B**2)*(r**2)))**2)*((dV_anode)**2) +
  ((-4/((B**3)*(r**2)))**2)*((dB)**2) +
  ((-4/((B**2)*(r**3)))**2)*((dr)**2)
 )
 return dem

# Calculating values of e/m and its error
em = em_func(V_anode, B, r)
dem = dem_func(B, r)

# Compute mean and SEM for e/m
mean_em = np.mean(em)
mean_dem = sem(em)

# Graphing:
fig, ax = plt.subplots(figsize=(8, 8), tight_layout=True)
ax.set_xlabel('Radius of Curvature [1/m]')
ax.set_ylabel('Magnetic Field Strength [T]')
slope, intercept = np.polyfit(r_recip, B, 1)
line_x = np.linspace(min(r_recip), max(r_recip), 100)
line_y = slope * line_x + intercept
plt.title('Plot of Magnetic Field Strength against Reciprocal of Radius of Curvature')
plt.plot(line_x, line_y, '--', color='black', label=f'Gradient: m = {slope}',)
ax.errorbar(r_recip, B, yerr=dB, xerr=dr_recip, fmt='s')
ax.legend()
plt.savefig('graph.png')
plt.show()

print(f'The values for B are: {B}\n ± {dB}\n')
print(f'The values for r are: {r}\n ± {dr}\n')
print(f'The values for e/m are: {em}\n ± {dem}\n')
print(f'The mean for e/m is: {mean_em}\n ± {mean_dem}\n')

# Creates a text file containing all relevant data and results.
with open("exp_data.txt", "w") as f:
 f.write(
  f'Constants:\n'
  f'mu_0 [H/m] = {mu_0}\n'
  f'N_turns = {N_turns}\n'
  f'R_coils [m] = {R_coils}\n\n'
  f'Values for B:\n'
  f'I_coils [A] = {I_coils}\n ± {dI_coils}\n\n'
  f'V_anode [V] = {V_anode}\n ± {dV_anode}\n\n'
  f'Values for r:\n'
  f'x [m] = {x}\n ± {dx}\n\n'
  f'y [m] = {y}\n ± {dy}\n\n'
  f'Experiment Results:\n'
  f'The values for B are [T]: {B}\n ± {dB}\n\n'
  f'The values for r are [m]: {r}\n ± {dr}\n\n'
  f'The values for e/m are [C/kg]: {em}\n ± {dem}\n\n'
  f'The mean for e/m is [C/kg]: {mean_em}\n ± {mean_dem}\n\n'
 )