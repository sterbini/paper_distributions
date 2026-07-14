# %%
# /Users/guidosterbini/fcc-ee-heb/miniforge3/envs/xsuite_env/bin/python
1+1
# %%
"""
Minimal example: W (normalization) matrix of a FODO cell with a skew quadrupole.

The 4D one-turn matrix R is linearly normalized as

    R = W . Rot(mu_x, mu_y) . W^-1

where Rot is block-diagonal with 2x2 rotations by the phase advances and W is
symplectic (W^T S W = S). The skew quad couples the planes, so W acquires
non-zero off-diagonal 2x2 blocks.
"""

import numpy as np
import xtrack as xt

# %%
# ---------------------------------------------------------------------------
# Build a thick FODO cell with a thin skew quadrupole in the middle
# ---------------------------------------------------------------------------
lcell = 20.0          # m
lq = 0.5              # m, quad length
f = 0.25 * lcell / np.sin(np.pi / 4)   # ~90 deg/cell focal length (thin-lens)
k1 = 1.0 / (f * lq)
k1d = 1.15 * k1   # asymmetric QD to split the tunes (stay off qx - qy = 0)

k1s_int = 5e-3        # integrated skew-quad strength [1/m] (thin)

ld = (lcell - 2 * lq) / 4  # four equal drifts

env = xt.Environment()
line = env.new_line(components=[
    env.new('qf.h1', xt.Quadrupole, k1=k1, length=lq / 2),
    env.new('d1',    xt.Drift,      length=ld),
    env.new('sq',    xt.Multipole,  knl=[0.0, 0.0], ksl=[0.0, k1s_int]),
    env.new('d2',    xt.Drift,      length=ld),
    env.new('qd',    xt.Quadrupole, k1=-k1d, length=lq),
    env.new('d3',    xt.Drift,      length=ld),
    env.new('d4',    xt.Drift,      length=ld),
    env.new('qf.h2', xt.Quadrupole, k1=k1, length=lq / 2),
])
line.particle_ref = xt.Particles(p0c=450e9)  # 450 GeV protons

# ---------------------------------------------------------------------------
# Twiss (4d: no RF in the line) and extraction of W at the start of the cell
# ---------------------------------------------------------------------------
tw = line.twiss4d(strengths=True)

W = tw.W_matrix[0]         # 6x6 normalization matrix at s = 0
print(f'qx = {tw.qx:.6f}, qy = {tw.qy:.6f}')
print(f'|C-| = {tw.c_minus:.6e}  (coupling closest-tune-approach)')

np.set_printoptions(precision=4, suppress=True, linewidth=120)
print('\nW matrix (4x4 transverse block):')
print(W[:4, :4])

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
# 1) Symplecticity: W^T S W = S
S = np.zeros((6, 6))
for i in range(3):
    S[2 * i, 2 * i + 1] = 1.0
    S[2 * i + 1, 2 * i] = -1.0
print('\nmax |W^T S W - S| =', np.max(np.abs(W.T @ S @ W - S)))

# 2) Normalization: W^-1 R W is a pure block rotation by (mu_x, mu_y)
RR = line.get_R_matrix(particle_on_co=tw.particle_on_co)['R_matrix']
N = np.linalg.inv(W) @ RR @ W

def rot(mu):
    c, s = np.cos(2 * np.pi * mu), np.sin(2 * np.pi * mu)
    return np.array([[c, s], [-s, c]])

R_expected = np.zeros((4, 4))
R_expected[:2, :2] = rot(tw.qx)
R_expected[2:, 2:] = rot(tw.qy)
print('max |W^-1 R W - Rot(mu)| (4x4) =',
      np.max(np.abs(N[:4, :4] - R_expected)))

# 3) Off-block coupling content of W (zero if k1s_int -> 0)
print('\ncoupling blocks of W:')
print('||W_xy|| =', np.linalg.norm(W[:2, 2:4]),
      '  ||W_yx|| =', np.linalg.norm(W[2:4, :2]))
# %%
