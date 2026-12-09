"""Independent checks of the heat-transfer results, with different discretisations of the same physics.

1. Cylinder, Re 20 and 40: temperature in P3 instead of P2, and plain Galerkin (no SUPG) instead of SUPG.
2. Cylinder Nu from the energy method (heat carried out of the domain) instead of the wall flux.
3. Tube bank, Re 100: developed-row Nu with P3 temperature and without SUPG.
4. Cylinder, Re 20 and 40 (production P2 + SUPG): global momentum balance (drag from the cylinder surface and from
   the weak residual vs. the momentum and stress fluxes through the outer boundaries) and local per-cell mass and
   energy imbalances.

Writes results/independent_checks.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem, la
from mpi4py import MPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hx import meshes                  # noqa: E402
from hx.solver import Problem, scalar  # noqa: E402

PR = 0.71
OUT = {'cylinder': {}, 'tube_bank_Re100': {}, 'cylinder_balances': {}}


def cyl(Re, **kw):
    msh, ft = meshes.cylinder()
    pr = Problem(msh, ft, {1: 'inlet', 2: 'outlet', 4: 'symmetry', 5: 'wall'}, 1.0 / Re,
                 lambda x: np.vstack([np.ones(x.shape[1]), np.zeros(x.shape[1])]), Pr=PR, wall_heated={5}, **kw)
    pr.solve_flow(steps=tuple(m for m in (16, 8, 4, 2, 1) if m / Re <= 2.0) or (1,))
    pr.solve_heat()
    alpha = 1.0 / Re / PR
    q_wall = pr.wall_heat([5])
    q_out = sum(pr.enthalpy_flow(t) + pr.diffusive_flow(t) for t in (1, 2, 4))
    return q_wall / (math.pi * alpha), q_out / (math.pi * alpha), pr


def cell_sums(form, pr):
    """Assemble a form linear in a DG0 test function: one number per (owned) cell."""
    b = fem.assemble_vector(fem.form(form))
    b.scatter_reverse(la.InsertMode.add)
    return b.array[:pr.msh.topology.index_map(2).size_local].copy()


def balances(pr):
    """Global momentum balance and local (per-cell) mass and energy imbalances of a solved cylinder case."""
    u, p, T, n = pr.w.sub(0), pr.w.sub(1), pr.T, pr.n
    nu, alpha = pr.nu, pr.nu / pr.Pr
    sigma = -p * ufl.Identity(2) + nu * (ufl.grad(u) + ufl.grad(u).T)
    # steady momentum: integral over the whole boundary of (u (u.n) - sigma n) = 0, and u = 0 on the cylinder, so
    # force on the cylinder = integral over the outer boundaries of (sigma n - u (u.n))
    outer = pr.ds((1, 2, 4))
    F_outer = np.array([scalar((ufl.dot(sigma, n)[i] - u[i] * ufl.dot(u, n)) * outer, pr.comm) for i in range(2)])
    F_surf, F_vol = pr.force(5), pr.force_volume(5)
    # local balances, per cell K: net flux through dK = integral over K of the divergence (own traces)
    V0 = fem.functionspace(pr.msh, ('DG', 0))
    v = ufl.TestFunction(V0)
    net_m = cell_sums(ufl.div(u) * v * ufl.dx, pr)
    gross_m = cell_sums(abs(ufl.dot(u, n)) * v * ufl.ds + (abs(ufl.dot(u('+'), n('+'))) * v('+')
                        + abs(ufl.dot(u('-'), n('-'))) * v('-')) * ufl.dS, pr)
    flux = u * T - alpha * ufl.grad(T)
    net_e = cell_sums(ufl.div(flux) * v * ufl.dx, pr)
    gross_e = cell_sums(abs(ufl.dot(flux, n)) * v * ufl.ds + (abs(ufl.dot(flux('+'), n('+'))) * v('+')
                        + abs(ufl.dot(flux('-'), n('-'))) * v('-')) * ufl.dS, pr)
    q_wall = pr.wall_heat([5])
    comm = pr.comm
    tot = lambda a: comm.allreduce(float(np.sum(a)), op=MPI.SUM)  # noqa: E731
    mx = lambda a: comm.allreduce(float(np.max(a)), op=MPI.MAX)   # noqa: E731
    return dict(
        drag_surface=float(F_surf[0]), drag_volume=float(F_vol[0]), drag_outer_momentum_budget=float(F_outer[0]),
        lift_surface=float(F_surf[1]), lift_outer_momentum_budget=float(F_outer[1]),
        drag_budget_vs_volume_rel=float(abs(F_outer[0] - F_vol[0]) / abs(F_vol[0])),
        drag_surface_vs_volume_rel=float(abs(F_surf[0] - F_vol[0]) / abs(F_vol[0])),
        mass_cell_net_over_gross_max=mx(np.abs(net_m) / gross_m),
        mass_cell_net_over_gross_L1=tot(np.abs(net_m)) / tot(gross_m),
        mass_global_net_over_inflow=abs(tot(net_m)) / abs(pr.flow_rate(1)),
        energy_cell_sum_abs_net_over_wall_heat=tot(np.abs(net_e)) / abs(q_wall),
        energy_cell_net_over_gross_L1=tot(np.abs(net_e)) / tot(gross_e),
        cells=int(pr.msh.topology.index_map(2).size_global))


print('1-2. single cylinder Nu: wall flux / energy method')
for Re in (20.0, 40.0):
    for label, kw in [('P2 + SUPG (production)', {}), ('P3 + SUPG', dict(heat_degree=3)),
                      ('P2 Galerkin, no SUPG', dict(supg=False))]:
        nw, ne, pr = cyl(Re, **kw)
        OUT['cylinder'].setdefault(f'Re={Re:g}', {})[label] = {'Nu_wall_flux': nw, 'Nu_energy_method': ne}
        print(f'   Re {Re:g}, {label:24s}: Nu wall flux {nw:.4f}, energy method {ne:.4f}', flush=True)
        if not kw:
            OUT['cylinder_balances'][f'Re={Re:g}'] = bal = balances(pr)
            print(f'      balances: {bal}', flush=True)

print('3. tube bank Re 100, developed rows (2-8)')
sys.path.insert(0, str(ROOT / 'scripts'))
import run_analysis as ra              # noqa: E402
for label, kw in [('P2 + SUPG (production)', {}), ('P3 + SUPG', dict(heat_degree=3)), ('P2 Galerkin', dict(supg=False))]:
    orig = ra.Problem
    ra.Problem = lambda *a, _kw=kw, **k: orig(*a, **{**k, **_kw})
    r = ra.bank_case(100.0)
    ra.Problem = orig
    print(f'   {label:24s}: Nu developed {r["Nu_developed"]:.4f}, first row {r["Nu_row1"]:.4f}, '
          f'energy balance {r["energy_balance_rel"]:.2e}', flush=True)
    OUT['tube_bank_Re100'][label] = {k: r[k] for k in ('Nu_developed', 'Nu_row1', 'energy_balance_rel')}

(ROOT / 'results' / 'independent_checks.json').write_text(json.dumps(OUT, indent=1))
