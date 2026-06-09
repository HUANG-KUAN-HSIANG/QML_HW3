"""
HW3 Problem 3(a): STO-3G integrals for H2 at R = 0.7414 Å.

Computes one- and two-electron integrals in the canonical RHF molecular-orbital
basis using PySCF, then writes the symmetry-unique values used in the report.

Convention:
  - Spatial MOs ψ1=σ_g, ψ2=σ_u  (one-based indexing in the report).
  - Physicists' notation ⟨pq|rs⟩ from chemists' (pr|qs) via ⟨pq|rs⟩ = (pr|qs).
"""

import numpy as np
from pyscf import ao2mo, gto, scf

SEED = 8103056  # student ID (not used here; integrals are deterministic)


def run():
    # --- 1. Build molecule and run RHF ----------------------------------------
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.7414",
        basis="sto-3g",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
    )
    mf = scf.RHF(mol).run()

    # --- 2. AO->MO transformation -------------------------------------------
    C = mf.mo_coeff                         # (n_ao, n_mo)
    h_ao = mf.get_hcore()                   # one-electron Hamiltonian in AO basis
    h_mo = C.T @ h_ao @ C                   # transform to MO basis
    eri_mo = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])  # chemists' (pq|rs)
    e_nuc = mol.energy_nuc()
    e_rhf = mf.e_tot

    # --- 3. Convert (pq|rs)_chem -> ⟨pq|rs⟩_phys for real orbitals -----------
    #   chemists' (pq|rs) = ∫ φ_p(1) φ_q(1) r12^-1 φ_r(2) φ_s(2) d1 d2
    #   physicists'  ⟨pq|rs⟩ = ∫ φ_p*(1) φ_q*(2) r12^-1 φ_r(1) φ_s(2) d1 d2
    #   Relation:    ⟨pq|rs⟩ = (pr|qs)
    n = C.shape[1]
    eri_phys = np.zeros((n, n, n, n))
    for p in range(n):
        for q in range(n):
            for r in range(n):
                for s in range(n):
                    eri_phys[p, q, r, s] = eri_mo[p, r, q, s]

    # --- 4. Report symmetry-unique values ------------------------------------
    print("=" * 60)
    print("STO-3G H2 at R = 0.7414 Å (RHF reference)")
    print("=" * 60)
    print(f"E_nuc        = {e_nuc:+.8f} Ha")
    print(f"E_RHF (tot)  = {e_rhf:+.8f} Ha")
    print()
    print("One-electron integrals h_pq  (1-based: ψ_1 = σ_g, ψ_2 = σ_u):")
    for p in range(n):
        for q in range(p, n):
            print(f"  h[{p+1}{q+1}] = {h_mo[p, q]:+.8f} Ha")
    print()
    print("Two-electron integrals ⟨pq|rs⟩  (physicists', symmetry-unique):")
    unique = [(1, 1, 1, 1), (1, 1, 1, 2), (1, 1, 2, 2),
              (1, 2, 1, 2), (1, 2, 2, 2), (2, 2, 2, 2)]
    for (p, q, r, s) in unique:
        val = eri_phys[p-1, q-1, r-1, s-1]
        print(f"  ⟨{p}{q}|{r}{s}⟩ = {val:+.8f} Ha")

    # --- 5. Sanity check on symmetries (real orbitals) -----------------------
    print()
    print("Symmetry checks (should all be ~0):")
    print(f"  |⟨pq|rs⟩ - ⟨qp|sr⟩|_max = "
          f"{np.max(np.abs(eri_phys - eri_phys.transpose(1,0,3,2))):.2e}")
    print(f"  |⟨pq|rs⟩ - ⟨rs|pq⟩|_max = "
          f"{np.max(np.abs(eri_phys - eri_phys.transpose(2,3,0,1))):.2e}")

    return {
        "h": h_mo,
        "eri_phys": eri_phys,
        "e_nuc": e_nuc,
        "e_rhf": e_rhf,
    }


if __name__ == "__main__":
    run()