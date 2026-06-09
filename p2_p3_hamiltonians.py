"""
HW3 Problems 2 & 3: JW / BK / Parity-tapered Hamiltonians for H2.

Builds the H2 (STO-3G, R = 0.7414 Å) electronic Hamiltonian, applies three
fermion-to-qubit mappings, and verifies they share the same closed-shell
singlet (N_α = N_β = 1) ground state.

Mappings used (qiskit-nature 0.7):
  - JordanWignerMapper          -> 4 qubits
  - BravyiKitaevMapper          -> 4 qubits
  - ParityMapper(num_particles) -> 2 qubits (2-qubit tapering)
"""

from __future__ import annotations

import time
import numpy as np

from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import (
    BravyiKitaevMapper, JordanWignerMapper, ParityMapper,
)
from qiskit_nature.units import DistanceUnit
from qiskit.quantum_info import SparsePauliOp

SEED = 8103056


# --------------------------------------------------------------------------- #
def get_h2_problem():
    """STO-3G H2 at equilibrium via PySCFDriver."""
    driver = PySCFDriver(
        atom="H 0 0 0; H 0 0 0.7414",
        basis="sto3g",
        charge=0,
        spin=0,
        unit=DistanceUnit.ANGSTROM,
    )
    problem = driver.run()
    return problem


# --------------------------------------------------------------------------- #
def summarize_pauli(op: SparsePauliOp, name: str):
    """Print qubit count, term count, and max Pauli weight."""
    paulis = op.paulis
    n_qubits = op.num_qubits

    # Count NON-identity terms only (drop the global I*coeff)
    non_id_terms = 0
    max_weight = 0
    weights = []
    for p in paulis:
        weight = int(np.sum(np.array(p.x, dtype=int) | np.array(p.z, dtype=int)))
        weights.append(weight)
        if weight > 0:
            non_id_terms += 1
            max_weight = max(max_weight, weight)

    print(f"\n[{name}]")
    print(f"  qubits         : {n_qubits}")
    print(f"  total terms    : {len(paulis)}")
    print(f"  non-id  terms  : {non_id_terms}")
    print(f"  max Pauli wt.  : {max_weight}")
    return {
        "name": name,
        "n_qubits": n_qubits,
        "n_terms": len(paulis),
        "n_non_id": non_id_terms,
        "max_weight": max_weight,
    }


# --------------------------------------------------------------------------- #
def lowest_eigenvalues(op: SparsePauliOp, k: int = 4):
    """Return the k lowest eigenvalues of `op` (dense diag for 4-qubit ops)."""
    mat = op.to_matrix()
    eigs = np.linalg.eigvalsh(mat)
    return np.sort(eigs)[:k]


def projected_eigenvalues_in_sector(
    op: SparsePauliOp, n_alpha: int, n_beta: int, n_spatial: int
):
    """
    Return ALL eigenvalues in the (N_alpha=n_alpha, N_beta=n_beta) sector
    of a JW Hamiltonian on (2*n_spatial) qubits.
    JW convention (qiskit-nature): qubit ordering is [α_0, ..., α_{M-1},
    β_0, ..., β_{M-1}] (block ordering).
    """
    n_qubits = op.num_qubits
    assert n_qubits == 2 * n_spatial

    # Find basis states with the right particle number per spin sector.
    keep = []
    for k in range(2**n_qubits):
        bits = [(k >> i) & 1 for i in range(n_qubits)]
        na = sum(bits[:n_spatial])
        nb = sum(bits[n_spatial:])
        if na == n_alpha and nb == n_beta:
            keep.append(k)

    H_full = op.to_matrix()
    H_sector = H_full[np.ix_(keep, keep)]
    eigs = np.linalg.eigvalsh(H_sector)
    return np.sort(eigs.real)


# --------------------------------------------------------------------------- #
def main():
    print("=" * 64)
    print("HW3 Problems 2 & 3 — H2 / STO-3G / R = 0.7414 Å")
    print(f"Seed = {SEED} (irrelevant here; integrals are deterministic)")
    print("=" * 64)

    problem = get_h2_problem()
    e_nuc = problem.nuclear_repulsion_energy
    fermionic_op = problem.hamiltonian.second_q_op()

    print(f"E_nuc = {e_nuc:+.8f} Ha")
    print(f"Number of spatial orbitals = {problem.num_spatial_orbitals}")
    print(f"Number of particles        = {problem.num_particles}")

    # ----- Build the three Hamiltonians -------------------------------------
    jw_mapper = JordanWignerMapper()
    bk_mapper = BravyiKitaevMapper()
    par_mapper = ParityMapper(num_particles=problem.num_particles)

    H_jw = jw_mapper.map(fermionic_op)
    H_bk = bk_mapper.map(fermionic_op)
    H_par = par_mapper.map(fermionic_op)

    # Strip tiny numerical noise
    H_jw = H_jw.simplify(atol=1e-10)
    H_bk = H_bk.simplify(atol=1e-10)
    H_par = H_par.simplify(atol=1e-10)

    info_jw = summarize_pauli(H_jw, "Jordan-Wigner")
    info_bk = summarize_pauli(H_bk, "Bravyi-Kitaev")
    info_par = summarize_pauli(H_par, "2-qubit parity-tapered")

    # ----- Print JW Hamiltonian Pauli terms ---------------------------------
    print("\n--- JW Hamiltonian (electronic part, sorted by |coeff|) ---")
    pauli_list = sorted(
        zip(H_jw.paulis.to_labels(), H_jw.coeffs),
        key=lambda x: -abs(x[1]),
    )
    for label, c in pauli_list:
        print(f"  {label:<10s}  {c.real:+.8f}")

    # ----- Print BK Hamiltonian Pauli terms ---------------------------------
    print("\n--- BK Hamiltonian (electronic part, sorted by |coeff|) ---")
    for label, c in sorted(
        zip(H_bk.paulis.to_labels(), H_bk.coeffs),
        key=lambda x: -abs(x[1]),
    ):
        print(f"  {label:<10s}  {c.real:+.8f}")

    # ----- Print parity-tapered Hamiltonian ---------------------------------
    print("\n--- 2-qubit parity-tapered Hamiltonian ---")
    for label, c in sorted(
        zip(H_par.paulis.to_labels(), H_par.coeffs),
        key=lambda x: -abs(x[1]),
    ):
        print(f"  {label:<6s}  {c.real:+.8f}")

    # ----- Compare eigenvalues in the N_α=N_β=1 sector ----------------------
    print("\n=== Eigenvalues in N_α = N_β = 1 sector  (electronic only) ===")

    # Build the spin-number operators N_α and N_β in the FermionicOp picture,
    # then map them through each mapper. This gives the correct sector
    # projector for *any* mapping (JW, BK, parity).
    from qiskit_nature.second_q.operators import FermionicOp
    n_so = 2 * problem.num_spatial_orbitals  # spin orbitals
    M = problem.num_spatial_orbitals

    # Number operators (FermionicOp uses single-string keys "+_i -_i")
    N_alpha_fop = FermionicOp(
        {f"+_{i} -_{i}": 1.0 for i in range(M)}, num_spin_orbitals=n_so
    )
    N_beta_fop = FermionicOp(
        {f"+_{i} -_{i}": 1.0 for i in range(M, n_so)}, num_spin_orbitals=n_so
    )

    def sector_eigs(H_qubit, mapper, target_a=1, target_b=1, tol=1e-6):
        """Eigenvalues of H restricted to the (N_α=target_a, N_β=target_b) sector."""
        N_a = mapper.map(N_alpha_fop).to_matrix()
        N_b = mapper.map(N_beta_fop).to_matrix()
        # Diagonalise the (Na, Nb) operators (they commute with H and each other).
        eig_a = np.diag(N_a).real  # diagonal in computational basis for JW & parity
        eig_b = np.diag(N_b).real
        # If not exactly diagonal (BK case), find eigenbasis and rotate H.
        if not (np.allclose(N_a - np.diag(eig_a), 0)
                and np.allclose(N_b - np.diag(eig_b), 0)):
            # Diagonalise N_a + 10*N_b which is also diagonalisable simultaneously
            comb = N_a + 10 * N_b
            w, U = np.linalg.eigh(comb)
            Na_rot = (U.conj().T @ N_a @ U).real.diagonal()
            Nb_rot = (U.conj().T @ N_b @ U).real.diagonal()
            H_rot = U.conj().T @ H_qubit.to_matrix() @ U
            mask = (np.abs(Na_rot - target_a) < tol) & (np.abs(Nb_rot - target_b) < tol)
            idx = np.where(mask)[0]
            H_sector = H_rot[np.ix_(idx, idx)]
        else:
            mask = (np.abs(eig_a - target_a) < tol) & (np.abs(eig_b - target_b) < tol)
            idx = np.where(mask)[0]
            H_sector = H_qubit.to_matrix()[np.ix_(idx, idx)]
        return np.sort(np.linalg.eigvalsh(H_sector).real), len(idx)

    eigs_jw_sector, dim_jw = sector_eigs(H_jw, jw_mapper)
    eigs_bk_sector, dim_bk = sector_eigs(H_bk, bk_mapper)
    eigs_par = np.sort(np.linalg.eigvalsh(H_par.to_matrix()).real)
    dim_par = H_par.num_qubits  # 2 qubits, dim 4

    print(f"\n  Fermionic / JW : {eigs_jw_sector}  (sector dim = {dim_jw})")
    print(f"  Bravyi-Kitaev  : {eigs_bk_sector}  (sector dim = {dim_bk})")
    print(f"  Parity-tapered : {eigs_par}  (full Hilbert dim = {2**dim_par})")

    print("\n=== Total energies (sector eigvals + E_nuc) ===")
    print(f"  JW       : {eigs_jw_sector + e_nuc}")
    print(f"  BK       : {eigs_bk_sector + e_nuc}")
    print(f"  Parity   : {eigs_par + e_nuc}")
    print(f"  E_FCI    = {eigs_jw_sector[0] + e_nuc:+.6f} Ha  "
          f"(reference -1.13727 Ha)")

    eigs_jw_full = np.sort(np.linalg.eigvalsh(H_jw.to_matrix()).real)
    eigs_bk_full = np.sort(np.linalg.eigvalsh(H_bk.to_matrix()).real)
    delta_jw_bk_full = np.max(np.abs(eigs_jw_full - eigs_bk_full))
    delta_jw_bk_sec = np.max(np.abs(eigs_jw_sector - eigs_bk_sector))
    delta_par = np.max(np.abs(eigs_jw_sector - eigs_par))
    print(f"\n  max|JW full - BK full|             = {delta_jw_bk_full:.2e}")
    print(f"  max|JW sector - BK sector|         = {delta_jw_bk_sec:.2e}")
    print(f"  max|JW sector - Parity sector|     = {delta_par:.2e}")

    # ----- Final comparison table -------------------------------------------
    print("\n" + "=" * 64)
    print("Mapping comparison table (Problem 2(d))")
    print("=" * 64)
    print(f"{'Mapping':<24s}{'#qubits':>10s}{'#non-id':>10s}{'max wt':>10s}")
    for info in [info_jw, info_bk, info_par]:
        print(f"{info['name']:<24s}{info['n_qubits']:>10d}"
              f"{info['n_non_id']:>10d}{info['max_weight']:>10d}")


if __name__ == "__main__":
    main()