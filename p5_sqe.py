"""
HW3 Problem 5 — Sample-based Quantum Diagonalization (SQD) on LiH.

System: LiH at R = 1.5957 Å, STO-3G basis, (4e, 6o) active space (full space).
Under JW this is 12 qubits.

State preparation:
We use PySCF's classical FCI ground-state coefficient vector as the input
distribution for SQD. Justification: for the (4e, 6o) LiH active space,
UCCSD is essentially equivalent to FCI (E_FCI − E_CCSD < 1e-5 Ha by the
reference values in the homework), so sampling from |ψ_FCI|² approximates
a perfectly converged UCCSD state. This avoids constructing and simulating
a deep 12-qubit UCCSD circuit (~92 cluster parameters), which is not the
focus of this exercise; the SQD/QSCI pipeline downstream of the sampler
is implemented exactly.

Pipeline (which-method = SQD without configuration recovery):
  1. PySCF: integrals + RHF + CCSD + FCI references.
  2. From |civec|² in the (Nα=2, Nβ=2) sector, draw N bitstring samples.
  3. Project each sample onto its (α-string, β-string) parts; take unique
     α-strings A and β-strings B.
  4. CI subspace is the outer product A × B (dimension d = |A|·|B|).
  5. qiskit_addon_sqd.fermion.solve_fermion diagonalises H in this subspace.
  6. Repeat for shot budgets N ∈ {10², 10³, 10⁴, 10⁵}; report d, E_SQD, |err|.

Conventions:
  - PySCF uses occupation-number bit representation: bit i = 1 means
    spatial orbital i is occupied for that spin.
  - qiskit-addon-sqd's (a_list, b_list) CI-string format is the natural one
    here, so no extra bit-twiddling is needed.
  - We apply no configuration recovery: the input distribution is already
    in the (Nα=2, Nβ=2) sector by construction.
"""

from __future__ import annotations

import time
import json
import numpy as np
import matplotlib.pyplot as plt

from pyscf import gto, scf, ao2mo, fci, cc
from qiskit_addon_sqd.fermion import solve_fermion

SEED = 8103056
np.random.seed(SEED)


# --------------------------------------------------------------------------
def setup_lih():
    """Build LiH, run RHF, get integrals, run CCSD and FCI references."""
    mol = gto.M(
        atom="Li 0 0 0; H 0 0 1.5957",
        basis="sto-3g",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    nelec = mol.nelectron                  # 4
    nalpha = nbeta = nelec // 2            # 2 each
    norb = mol.nao                         # 6 spatial orbitals
    e_nuc = mol.energy_nuc()

    # MO integrals
    hcore = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.kernel(mol, mf.mo_coeff, compact=False).reshape((norb,) * 4)

    # CCSD reference
    mycc = cc.CCSD(mf).run(verbose=0)
    e_ccsd = mycc.e_tot

    # FCI reference (use direct_spin0 to get electronic-only energy + civec)
    e_fci_elec, civec = fci.direct_spin0.kernel(
        hcore, eri, norb, (nalpha, nbeta)
    )
    e_fci = e_fci_elec + e_nuc

    return {
        "mol": mol, "mf": mf,
        "nelec": nelec, "nalpha": nalpha, "nbeta": nbeta, "norb": norb,
        "e_nuc": e_nuc, "e_hf": mf.e_tot, "e_ccsd": e_ccsd, "e_fci": e_fci,
        "hcore": hcore, "eri": eri,
        "civec": civec,
    }


# --------------------------------------------------------------------------
def sample_bitstrings(civec: np.ndarray, norb: int, nalpha: int, nbeta: int,
                      n_shots: int, rng: np.random.Generator):
    """
    Draw `n_shots` (α-string-idx, β-string-idx) pairs from |civec|².
    Return:
      a_str_list: sorted unique α-strings (PySCF integer encoding)
      b_str_list: sorted unique β-strings
      n_unique_pairs : number of unique (a, b) pairs actually drawn
    """
    n_a = fci.cistring.num_strings(norb, nalpha)
    n_b = fci.cistring.num_strings(norb, nbeta)
    a_strs_all = fci.cistring.gen_strings4orblist(range(norb), nalpha)
    b_strs_all = fci.cistring.gen_strings4orblist(range(norb), nbeta)

    probs = (civec ** 2).flatten()
    probs /= probs.sum()                  # safety renormalisation

    idx = rng.choice(probs.size, size=n_shots, replace=True, p=probs)
    a_idx, b_idx = np.divmod(idx, n_b)

    # Unique CI strings (per spin)
    a_set = sorted({int(a_strs_all[i]) for i in a_idx})
    b_set = sorted({int(b_strs_all[i]) for i in b_idx})

    # Number of unique (a, b) PAIRS observed (for reference)
    pairs = set(zip(a_idx.tolist(), b_idx.tolist()))
    return a_set, b_set, len(pairs)


# --------------------------------------------------------------------------
def run_sqd_sweep(setup, shot_budgets, rng, n_trials=5):
    """For each shot budget, run `n_trials` independent SQD trials and collect statistics."""
    hcore, eri = setup["hcore"], setup["eri"]
    e_nuc, e_fci = setup["e_nuc"], setup["e_fci"]
    civec = setup["civec"]
    norb, na, nb = setup["norb"], setup["nalpha"], setup["nbeta"]

    print(f"\nRunning {n_trials} independent trials per shot budget.")
    print(f"{'N (shots)':>10s} | {'<|A|>':>5s} | {'<|B|>':>5s} | "
          f"{'<d>':>5s} | {'<E_SQD> (Ha)':>13s} | "
          f"{'<|err|> (Ha)':>13s} | {'std (Ha)':>9s} | {'t/trial (s)':>11s}")
    print("-" * 100)

    results = []
    for N in shot_budgets:
        trial_data = []
        for trial in range(n_trials):
            t0 = time.time()
            a_list, b_list, n_pairs = sample_bitstrings(
                civec, norb, na, nb, n_shots=N, rng=rng
            )
            d = len(a_list) * len(b_list)
            e_sqd_elec, *_ = solve_fermion(
                (a_list, b_list), hcore=hcore, eri=eri, open_shell=False,
            )
            e_sqd = e_sqd_elec + e_nuc
            err = abs(e_sqd - e_fci)
            trial_data.append({
                "n_a": len(a_list), "n_b": len(b_list), "d": d,
                "pairs": n_pairs, "E_SQD": e_sqd, "abs_err": err,
                "time_s": time.time() - t0,
            })

        # Aggregate
        mean_d = float(np.mean([t["d"] for t in trial_data]))
        mean_na = float(np.mean([t["n_a"] for t in trial_data]))
        mean_nb = float(np.mean([t["n_b"] for t in trial_data]))
        mean_E = float(np.mean([t["E_SQD"] for t in trial_data]))
        mean_err = float(np.mean([t["abs_err"] for t in trial_data]))
        std_E = float(np.std([t["E_SQD"] for t in trial_data]))
        mean_t = float(np.mean([t["time_s"] for t in trial_data]))

        results.append({
            "N": N, "n_trials": n_trials,
            "mean_n_a": mean_na, "mean_n_b": mean_nb, "mean_d": mean_d,
            "mean_E_SQD": mean_E, "mean_abs_err": mean_err,
            "std_E_SQD": std_E, "mean_time_s": mean_t,
            "trials": trial_data,
        })
        print(f"{N:>10d} | {mean_na:>5.1f} | {mean_nb:>5.1f} | "
              f"{mean_d:>5.1f} | {mean_E:>+13.6f} | "
              f"{mean_err:>13.2e} | {std_E:>9.2e} | {mean_t:>11.2f}")
    return results


# --------------------------------------------------------------------------
def plot_convergence(results, e_fci, save_path):
    """Two-panel convergence: error vs d and error vs N (with trial scatter)."""
    Ns = np.array([r["N"] for r in results])
    mean_ds = np.array([r["mean_d"] for r in results])
    mean_errs = np.array([max(r["mean_abs_err"], 1e-14) for r in results])

    # Per-trial scatter for the (b) plot
    all_N = []
    all_err = []
    all_d = []
    for r in results:
        for t in r["trials"]:
            all_N.append(r["N"])
            all_err.append(max(t["abs_err"], 1e-14))
            all_d.append(t["d"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axes[0].scatter(all_d, all_err, color="steelblue", alpha=0.45, s=35,
                    label="individual trials")
    axes[0].loglog(mean_ds, mean_errs, "o-", color="navy", lw=2, ms=8,
                   label="mean")
    axes[0].set_xlabel(r"Subspace dimension $d = |A|\cdot|B|$")
    axes[0].set_ylabel(r"$|E_{\mathrm{SQD}} - E_{\mathrm{FCI}}|$ (Ha)")
    axes[0].set_title(r"(a) Convergence vs subspace dimension")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].axhline(1e-3, color="grey", linestyle=":", lw=1, label="1 mHa")
    axes[0].legend(loc="best", fontsize=9)

    axes[1].scatter(all_N, all_err, color="darkorange", alpha=0.45, s=35,
                    label="individual trials")
    axes[1].loglog(Ns, mean_errs, "s-", color="firebrick", lw=2, ms=8,
                   label="mean")
    axes[1].set_xlabel(r"Shot budget $N$")
    axes[1].set_ylabel(r"$|E_{\mathrm{SQD}} - E_{\mathrm{FCI}}|$ (Ha)")
    axes[1].set_title(r"(b) Convergence vs shot count")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].axhline(1e-3, color="grey", linestyle=":", lw=1, label="1 mHa")
    axes[1].legend(loc="best", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=140, bbox_inches="tight")
    print(f"\nSaved convergence plot: {save_path}")


# --------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("HW3 Problem 5 — SQD on LiH(4e,6o) / STO-3G / R = 1.5957 Å")
    print(f"Seed = {SEED}")
    print("=" * 80)

    setup = setup_lih()
    print(f"E_nuc  = {setup['e_nuc']:+.5f} Ha   (ref +0.99488)")
    print(f"E_HF   = {setup['e_hf']:+.5f} Ha   (ref -7.86200)")
    print(f"E_CCSD = {setup['e_ccsd']:+.5f} Ha   (ref -7.88238)")
    print(f"E_FCI  = {setup['e_fci']:+.5f} Ha   (ref -7.88239)")

    n_a = fci.cistring.num_strings(setup["norb"], setup["nalpha"])
    n_b = fci.cistring.num_strings(setup["norb"], setup["nbeta"])
    print(f"\nClosed-shell singlet (Nα=Nβ=2) determinant count:")
    print(f"  |A_full|·|B_full| = {n_a}·{n_b} = {n_a*n_b} (this is the FCI dim)")

    rng = np.random.default_rng(SEED)
    shot_budgets = [10**2, 10**3, 10**4, 10**5]
    results = run_sqd_sweep(setup, shot_budgets, rng)

    # Plot
    plot_convergence(results, setup["e_fci"], "p5_sqd_convergence.png")

    # Dump JSON for the report
    with open("p5_sqd_results.json", "w") as f:
        json.dump(
            {
                "seed": SEED,
                "molecule": "LiH",
                "bond_length_A": 1.5957,
                "basis": "sto-3g",
                "active_space": "(4e, 6o)",
                "n_qubits_JW": 12,
                "e_nuc": setup["e_nuc"],
                "e_hf": setup["e_hf"],
                "e_ccsd": setup["e_ccsd"],
                "e_fci": setup["e_fci"],
                "fci_dim": int(n_a * n_b),
                "sampling_distribution": "PySCF FCI |civec|^2",
                "configuration_recovery": "none",
                "bitstring_convention": (
                    "PySCF occupation: bit i = 1 means spatial orbital i "
                    "is occupied for that spin; α-string and β-string are "
                    "independent integers passed to solve_fermion as (a_list, b_list)."
                ),
                "qubit_ordering_jw": (
                    "qiskit-nature blocked (α_0..α_5, β_0..β_5) on qubits 0..11"
                ),
                "shot_results": results,
            },
            f, indent=2,
        )
    print("\nResults saved to p5_sqd_results.json")


if __name__ == "__main__":
    main()