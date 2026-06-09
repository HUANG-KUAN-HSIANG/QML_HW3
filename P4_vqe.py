"""
HW3 Problem 4: VQE on H2 / STO-3G / R = 0.7414 Å.

Runs VQE on four (ansatz, mapping) combinations with a *fixed* classical
optimizer, then estimates the ground-state energy at the noiseless optimum
with finite shots on ideal and noisy simulators (FakeBrisbane).

Shared optimizer settings (parts a–b):
  - method  = COBYLA
  - maxiter = 500
  - tol     = 1e-8       (passed as `tol`)
  - rhobeg  = 0.5        (initial trust-region step)
  - seed    = 8103056    (initialises Adam-free start: uniform[-0.1, 0.1])

For part (c):
  - Best 2-qubit circuit: UCCSD + parity-tapered (1 parameter).
  - Backends:
      ideal_aer  : qiskit-aer statevector simulator with finite shots
      noisy_aer  : qiskit-aer with NoiseModel.from_backend(FakeBrisbane)
  - Total shots: 10 and 10_000.
  - Shot allocation rule: Qiskit Estimator's default — Paulis are grouped
    by qubit-wise commutativity and shots are split equally per group.
"""

from __future__ import annotations

import time
import json
import numpy as np
from scipy.optimize import minimize

# Qiskit core ---------------------------------------------------------------
from qiskit import transpile
from qiskit.circuit.library import RealAmplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

# Qiskit Aer (shots + noise) -----------------------------------------------
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

# IBM fake backends ---------------------------------------------------------
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

# Chemistry (qiskit-nature) -------------------------------------------------
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper, ParityMapper
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.units import DistanceUnit

# --------------------------------------------------------------------------
SEED = 8103056
OPTIMIZER = "COBYLA"
MAX_ITER = 500
TOL = 1e-8
INIT_SPREAD = 0.1   # uniform(-0.1, 0.1) initial parameters
RHOBEG = 0.5

np.random.seed(SEED)


# --------------------------------------------------------------------------
# 1. Build the H2 problem and the two qubit Hamiltonians
# --------------------------------------------------------------------------
def get_h2_problem():
    driver = PySCFDriver(
        atom="H 0 0 0; H 0 0 0.7414",
        basis="sto3g",
        charge=0,
        spin=0,
        unit=DistanceUnit.ANGSTROM,
    )
    return driver.run()


def build_hamiltonians(problem):
    fermionic_op = problem.hamiltonian.second_q_op()
    mapper_jw = JordanWignerMapper()
    mapper_par = ParityMapper(num_particles=problem.num_particles)
    H_jw = mapper_jw.map(fermionic_op).simplify(atol=1e-10)
    H_par = mapper_par.map(fermionic_op).simplify(atol=1e-10)
    return {"jw": (H_jw, mapper_jw), "par": (H_par, mapper_par)}


# --------------------------------------------------------------------------
# 2. Build the four ansatzes (each begins from the Hartree–Fock reference)
# --------------------------------------------------------------------------
def build_uccsd(problem, mapper):
    hf = HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper)
    ansatz = UCCSD(
        problem.num_spatial_orbitals,
        problem.num_particles,
        mapper,
        initial_state=hf,
    )
    return ansatz.decompose()


def build_real_amp(problem, mapper, num_qubits, reps=1):
    """HF state preparation followed by a real-amplitude (Ry+CNOT) ansatz."""
    hf = HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper)
    ra = RealAmplitudes(num_qubits, entanglement="linear", reps=reps)
    qc = hf.compose(ra)
    return qc.decompose()


# --------------------------------------------------------------------------
# 3. Noiseless VQE driver (COBYLA + StatevectorEstimator)
# --------------------------------------------------------------------------
def run_vqe(ansatz, hamiltonian, label, seed=SEED):
    """Returns dict with optimised energy, params, evaluations, time."""
    estimator = StatevectorEstimator()
    energy_history: list[float] = []
    n_eval = [0]

    def cost(theta_vec):
        n_eval[0] += 1
        pub = (ansatz, hamiltonian, [list(theta_vec)])
        job = estimator.run([pub])
        ev = float(np.real(job.result()[0].data.evs[0]))
        energy_history.append(ev)
        return ev

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-INIT_SPREAD, INIT_SPREAD, size=ansatz.num_parameters)

    t0 = time.time()
    result = minimize(
        cost,
        x0,
        method=OPTIMIZER,
        tol=TOL,
        options={"maxiter": MAX_ITER, "rhobeg": RHOBEG, "disp": False},
    )
    elapsed = time.time() - t0

    return {
        "label": label,
        "E_opt": float(result.fun),
        "params_opt": result.x.tolist(),
        "n_params": int(ansatz.num_parameters),
        "n_evals": int(n_eval[0]),
        "time_s": float(elapsed),
        "history": energy_history,
        "converged": bool(result.success),
        "message": str(result.message),
    }


def exact_ground_state(H_qubit):
    """Exact lowest eigenvalue of a SparsePauliOp."""
    return float(np.linalg.eigvalsh(H_qubit.to_matrix()).min())


# --------------------------------------------------------------------------
# 4. Finite-shot / noisy estimation at the noiseless optimum
#
# We construct a *proper* shot-based estimator: each Pauli term is measured
# in its appropriate basis (with basis-change gates appended), the circuit
# is executed on the AerSimulator with the specified shot budget and noise
# model, and the energy is computed from empirical bitstring counts.
# QWC-commuting Paulis share a single measurement circuit (Qiskit-style
# "qubit-wise commuting" grouping). Shots are distributed equally across
# groups: shots_per_group = total_shots // n_groups.
# --------------------------------------------------------------------------
def _group_paulis_qwc(pauli_labels, n_qubits, id_label):
    """Group non-identity Pauli strings by (X-qubits, Y-qubits) — QWC."""
    groups: dict = {}
    for idx, p in enumerate(pauli_labels):
        if p == id_label:
            continue
        # qiskit reads label left-to-right as qubit (n-1) .. qubit 0
        x_q = tuple(sorted(n_qubits - 1 - i for i, ch in enumerate(p) if ch == "X"))
        y_q = tuple(sorted(n_qubits - 1 - i for i, ch in enumerate(p) if ch == "Y"))
        z_q = tuple(sorted(n_qubits - 1 - i for i, ch in enumerate(p) if ch == "Z"))
        groups.setdefault((x_q, y_q), []).append((idx, p, z_q))
    return groups


def shot_based_energy(
    ansatz, params, hamiltonian, simulator, total_shots, seed=SEED
):
    """
    Proper shot-based estimator.
    Returns (sample_mean_energy, standard_error).

    standard_error is approximated under the (slightly optimistic) assumption
    that the per-Pauli empirical means are independent across QWC groups.
    """
    bound = ansatz.assign_parameters(params)
    n_q = hamiltonian.num_qubits

    pauli_labels = list(hamiltonian.paulis.to_labels())
    coeffs = np.array(hamiltonian.coeffs).real
    id_label = "I" * n_q

    # Identity contributes exactly (no shots needed)
    id_contrib = sum(c for c, p in zip(coeffs, pauli_labels) if p == id_label)
    total_energy = float(id_contrib)
    total_variance = 0.0

    groups = _group_paulis_qwc(pauli_labels, n_q, id_label)
    n_groups = len(groups)
    shots_per_group = max(1, total_shots // n_groups)

    for (x_q, y_q), members in groups.items():
        # Build the measurement circuit for this group
        qc = bound.copy()
        for q in x_q:
            qc.h(q)
        for q in y_q:
            qc.sdg(q)
            qc.h(q)
        qc.measure_all()

        # Transpile to the simulator's basis (essential when a noise model is set)
        qc_t = transpile(qc, simulator, optimization_level=1, seed_transpiler=seed)
        job = simulator.run(qc_t, shots=shots_per_group, seed_simulator=seed)
        counts = job.result().get_counts()

        # Compute <P> for each member Pauli from the same counts
        for idx, p, z_q in members:
            support = sorted(set(x_q) | set(y_q) | set(z_q))
            running = 0
            for bitstring, count in counts.items():
                parity = 0
                for q in support:
                    bit = int(bitstring[n_q - 1 - q])
                    parity ^= bit
                eigenvalue = 1 if parity == 0 else -1
                running += eigenvalue * count
            ev = running / shots_per_group
            total_energy += float(coeffs[idx]) * ev
            # Variance of <P>: σ²(<P>) = (1 - <P>²) / N_shots
            var_p = (1.0 - ev * ev) / shots_per_group
            total_variance += (coeffs[idx] ** 2) * var_p

    return float(total_energy), float(np.sqrt(max(total_variance, 0.0)))


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("HW3 Problem 4 — VQE on H2 / STO-3G / R = 0.7414 Å")
    print(f"Optimizer = {OPTIMIZER},  maxiter = {MAX_ITER},  tol = {TOL}")
    print(f"Initial parameters ~ U(-{INIT_SPREAD}, {INIT_SPREAD}),  seed = {SEED}")
    print("=" * 70)

    problem = get_h2_problem()
    e_nuc = problem.nuclear_repulsion_energy
    ham_map = build_hamiltonians(problem)
    H_jw, mapper_jw = ham_map["jw"]
    H_par, mapper_par = ham_map["par"]
    print(f"E_nuc = {e_nuc:+.8f} Ha")

    # ----- Exact diagonalisation references --------------------------------
    e_exact_jw = exact_ground_state(H_jw)
    e_exact_par = exact_ground_state(H_par)
    print(f"Exact (JW)    : {e_exact_jw:+.8f}  Ha  (electronic)"
          f"   total {e_exact_jw + e_nuc:+.8f}")
    print(f"Exact (parity): {e_exact_par:+.8f}  Ha  (electronic)"
          f"   total {e_exact_par + e_nuc:+.8f}")

    # ----- Build ansatzes --------------------------------------------------
    ansatzes = {
        "UCCSD+JW":      (build_uccsd(problem, mapper_jw),          H_jw),
        "UCCSD+parity":  (build_uccsd(problem, mapper_par),         H_par),
        "RealAmp+JW":    (build_real_amp(problem, mapper_jw, 4),    H_jw),
        "RealAmp+parity":(build_real_amp(problem, mapper_par, 2),   H_par),
    }

    # ----- Parts (a) + (b): VQE on each ansatz -----------------------------
    print("\n" + "=" * 70)
    print("Parts (a) + (b): VQE results")
    print("=" * 70)
    results = {}
    for label, (ansatz, ham) in ansatzes.items():
        print(f"\n[{label}]  starting VQE ...")
        r = run_vqe(ansatz, ham, label)
        e_exact = exact_ground_state(ham)
        r["E_exact"] = e_exact
        r["abs_error"] = abs(r["E_opt"] - e_exact)
        r["E_opt_total"] = r["E_opt"] + e_nuc
        r["E_exact_total"] = e_exact + e_nuc
        results[label] = r
        print(f"  E_opt (elec) = {r['E_opt']:+.8f} Ha   "
              f"E_opt (tot) = {r['E_opt_total']:+.8f} Ha")
        print(f"  E_exact      = {e_exact:+.8f} Ha   |err| = {r['abs_error']:.2e}")
        print(f"  n_params     = {r['n_params']}   n_evals = {r['n_evals']}   "
              f"time = {r['time_s']:.2f} s")
        print(f"  params_opt   = {[f'{p:+.5f}' for p in r['params_opt']]}")

    # Pretty summary table
    print("\n" + "=" * 70)
    print(f"{'Config':<18s}{'#params':>10s}{'#evals':>10s}"
          f"{'E_opt':>14s}{'|err|':>14s}{'time (s)':>10s}")
    print("-" * 70)
    for label, r in results.items():
        print(f"{label:<18s}{r['n_params']:>10d}{r['n_evals']:>10d}"
              f"{r['E_opt']:>+14.6f}{r['abs_error']:>14.2e}{r['time_s']:>10.2f}")
    print("=" * 70)

    # ----- Convergence plot ------------------------------------------------
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label, r in results.items():
            ax.plot(np.arange(1, len(r["history"]) + 1), r["history"], label=label)
        ax.axhline(e_exact_jw, color="k", linestyle="--", linewidth=1,
                   label=f"Exact ({e_exact_jw:.5f} Ha)")
        ax.set_xlabel("COBYLA objective evaluation")
        ax.set_ylabel(r"$E$  (electronic, Ha)")
        ax.set_title("Problem 4(a): VQE convergence (seed = 8103056)")
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("p4_vqe_convergence.png", dpi=140)
        print("\nSaved convergence plot: p4_vqe_convergence.png")
    except ImportError:
        print("\n(matplotlib not available — skipping convergence plot)")

    # ----- Part (c): finite-shot / noisy estimation ------------------------
    print("\n" + "=" * 70)
    print("Part (c): Finite-shot / noisy estimation at noiseless optimum")
    print("=" * 70)

    best_label = "UCCSD+parity"
    best_ansatz, best_H = ansatzes[best_label]
    best_params = results[best_label]["params_opt"]
    e_exact = results[best_label]["E_exact"]
    print(f"\nBest 2-qubit ansatz : {best_label}")
    print(f"Optimised params    : {best_params}")
    print(f"Noiseless energy    : {results[best_label]['E_opt']:+.8f} Ha "
          f"(elec)")
    print(f"Exact reference     : {e_exact:+.8f} Ha (elec)")

    # FakeBrisbane noise model
    fake_backend = FakeBrisbane()
    noise_model = NoiseModel.from_backend(fake_backend)
    print(f"\nNoise model source  : FakeBrisbane (qiskit-ibm-runtime fake provider)")
    print(f"                      127-qubit IBM Eagle r3 processor noise model")
    print(f"                      Basis gates: {sorted(noise_model.basis_gates)}")

    # Two simulators: pure shot noise vs. shot + device noise
    sim_ideal = AerSimulator(method="statevector", seed_simulator=SEED)
    sim_noisy = AerSimulator(
        noise_model=noise_model,
        method="density_matrix",
        seed_simulator=SEED,
    )
    print(f"\nIdeal backend       : AerSimulator (statevector, no device noise)")
    print(f"Noisy backend       : AerSimulator (density_matrix + FakeBrisbane noise)")
    print(f"Shot allocation     : equal across QWC measurement groups "
          f"(N_total // n_groups)")

    shot_counts = [10, 10_000]
    print(f"\n{'Setting':<22s}{'Shots':>8s}{'E_mean (elec)':>18s}"
          f"{'std err':>14s}{'|err|':>14s}")
    print("-" * 76)

    shot_results = []
    for shots in shot_counts:
        e_id, std_id = shot_based_energy(
            best_ansatz, best_params, best_H, sim_ideal, shots
        )
        print(f"{'ideal Aer':<22s}{shots:>8d}{e_id:>+18.6f}"
              f"{std_id:>14.2e}{abs(e_id - e_exact):>14.2e}")
        shot_results.append({"setting": "ideal", "shots": shots,
                             "E": e_id, "std": std_id})

        e_n, std_n = shot_based_energy(
            best_ansatz, best_params, best_H, sim_noisy, shots
        )
        print(f"{'noisy (FakeBrisbane)':<22s}{shots:>8d}{e_n:>+18.6f}"
              f"{std_n:>14.2e}{abs(e_n - e_exact):>14.2e}")
        shot_results.append({"setting": "noisy_FakeBrisbane", "shots": shots,
                             "E": e_n, "std": std_n})

    # Optional: dump everything for the report
    with open("p4_vqe_results.json", "w") as f:
        json.dump(
            {
                "seed": SEED,
                "optimizer": OPTIMIZER,
                "maxiter": MAX_ITER,
                "tol": TOL,
                "init_spread": INIT_SPREAD,
                "rhobeg": RHOBEG,
                "e_nuc": e_nuc,
                "vqe_results": {
                    k: {kk: vv for kk, vv in v.items() if kk != "history"}
                    for k, v in results.items()
                },
                "shot_results": shot_results,
            },
            f,
            indent=2,
        )
    print("\nResults saved to p4_vqe_results.json")


if __name__ == "__main__":
    main()
    