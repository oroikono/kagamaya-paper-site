"""Run the pinned Kagamaya numerical verifier on one trajectory; no model calls."""
import argparse
from pathlib import Path
import subprocess
import sys

PIN = "d5d972c7796d5a6fbdeb0311c504550af6ab60af"
SUBDIR = "experiments/agentic_frontier/wp1_wp4_operator_agent/transfer_recovery_campaign_v1_20260827"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to Kagamaya at the documented commit")
    parser.add_argument("--data", type=Path, help="Optional original PDEBench HDF5; omitting runs the manufactured v example")
    args = parser.parse_args()
    repo = args.repo.resolve()
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN:
        parser.error(f"expected Kagamaya commit {PIN}, found {head}")
    sys.path.insert(0, str(repo / SUBDIR))
    import numpy as np
    from pdebench_diffreact_v5_20260828 import contract, evidence, pipeline, policies

    if args.data:
        import h5py
        pipeline.validate_source(args.data)
        source, target = 40, "u"
        with h5py.File(args.data, "r") as handle:
            data, x, y, times = pipeline.read_source(handle, source)
        print("Original PDEBench, archived case PDB-C-0040-full_u-0")
    else:
        source, target = 0, "v"
        x = y = pipeline.publisher_axis()
        times = np.linspace(0, 1, 101)
        u = np.zeros((101, 128, 128), dtype=np.float64)
        v = np.zeros_like(u)
        # Each spatial cosine is a Neumann Laplacian eigenmode. Construct u
        # analytically so v_t = Dv*lap(v) + u - v. No claim about the u equation.
        for kx, ky, lam, amplitude in ((0, 0, -.37, .25), (1, 0, -.71, .37),
                                     (0, 2, -.19, -.23), (2, 1, -.56, .17)):
            bx = np.cos(kx * np.pi * (x + 1) / 2)
            by = np.cos(ky * np.pi * (y + 1) / 2)
            eig = -(np.pi / 2)**2 * (kx*kx + ky*ky)
            component = amplitude * np.exp(lam * times[:, None, None]) * bx[None, :, None] * by[None, None, :]
            v += component
            u += (lam - contract.DV * eig + 1) * component
        data = np.stack((u, v), axis=-1)
        print("Manufactured two-field trajectory, target v only; not the archived case")
    bundle = evidence.project(source_id=source, data=data, x=x, y=y, times=times, noise_level=0)
    thresholds = contract.Thresholds(**contract.SELECTED_THRESHOLDS)
    rows = []
    for n in contract.TEMPORAL_SAMPLES:
        for m in contract.TEST_MODE_COUNTS:
            view = evidence.build_from_projection(source_id=source, bundle=bundle,
                target_name=target, allowed_atoms=contract.ATOMS[target], temporal_samples=n,
                test_modes=m, noise_level=0)
            diagnostics = pipeline.fit(view)
            status, support = pipeline.terminal(diagnostics, thresholds)
            score = policies.public_objective(diagnostics, status, view.cost, thresholds)
            rows.append(dict(view_id=view.view_id, status=status, support=list(support),
                             temporal_samples=n, test_modes=m, public_objective=score, cost=view.cost))
            if n == 25 and m in (2, 5):
                print(f"{view.view_id}, X={view.design.shape}, y={view.target.shape}, "
                      f"residual={diagnostics.residual:.9f}, score={score:.9f}, "
                      f"{status}, {list(support)}, evidence SHA-256={view.digest}")
    for decision in policies.evaluate_all(rows):
        if decision["status"] == "INCONCLUSIVE":
            outcome = "abstained"
        elif pipeline.correct(decision["status"], tuple(decision["support"]), "full_"+target):
            outcome = "correct"
        else:
            outcome = "wrong"
        print(f"{decision['policy']}: {decision['selected_view_id']} "
              f"{decision['status']} {decision['support']}, {outcome}")

if __name__ == "__main__":
    main()

