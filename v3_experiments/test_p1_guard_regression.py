"""Independent adversarial regression tests for P1 guard in BlockSplitExactDiffusionSampler."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from improved_algo import (
    BlockSeparabilityError,
    BlockSplitExactDiffusionSampler,
    GradientSDE,
    make_block_coupled_tanh_sde,
    make_ou_sde,
)


def make_hetero_2d_ou(
    theta0: float = 2.0,
    theta1: float = 5.0,
    block_sdes=None,
    homogeneous_blocks: bool = False,
) -> GradientSDE:
    """2D separable heterogeneous OU: b(x) = (-theta0 * x0, -theta1 * x1)."""
    thetas = np.array([theta0, theta1], dtype=np.float64)

    def potential(x: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum(thetas[None, :] * x * x, axis=-1)

    def drift(x: np.ndarray) -> np.ndarray:
        return -thetas[None, :] * x

    def laplacian(x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], -(theta0 + theta1), dtype=np.float64)

    def phi_box_upper(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        max_sq = np.maximum(lo * lo, hi * hi)
        return 0.5 * (
            np.sum((thetas * thetas)[None, :] * max_sq, axis=-1) - (theta0 + theta1)
        )

    return GradientSDE(
        name=f"HeteroOU_2D_{theta0}_{theta1}",
        dim=2,
        potential=potential,
        drift=drift,
        laplacian=laplacian,
        phi_lower=-0.5 * (theta0 + theta1),
        phi_upper=None,
        phi_box_upper=phi_box_upper,
        smoothness_M=0.0,
        spatial_blocks=[[0], [1]],
        block_sdes=block_sdes,
        homogeneous_blocks=homogeneous_blocks,
    )


def assert_raises_value_error(label: str, fn) -> None:
    try:
        fn()
    except ValueError as exc:
        assert isinstance(exc, BlockSeparabilityError), (
            f"[{label}] Expected BlockSeparabilityError, got {type(exc).__name__}: {exc}"
        )
        print(f"PASS [{label}] -> raised {type(exc).__name__}: {exc}")
        return
    raise AssertionError(f"[{label}] Expected ValueError, but no exception was raised!")


def main() -> None:
    ou2 = make_ou_sde(1, theta=2.0)
    ou5 = make_ou_sde(1, theta=5.0)

    # 1. Exact P1 failure case from VERIFY_01.md:
    #    Heterogeneous 2D OU with mismatched block_sdes=[ou2, ou2] and homogeneous_blocks=True
    sde_p1 = make_hetero_2d_ou(2.0, 5.0, block_sdes=[ou2, ou2], homogeneous_blocks=True)
    assert_raises_value_error(
        "1_hetero_wrong_block_sdes_and_homo_true",
        lambda: BlockSplitExactDiffusionSampler(sde_p1),
    )

    # 2. Heterogeneous 2D OU with mismatched block_sdes=[ou2, ou2] and homogeneous_blocks=False
    sde_bad_blk = make_hetero_2d_ou(2.0, 5.0, block_sdes=[ou2, ou2], homogeneous_blocks=False)
    assert_raises_value_error(
        "2_hetero_wrong_block_sdes_homo_false",
        lambda: BlockSplitExactDiffusionSampler(sde_bad_blk),
    )

    # 3. Heterogeneous 2D OU with CORRECT block_sdes=[ou2, ou5] but WRONG homogeneous_blocks=True
    sde_bad_homo = make_hetero_2d_ou(2.0, 5.0, block_sdes=[ou2, ou5], homogeneous_blocks=True)
    assert_raises_value_error(
        "3_hetero_correct_block_sdes_wrong_homo_true",
        lambda: BlockSplitExactDiffusionSampler(sde_bad_homo),
    )

    # 4. Heterogeneous 2D OU with block_sdes=None but WRONG homogeneous_blocks=True
    sde_bad_homo_none = make_hetero_2d_ou(2.0, 5.0, block_sdes=None, homogeneous_blocks=True)
    assert_raises_value_error(
        "4_hetero_none_block_sdes_wrong_homo_true",
        lambda: BlockSplitExactDiffusionSampler(sde_bad_homo_none),
    )

    # 5. Homogeneous 2D OU with corrupted potential in block_sdes[1]
    ou2_bad_pot = GradientSDE(
        name="OU1D_bad_pot",
        dim=1,
        potential=lambda x: -2.0 * np.sum(x * x, axis=-1),  # wrong factor (should be -1.0)
        drift=ou2.drift,
        laplacian=ou2.laplacian,
        phi_lower=ou2.phi_lower,
        phi_upper=None,
        phi_box_upper=ou2.phi_box_upper,
        smoothness_M=0.0,
        exact_endpoint_sampler=ou2.exact_endpoint_sampler,
    )
    sde_bad_pot = make_ou_sde(2, theta=2.0)
    sde_bad_pot.block_sdes = [ou2, ou2_bad_pot]
    sde_bad_pot.homogeneous_blocks = False
    assert_raises_value_error(
        "5_corrupted_block_potential",
        lambda: BlockSplitExactDiffusionSampler(sde_bad_pot),
    )

    # 6. Homogeneous 2D OU with corrupted laplacian (div_drift) in block_sdes[1]
    ou2_bad_lap = GradientSDE(
        name="OU1D_bad_lap",
        dim=1,
        potential=ou2.potential,
        drift=ou2.drift,
        laplacian=lambda x: np.full(x.shape[0], -5.0, dtype=np.float64),  # wrong laplacian
        phi_lower=-2.5,
        phi_upper=None,
        phi_box_upper=ou2.phi_box_upper,
        smoothness_M=0.0,
        exact_endpoint_sampler=ou2.exact_endpoint_sampler,
    )
    sde_bad_lap = make_ou_sde(2, theta=2.0)
    sde_bad_lap.block_sdes = [ou2, ou2_bad_lap]
    sde_bad_lap.homogeneous_blocks = False
    assert_raises_value_error(
        "6_corrupted_block_laplacian",
        lambda: BlockSplitExactDiffusionSampler(sde_bad_lap),
    )

    # 7. Mismatched block dimensions with homogeneous_blocks=True (1D + 2D blocks)
    blk2 = make_block_coupled_tanh_sde(1)
    def pot_3d(x: np.ndarray) -> np.ndarray:
        return ou2.potential(x[:, :1]) + blk2.potential(x[:, 1:])

    def drift_3d(x: np.ndarray) -> np.ndarray:
        return np.hstack([ou2.drift(x[:, :1]), blk2.drift(x[:, 1:])])

    def lap_3d(x: np.ndarray) -> np.ndarray:
        return ou2.laplacian(x[:, :1]) + blk2.laplacian(x[:, 1:])

    sde_3d_bad_dim = GradientSDE(
        name="Mixed3D_bad_homo",
        dim=3,
        potential=pot_3d,
        drift=drift_3d,
        laplacian=lap_3d,
        phi_lower=-3.8,
        phi_upper=None,
        spatial_blocks=[[0], [1, 2]],
        block_sdes=[ou2, blk2],
        homogeneous_blocks=True,
    )
    assert_raises_value_error(
        "7_mixed_block_dims_homo_true",
        lambda: BlockSplitExactDiffusionSampler(sde_3d_bad_dim),
    )

    # 8. Wrong len(block_sdes) and wrong bsde.dim
    sde_wrong_len = make_ou_sde(2, theta=2.0)
    sde_wrong_len.block_sdes = [ou2]  # length 1 instead of 2
    assert_raises_value_error(
        "8a_wrong_len_block_sdes",
        lambda: BlockSplitExactDiffusionSampler(sde_wrong_len),
    )

    sde_wrong_dim = make_ou_sde(2, theta=2.0)
    sde_wrong_dim.block_sdes = [ou2, make_ou_sde(2, theta=2.0)]
    sde_wrong_dim.homogeneous_blocks = False
    assert_raises_value_error(
        "8b_wrong_bsde_dim",
        lambda: BlockSplitExactDiffusionSampler(sde_wrong_dim),
    )

    # 9. Positive control: valid heterogeneous 2D OU with block_sdes=[ou2, ou5], homo=False
    sde_valid_hetero = make_hetero_2d_ou(2.0, 5.0, block_sdes=[ou2, ou5], homogeneous_blocks=False)
    sampler = BlockSplitExactDiffusionSampler(sde_valid_hetero)
    assert sampler.can_split is True and sampler.n_spatial_blocks == 2
    X, st = sampler.sample(np.array([2.0, 2.0]), T=1.0, n_paths=4000, seed=12345)
    assert st.fallback_rate == 0.0
    mu_exact = np.array([2.0 * np.exp(-2.0), 2.0 * np.exp(-5.0)])
    var_exact = np.array([(1.0 - np.exp(-4.0)) / 4.0, (1.0 - np.exp(-10.0)) / 10.0])
    z = (np.mean(X, axis=0) - mu_exact) / np.sqrt(var_exact / 4000)
    assert np.all(np.abs(z) < 3.0), f"Valid heterogeneous sampler biased! z={z}"
    print(f"PASS [9_valid_hetero_2d_ou] -> z={z.round(3)}, fb={st.fallback_rate}")

    # 10. Positive control: valid homogeneous OU_10D and BlockCoupled20D_tanh
    for valid_sde in [make_ou_sde(10, theta=2.0), make_block_coupled_tanh_sde(10)]:
        sp = BlockSplitExactDiffusionSampler(valid_sde)
        assert sp.can_split is True
        print(f"PASS [10_valid_homo_{valid_sde.name}] -> mode={sp.mode}, blocks={sp.n_spatial_blocks}")

    print("\nALL P1 GUARD ADVERSARIAL REGRESSION TESTS PASSED (10/10)!")


if __name__ == "__main__":
    main()
