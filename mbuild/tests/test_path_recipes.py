import numpy as np

from mbuild.path.angles import AnglesSampler
from mbuild.path.build import hard_sphere_random_walk
from mbuild.path.constraints import SphereConstraint
from mbuild.path.namers import CyclicNamer
from mbuild.path.recipes import rosenbluth_walk
from mbuild.path.termination import NumAttempts, NumSites
from mbuild.tests.base_test import BaseTest


class TestRosenbluthWalk(BaseTest):
    def test_rosenbluth_walk(self):
        path, log_weights = rosenbluth_walk(
            n_candidates=5, termination=20, bond_length=0.25, radius=0.22, seed=4
        )
        assert len(path) == 20
        assert len(path.bond_graph.edges) == 19
        assert log_weights.shape == (5,)
        assert np.all(log_weights <= 0)

    def test_rosenbluth_walk_seeds(self):
        kwargs = {
            "n_candidates": 5,
            "termination": 20,
            "bond_length": 0.25,
            "radius": 0.22,
        }
        path_a, weights_a = rosenbluth_walk(seed=4, **kwargs)
        path_b, weights_b = rosenbluth_walk(seed=4, **kwargs)
        assert np.array_equal(path_a.coordinates, path_b.coordinates)
        assert np.array_equal(weights_a, weights_b)

    def test_rosenbluth_walk_appends_to_path(self):
        path = hard_sphere_random_walk(
            termination=30, bond_length=0.25, radius=0.22, seed=1
        )
        existing = path.coordinates.copy()
        path, _ = rosenbluth_walk(
            path=path,
            n_candidates=5,
            termination=[NumSites(20), NumAttempts(1e4)],
            bond_length=0.25,
            radius=0.22,
            seed=2,
        )
        assert len(path) == 50
        assert np.array_equal(path.coordinates[:30], existing)

    def test_rosenbluth_walk_all_dead_ends(self):
        path, log_weights = rosenbluth_walk(
            n_candidates=3,
            termination=[NumSites(500), NumAttempts(1e4)],
            bond_length=0.25,
            radius=0.22,
            volume_constraint=SphereConstraint(radius=0.6, center=(0, 0, 0)),
            initial_point=(0, 0, 0),
            seed=3,
        )
        assert len(path) == 0
        assert np.all(np.isneginf(log_weights))

    def test_rosenbluth_walk_namer(self):
        namer = CyclicNamer(["A", "B", "C"])
        path, _ = rosenbluth_walk(
            bead_name=namer, termination=4, bond_length=0.25, radius=0.22
        )
        path, _ = rosenbluth_walk(
            path=path, bead_name=namer, termination=4, bond_length=0.25, radius=0.22
        )
        assert list(path.beads) == ["A", "B", "C", "A", "B", "C", "A", "B"]

    def test_rosenbluth_walk_angles(self):
        path, _ = rosenbluth_walk(
            rw_angles=AnglesSampler("uniform", {"low": 0.9 * np.pi, "high": np.pi}),
            termination=[NumSites(20), NumAttempts(1e4)],
            bond_length=1.0,
            radius=0.5,
        )
        bonds = np.diff(path.coordinates, axis=0)
        cos = np.sum(-bonds[:-1] * bonds[1:], axis=1)
        assert np.all(np.arccos(np.clip(cos, -1, 1)) >= 0.9 * np.pi - 1e-3)
