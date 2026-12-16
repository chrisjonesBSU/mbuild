import numpy as np
import pytest

import mbuild as mb
from mbuild.tests.base_test import BaseTest


class TestPattern(BaseTest):
    def test_apply_to_compound(self, betacristobalite, propyl, ch3):
        pattern = mb.Random2DPattern(90)
        chains, backfills = pattern.apply_to_compound(
            guest=propyl, host=betacristobalite, backfill=ch3
        )
        assert len(chains) == 90
        assert len(backfills) == 10

        with pytest.raises(AssertionError):
            pattern = mb.Random2DPattern(101)
            chains, backfills = pattern.apply_to_compound(
                guest=propyl, host=betacristobalite, backfill=ch3
            )

    def test_apply_to_compound_noscale(self, betacristobalite, propyl):
        pattern = mb.Grid2DPattern(3, 3)
        chains, _ = pattern.apply_to_compound(
            guest=propyl, host=betacristobalite, scale=False
        )
        chain_positions = [chain.pos for chain in chains]
        for i, pos in enumerate(chain_positions):
            for pos2 in chain_positions[i + 1 :]:
                assert betacristobalite.min_periodic_distance(pos, pos2) < 1.5

    def test_apply(self, ch3):
        pattern = mb.Grid3DPattern(2, 3, 2, scale=2.0)
        original_xyz = ch3.xyz.copy()
        compounds = pattern.apply(ch3)

        assert len(compounds) == len(pattern)
        assert np.allclose(ch3.xyz, original_xyz)
        for compound, point in zip(compounds, pattern.points):
            assert compound is not ch3
            assert compound.n_particles == ch3.n_particles
            assert np.allclose(compound.xyz, original_xyz + point)

    def test_apply_with_orientation(self, ch3):
        pattern = mb.Random2DPattern(20, seed=1, scale=10)
        original_xyz = ch3.xyz_with_ports.copy()
        compounds = pattern.apply(ch3, orientation=[0, 0, 1], compound_port="up")

        assert len(compounds) == len(pattern)
        assert np.allclose(ch3.xyz_with_ports, original_xyz)
        anchor_to_port = np.linalg.norm(ch3["up"].center - ch3[0].pos)
        for compound, point in zip(compounds, pattern.points):
            assert np.allclose(compound["up"].direction, [0, 0, 1])
            assert np.allclose(compound["up"].center, point)
            assert np.isclose(
                np.linalg.norm(compound["up"].center - compound[0].pos),
                anchor_to_port,
            )

    def test_apply_with_orientation_per_point(self, ch3):
        pattern = mb.Grid2DPattern(2, 2)
        start = ch3["up"].direction
        orientations = [start, -start, [1, 0, 0], [1, 1, 1]]
        compounds = pattern.apply(ch3, orientation=orientations, compound_port="up")

        for compound, point, direction in zip(compounds, pattern.points, orientations):
            direction = np.asarray(direction) / np.linalg.norm(direction)
            assert np.allclose(compound["up"].direction, direction)
            assert np.allclose(compound["up"].center, point)

    def test_apply_sphere_normals(self, ch3):
        pattern = mb.SpherePattern(30, scale=2.0)
        assert np.allclose(np.linalg.norm(pattern.normals, axis=1), 1)
        compounds = pattern.apply(ch3, orientation=pattern.normals, compound_port="up")

        for compound, point, normal in zip(compounds, pattern.points, pattern.normals):
            assert np.allclose(compound["up"].direction, normal)
            assert np.allclose(compound["up"].center, point)

    def test_apply_port_without_orientation(self, ch3):
        pattern = mb.Grid3DPattern(2, 2, 2)
        compounds = pattern.apply(ch3, compound_port="up")

        for compound, point in zip(compounds, pattern.points):
            assert np.allclose(compound["up"].direction, ch3["up"].direction)
            assert np.allclose(compound["up"].center, point)

    def test_apply_errors(self, ch3):
        pattern = mb.Grid2DPattern(2, 2)
        with pytest.raises(ValueError, match="requires `compound_port`"):
            pattern.apply(ch3, orientation=[0, 0, 1])
        with pytest.raises(ValueError, match="No port named"):
            pattern.apply(ch3, orientation=[0, 0, 1], compound_port="bogus")
        with pytest.raises(ValueError, match="must have shape"):
            pattern.apply(ch3, orientation=[[0, 0, 1]] * 3, compound_port="up")
        with pytest.raises(ValueError, match="zero vector"):
            pattern.apply(ch3, orientation=[0, 0, 0], compound_port="up")

    def test_orientations_argument_removed(self):
        with pytest.raises(TypeError, match="orientations"):
            mb.Random2DPattern(10, orientations={"up": []})

    def test_random_2d(self):
        pattern = mb.Random2DPattern(100)
        assert len(pattern) == 100

    def test_random_2d_seed(self):
        pattern_a = mb.Random2DPattern(100, seed=12345)
        pattern_b = mb.Random2DPattern(100, seed=12345)
        assert np.array_equal(pattern_a, pattern_b)

    def test_random_3d(self):
        pattern = mb.Random3DPattern(100)
        assert len(pattern) == 100

    def test_random_3d_seed(self):
        pattern_a = mb.Random3DPattern(100, seed=12345)
        pattern_b = mb.Random3DPattern(100, seed=12345)
        assert np.array_equal(pattern_a, pattern_b)

    def test_grid_2d(self):
        pattern = mb.Grid2DPattern(10, 5)
        assert len(pattern) == 50

    def test_grid_3d(self):
        pattern = mb.Grid3DPattern(10, 5, 2)
        assert len(pattern) == 100

    def test_triangle_2d(self):
        pattern = mb.Triangle2DPattern(10, 5)
        assert len(pattern) == 50

        pattern = mb.Triangle2DPattern(5, 5, "m")
        assert len(pattern) == 25

        with pytest.raises(ValueError):
            pattern = mb.Triangle2DPattern(5, 5, "bogus")

    def test_sphere(self):
        pattern = mb.SpherePattern(100)
        assert len(pattern) == 100

    def test_sphere_float(self):
        pattern = mb.SpherePattern(n=100.2)
        assert len(pattern) == 100
        assert not np.any(np.isnan(pattern.points))

    def test_disk(self):
        pattern = mb.DiskPattern(100)
        assert len(pattern) == 100

    def test_scale_scalar(self):
        pattern = mb.Random3DPattern(100, seed=1)
        scale = 9.87654321
        oldrange = [
            np.max(pattern.points[:, d]) - np.min(pattern.points[:, d])
            for d in range(3)
        ]
        pattern.scale(scale)
        newrange = [
            np.max(pattern.points[:, d]) - np.min(pattern.points[:, d])
            for d in range(3)
        ]
        for old, new in zip(oldrange, newrange):
            assert np.allclose(new, scale * old, atol=1e-16)

    def test_scale_vector(self):
        pattern = mb.Random3DPattern(100, seed=1)
        scale = [3.14159, 2.71828, 0.110001]
        oldrange = [
            np.max(pattern.points[:, d]) - np.min(pattern.points[:, d])
            for d in range(3)
        ]
        pattern.scale(scale)
        newrange = [
            np.max(pattern.points[:, d]) - np.min(pattern.points[:, d])
            for d in range(3)
        ]
        for old, new, s in zip(oldrange, newrange, scale):
            assert np.allclose(new, s * old, atol=1e-16)

    def test_scale_vector_too_many_dimensions(self):
        pattern = mb.Random3DPattern(100, seed=1)
        scale = [3.14159, 2.71828, 0.110001, 5]
        with pytest.raises(ValueError):
            pattern.scale(scale)

    def test_scale_vector_too_many_dimensions_4points(self):
        pattern = mb.Random3DPattern(4, seed=1)
        scale = [3.14159, 2.71828, 0.110001, 5]
        with pytest.raises(ValueError):
            pattern.scale(scale)

    def test_scale_vector_too_few_dimensions(self):
        pattern = mb.Random3DPattern(100, seed=1)
        scale = [3.14159, 2.71828]
        with pytest.raises(ValueError):
            pattern.scale(scale)

    def test_scale_vector_too_few_dimensions_2points(self):
        pattern = mb.Random3DPattern(2, seed=1)
        scale = [3.14159, 2.71828]
        with pytest.raises(ValueError):
            pattern.scale(scale)

    def test_scale_vector_too_same_N_and_d(self):
        pattern = mb.Random3DPattern(100, seed=1)
        scale = np.arange(100)
        with pytest.raises(ValueError):
            pattern.scale(scale)

    def test_scale_vector_col_vector(self):
        pattern = mb.Random3DPattern(100, seed=1)
        scale = [[3.14159], [2.71828], [0.110001]]
        with pytest.raises(ValueError):
            pattern.scale(scale)

    def test_scale_vector_col_vector_3points(self):
        pattern = mb.Random3DPattern(3, seed=1)
        scale = [[3.14159], [2.71828], [0.110001]]
        with pytest.raises(ValueError):
            pattern.scale(scale)

    def test_scaling(self):
        for pattern_name in mb.pattern.__all__:
            if pattern_name not in ["Pattern"]:
                pattern = getattr(mb.pattern, pattern_name)
                test = pattern(n=5, m=6, l=7, scale=3.0, seed=1)
                control = pattern(n=5, m=6, l=7, seed=1)
                control.scale(3.0)
                assert np.allclose(test.points, control.points, atol=1e-16)

    def test_scaling_error_string(self):
        with pytest.raises(TypeError):
            mb.Random3DPattern(10, scale="tim")

    def test_scaling_error_dict(self):
        with pytest.raises(TypeError):
            mb.Random3DPattern(10, scale={"name": "tim"})
