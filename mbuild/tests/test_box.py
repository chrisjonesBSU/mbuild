import logging

import numpy as np
import pytest

import mbuild as mb
from mbuild.exceptions import MBuildError
from mbuild.tests.base_test import BaseTest


class TestBox(BaseTest):
    @pytest.mark.parametrize(
        "vectors",
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0.5, np.sqrt(3) / 2, 0.0], [0.5, -np.sqrt(3) / 2, 0], [0, 0, 1]],
        ],
    )
    def test_from_vectors(self, vectors):
        mb.Box.from_vectors(vectors)

    @pytest.mark.parametrize(
        "lengths, angles",
        [
            ([1, 1, 1], [90, 90, 90]),
            ([1, 5, 7], [90, 90, 90]),
            ([3, 4, 5], [90, 90, 120]),
        ],
    )
    def test_from_lengths_angles(self, lengths, angles):
        mb.Box(lengths=lengths, angles=angles)
        mb.Box.from_lengths_angles(lengths=lengths, angles=angles)

    @pytest.mark.parametrize(
        "lh_matrix",
        [
            [[1, 2, 3], [3, 2, 1], [2, 1, 3]],
            [[1, 0, 0], [0, 1, 0], [0, -1, -1]],
            [
                [0.5, np.sqrt(3) / 2, 0.0],
                [0.5, 0.0, -np.sqrt(3) / 2],
                [0, 0, 1],
            ],
        ],
    )
    def test_left_handed_matrix(self, lh_matrix, caplog):
        with caplog.at_level(logging.WARNING, logger="mbuild"):
            mb.Box.from_vectors(vectors=lh_matrix)
        assert "provided for a left-handed basis" in caplog.text

    @pytest.mark.parametrize(
        "vecs",
        [
            [[1, 0, 0], [1, 1, 0], [1, 1, 0]],
            [[1, 0, 0], [5, 0, 0], [0, 0, 1]],
            [[1, 0, 0], [-5, 0, 0], [0, 0, 1]],
        ],
    )
    def test_colinear_vectors(self, vecs):
        with pytest.raises(mb.exceptions.MBuildError, match=r"co\-linear"):
            mb.Box.from_vectors(vectors=vecs)

    @pytest.mark.parametrize(
        "vecs",
        [
            [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0.5, np.sqrt(3) / 2, 0.0], [0.5, -np.sqrt(3) / 2, 0], [0, 0, 8]],
        ],
    )
    def test_non_unit_vectors(self, vecs):
        lengths = [2, 2, 2]
        with pytest.raises(MBuildError, match=r"are not close to 1\.0"):
            mb.Box.from_uvec_lengths(uvec=vecs, lengths=lengths)

    @pytest.mark.parametrize(
        "uvec, lengths, expected_angles",
        [
            ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [3, 3, 3], [90, 90, 90]),
            (
                [
                    [np.sqrt(3) / 2, -0.5, 0],
                    [np.sqrt(3) / 2, 0.5, 0],
                    [0, 0, 1],
                ],
                [3, 3, 3],
                [90, 90, 60],
            ),
        ],
    )
    def test_uvec_lengths(self, uvec, lengths, expected_angles):
        box = mb.Box.from_uvec_lengths(uvec, lengths)
        assert np.all(np.isclose(box.lengths, lengths))
        assert np.all(np.isclose(box.angles, expected_angles))

    @pytest.mark.parametrize(
        "lengths, tilt_factors, angles",
        [
            ([1, 1, 1], [0.0, 0.0, 0.0], [90, 90, 90]),
            ([1.0, 1.0, 1.0], [-0.57735, 0.0, 0.0], [90.0, 90.0, 120.0]),
            ([3.0, 3.0, 1.0], [-0.57735, 0.0, 0.0], [90.0, 90.0, 120.0]),
            ([3.0, 3.0, 1.0], [0.0, 0.0, -0.57735], [120.0, 90.0, 90.0]),
        ],
    )
    def test_lengths_tilt_factors(self, lengths, tilt_factors, angles):
        box = mb.Box.from_lengths_tilt_factors(
            lengths,
            tilt_factors,
        )
        assert np.all(np.isclose(box.lengths, lengths))
        assert np.all(np.isclose(box.tilt_factors, tilt_factors))
        assert np.all(np.isclose(box.box_parameters, lengths + tilt_factors))
        assert np.all(np.isclose(box.angles, angles))

    @pytest.mark.parametrize(
        "lo, hi, tilt_factors, angles",
        [
            ([0, 0, 0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [90, 90, 90]),
            (
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [-0.57735, 0.0, 0.0],
                [90.0, 90.0, 120.0],
            ),
            (
                [1.0, 2.0, -1.0],
                [2.0, 4.0, 3.0],
                [-0.57735, 0.0, 0.0],
                [90.0, 90.0, 120.0],
            ),
        ],
    )
    def test_lo_hi_tilt_factors(self, lo, hi, tilt_factors, angles):
        (xlo, ylo, zlo) = lo
        (xhi, yhi, zhi) = hi
        (xy, _xz, _yz) = tilt_factors

        lengths = [xhi - (xlo + xy), yhi - ylo, zhi - zlo]
        box = mb.Box.from_lo_hi_tilt_factors(lo=lo, hi=hi, tilt_factors=tilt_factors)
        assert np.all(np.isclose(box.lengths, lengths))
        assert np.all(np.isclose(box.tilt_factors, tilt_factors))
        assert np.all(np.isclose(box.angles, angles))

    @pytest.mark.parametrize(
        "a, b, c, alpha, beta, gamma",
        [(1, 1, 1, 90, 90, 90), (1, 1, 1, 90, 90, 120), (3, 6, 7, 97, 99, 120)],
    )
    def test_bravais_parameters(self, a, b, c, alpha, beta, gamma):
        box = mb.Box(lengths=[a, b, c], angles=[alpha, beta, gamma])
        assert np.all(
            np.isclose(list(box.bravais_parameters), [a, b, c, alpha, beta, gamma])
        )

    @pytest.mark.parametrize(
        "box",
        [
            mb.Box([2.0, 3.0, 4.0]),
            mb.Box(lengths=[3.0, 6.0, 7.0], angles=[97.0, 99.0, 120.0]),
        ],
    )
    def test_copy(self, box):
        copied = box.copy()
        assert copied is not box
        assert copied.vectors is not box.vectors
        assert np.allclose(copied.vectors, box.vectors)
        assert np.allclose(copied.lengths, box.lengths)
        assert np.allclose(copied.angles, box.angles)
        assert np.allclose(copied.tilt_factors, box.tilt_factors)

        orig_vectors = box.vectors.copy()
        copied.vectors[0, 0] += 1.0
        assert np.allclose(box.vectors, orig_vectors)
        copied.precision = 2
        assert box.precision == 6

    def test_copy_origin(self):
        box = mb.Box([2.0, 3.0, 4.0], origin=[1.0, -1.0, 0.5])
        copied = box.copy()
        assert copied.origin == box.origin
        copied.origin = [0.0, 0.0, 0.0]
        assert np.allclose(box.origin, [1.0, -1.0, 0.5])

    def test_default_origin(self):
        box = mb.Box(lengths=[1, 2, 3])
        assert box.origin == (0.0, 0.0, 0.0)
        assert np.allclose(box.center, [0.5, 1.0, 1.5])

    def test_origin(self):
        box = mb.Box(lengths=[1, 2, 3], origin=[-1, 2, 0.5])
        assert np.allclose(box.origin, [-1, 2, 0.5])
        assert np.allclose(box.center, [-0.5, 3.0, 2.0])

    def test_origin_setter(self):
        box = mb.Box(lengths=[2, 2, 2])
        box.origin = [-1, -1, -1]
        assert np.allclose(box.origin, [-1, -1, -1])
        assert np.allclose(box.center, [0, 0, 0])
        box.origin = None
        assert box.origin == (0.0, 0.0, 0.0)

    @pytest.mark.parametrize("origin", [[1, 2], [[1, 2, 3]], 1.0])
    def test_bad_origin(self, origin):
        with pytest.raises(MBuildError, match=r"origin must be of shape"):
            mb.Box(lengths=[1, 1, 1], origin=origin)

    def test_center_triclinic(self):
        box = mb.Box(lengths=[2, 2, 2], angles=[90, 90, 120], origin=[1, 1, 1])
        expected = np.asarray([1, 1, 1]) + np.sum(box.vectors, axis=0) / 2
        assert np.allclose(box.center, expected)

    def test_origin_from_constructors(self):
        origin = [1.0, -2.0, 3.0]
        vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        boxes = [
            mb.Box.from_lengths_angles([1, 1, 1], [90, 90, 90], origin=origin),
            mb.Box.from_uvec_lengths(vectors, [1, 1, 1], origin=origin),
            mb.Box.from_vectors(vectors, origin=origin),
            mb.Box.from_lengths_tilt_factors([1, 1, 1], origin=origin),
        ]
        for box in boxes:
            assert np.allclose(box.origin, origin)

    def test_origin_from_mins_maxs(self):
        box = mb.Box.from_mins_maxs_angles(
            mins=[-1, -2, -3], maxs=[1, 2, 3], angles=[90, 90, 90]
        )
        assert np.allclose(box.origin, [-1, -2, -3])
        assert np.allclose(box.center, [0, 0, 0])

    def test_origin_from_lo_hi(self):
        box = mb.Box.from_lo_hi_tilt_factors(
            lo=[-1, -2, -3], hi=[1, 2, 3], tilt_factors=[0, 0, 0]
        )
        assert np.allclose(box.origin, [-1, -2, -3])

    def test_repr_origin(self):
        box = mb.Box(lengths=[1, 1, 1], origin=[1, 2, 3])
        assert "origin=(1.000000, 2.000000, 3.000000)" in repr(box)
