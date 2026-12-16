"""mBuild pattern module."""

from itertools import product

import numpy as np

from mbuild import clone
from mbuild.coordinate_transform import angle, force_overlap, unit_vector
from mbuild.utils.validation import assert_port_exists

__all__ = [
    "DiskPattern",
    "Grid2DPattern",
    "Grid3DPattern",
    "Pattern",
    "Random2DPattern",
    "Random3DPattern",
    "SpherePattern",
    "Triangle2DPattern",
]


class Pattern:
    """A superclass for molecules spatial Patterns.

    Patterns refer to how molecules are arranged either in a box (volume) or 2-D
    surface. This class could serve as a superclass for different molecules
    patterns

    Attributes
    ----------
    points : array or np.array
         Positions of molecules in surface or space
    scale : float, optional, default=None
         Scaling factor for the original pattern
    """

    def __init__(self, points, scale=None, **kwargs):
        if "orientations" in kwargs:
            raise TypeError(
                "Pattern no longer accepts `orientations`. Pass `orientation` and "
                "`compound_port` to Pattern.apply() instead."
            )
        self.points = points
        if scale is not None:
            self.scale(scale)

    def __len__(self):
        """Get the length of the pattern as the number of points."""
        return len(self.points)

    def __getitem__(self, item):
        """Get an item from the pattern from its points."""
        return self.points[item]

    def scale(self, by):
        """Scale the points in the Pattern.

        Parameters
        ----------
        by : float or np.ndarray, shape=(3,)
            The factor to scale by. If a scalar, scale all directions
            isotropically. If np.ndarray, scale each direction independently
        """
        self.points *= np.asarray([by])

    def apply(self, compound, orientation=None, compound_port=None):
        """Place a copy of a Compound at each point of the Pattern.

        Without `compound_port`, each copy is translated by its point.
        With `compound_port`, each copy is rotated so that port points along
        `orientation`, then translated so the port's center sits on the point.

        Parameters
        ----------
        compound : mb.Compound
            The Compound to copy. It is not modified.
        orientation : array-like, shape=(3,) or (n_points, 3), optional, default=None
            Direction for `compound_port` on every copy, or one direction per
            point. If None, each copy keeps the port's current direction.
            Requires `compound_port`.
        compound_port : str, optional, default=None
            Label of the Port on `compound` that is placed on each point.

        Returns
        -------
        compounds : list of mb.Compound
            One copy of `compound` per point, in the order of `points`.

        Raises
        ------
        ValueError
            If `orientation` is given without `compound_port`, if
            `compound_port` is not a Port label on `compound`, or if
            `orientation` has the wrong shape or contains a zero vector.
        """
        if compound_port is None:
            if orientation is not None:
                raise ValueError("`orientation` requires `compound_port`.")
            compounds = []
            for point in self.points:
                new_compound = clone(compound)
                new_compound.translate(point)
                compounds.append(new_compound)
            return compounds

        assert_port_exists(compound_port, compound)
        if orientation is None:
            orientations = [None] * len(self)
        else:
            orientations = np.asarray(orientation, dtype=float)
            if orientations.shape == (3,):
                orientations = np.tile(orientations, (len(self), 1))
            if orientations.shape != (len(self), 3):
                raise ValueError(
                    "`orientation` must have shape (3,) or "
                    f"({len(self)}, 3), got {np.shape(orientation)}."
                )
            if np.any(np.isclose(np.linalg.norm(orientations, axis=1), 0)):
                raise ValueError("`orientation` cannot contain a zero vector.")

        compounds = []
        for point, direction in zip(self.points, orientations):
            new_compound = clone(compound)
            port = new_compound.labels[compound_port]
            if direction is not None:
                _align(new_compound, port.direction, direction)
            new_compound.translate(point - port.center)
            compounds.append(new_compound)
        return compounds

    def apply_to_compound(
        self,
        guest,
        guest_port_name="down",
        host=None,
        backfill=None,
        backfill_port_name="up",
        scale=True,
    ):
        """Attach copies of a guest Compound to Ports on a host Compound.

        Parameters
        ----------
        guest : mb.Compound
            The Compound prototype to be applied to the host Compound
        guest_port_name : str, optional, default='down'
            The name of the port located on `guest` to attach to the host
        host : mb.Compound, optional, default=None
            A Compound with available ports to add copies of `guest` to
        backfill : mb.Compound, optional, default=None
            A Compound to add to the remaining available ports on `host` after
            clones of `guest` have been added for each point in the pattern
        backfill_port_name : str, optional, default='up'
            The name of the port located on `backfill` to attach to the host
        scale : bool, optional, default=True
            Scale the points in the pattern to the lengths of the `host`'s
            `boundingbox` and shift them by the hosts mins

        Returns
        -------
        guests : list of mb.Compound
            List of inserted guest compounds on host compound
        backfills : list of mb.Compound
            List of inserted backfill compounds on host compound
        """
        n_ports = len(host.available_ports())
        assert n_ports >= self.points.shape[0], "Not enough ports for pattern."
        assert_port_exists(guest_port_name, guest)
        box = host.get_boundingbox()
        if scale:
            self.scale(box.lengths)
            self.points += host.mins
        pattern = self.points
        port_positions = np.empty(shape=(n_ports, 3))
        port_list = []
        for port_idx, port in enumerate(host.available_ports()):
            port_positions[port_idx, :] = port["up"]["middle"].pos
            port_list.append(port)
        used_ports = set()  # Keep track of used ports for backfilling.
        guests = []
        for point in pattern:
            closest_point_idx = np.argmin(
                host.min_periodic_distance(point, port_positions)
            )
            closest_port = port_list[closest_point_idx]
            used_ports.add(closest_port)

            # Attach the guest to the closest port.
            new_guest = clone(guest)
            force_overlap(new_guest, new_guest.labels[guest_port_name], closest_port)
            guests.append(new_guest)

            # Move the port as far away as possible (simpler than removing it).
            # There may well be a more elegant/efficient way of doing this.
            port_positions[closest_point_idx, :] = np.array([np.inf, np.inf, np.inf])
        backfills = []
        if backfill:
            assert_port_exists(backfill_port_name, backfill)
            # Attach the backfilling Compound to unused ports.
            for port in port_list:
                if port not in used_ports:
                    new_backfill = clone(backfill)
                    # Might make sense to have a backfill_port_name option...
                    force_overlap(
                        new_backfill,
                        new_backfill.labels[backfill_port_name],
                        port,
                    )
                    backfills.append(new_backfill)
        return guests, backfills


def _align(compound, current, target):
    """Rotate `compound` so the vector `current` points along `target`."""
    current = unit_vector(current)
    target = unit_vector(np.asarray(target, dtype=float))
    axis = np.cross(current, target)
    if np.allclose(axis, 0):
        if np.dot(current, target) > 0:
            return
        axis = np.cross(current, [1, 0, 0])
        if np.allclose(axis, 0):
            axis = np.cross(current, [0, 1, 0])
    compound.rotate(angle(current, target), axis)


class Random2DPattern(Pattern):
    """Generate n random points on a 2D grid along z = 0.

    Attributes
    ----------
    n : int
        Number of points to generate
    seed : int
        Seed for random number generation
    """

    def __init__(self, n, seed=None, **kwargs):
        if seed:
            np.random.seed(seed)
        points = np.random.random((n, 3))
        points[:, 2] = 0
        super().__init__(points=points, **kwargs)


class Random3DPattern(Pattern):
    """Generate n random points on a 3D grid.

    Attributes
    ----------
    n : int
        Number of points to generate
    seed : int
        Seed for random number generation
    """

    def __init__(self, n, seed=None, **kwargs):
        if seed:
            np.random.seed(seed)
        points = np.random.random((n, 3))
        super().__init__(points=points, **kwargs)


class Grid2DPattern(Pattern):
    """Generate a 2D grid (n x m) of points along z = 0.

    Notes
    -----
    Points span [0,1) along x and y axes

    Attributes
    ----------
    n : int
        Number of grid rows
    m : int
        Number of grid columns
    """

    def __init__(self, n, m, **kwargs):
        points = np.zeros(shape=(n * m, 3), dtype=float)
        for i, j in product(range(n), range(m)):
            points[i * m + j, 0] = i / n
            points[i * m + j, 1] = j / m
        super().__init__(points=points, **kwargs)


class Grid3DPattern(Pattern):
    """Generate a 3D grid (n x m x l) of points.

    Notes
    -----
    Points span [0,1) along x, y, and z axes

    Attributes
    ----------
    n : int
        Number of grid rows
    m : int
        Number of grid columns
    l : int
        Number of grid aisles
    """

    def __init__(self, n, m, l, **kwargs):
        points = np.zeros(shape=(n * m * l, 3), dtype=float)
        for i, j, k in product(range(n), range(m), range(l)):
            points[i * m * l + j * l + k, 0] = i / n
            points[i * m * l + j * l + k, 1] = j / m
            points[i * m * l + j * l + k, 2] = k / l
        super().__init__(points=points, **kwargs)


class Triangle2DPattern(Pattern):
    """Generate a 2D triangle (n x m) of points along z = 0.

    Generate a square grid of dimensions n by m, then shifts points accordingly to generate
    a triangular arrangement. shift='n' means shifting occurs in the x direction, where the
    code shift every other row in the range specified by 'm', and vice versa for shift='m'.
    By default, shifting will be half the distance betwen neighboring points in the direction
    of shifting.

    Notes
    -----
    Points span [0,1) along x and y axes. This code will allow patterns to be generated that
    are only periodic in one direction. To generate a periodic pattern, 'm' should be even
    when shift='n' and vice versa.

    Attributes
    ----------
    n : int
        Number of points along x axis
    m : int
        Number of points along y axis
    shift : str, optional, default="n"
        Allow user to choose the pattern to be shifted by "n" or "m"
    shift_by : 0 <= float <= 1, optional, default=0.5
        Normalized distance to be shift the n or m rows, with value between 0 and 1.
        The value should be the relative distance between two consecutive points defined in shift.
        shift_by value of 0 will return grid pattern.
    """

    def __init__(self, n, m, shift="n", shift_by=0.5, **kwargs):
        assert isinstance(shift_by, (float, int))
        err_msg = "shift_by value must be between 0 and 1."
        assert shift_by >= 0 and shift_by <= 1, err_msg

        points = np.zeros(shape=(n * m, 3), dtype=float)
        if shift == "m":
            for i, j in product(range(n), range(m)):
                if i % 2 == 0:
                    points[i * m + j, 0] = i / n
                    points[i * m + j, 1] = j / m
                else:
                    points[i * m + j, 0] = i / n
                    points[i * m + j, 1] = j / m + (1 / (2 * m))

        elif shift == "n":
            for i, j in product(range(n), range(m)):
                if j % 2 == 0:
                    points[i * m + j, 0] = i / n
                    points[i * m + j, 1] = j / m
                else:
                    points[i * m + j, 0] = i / n + (1 / (2 * n))
                    points[i * m + j, 1] = j / m
        else:
            raise ValueError(
                f"shift can only take value of 'column' or 'row', given {shift}"
            )

        for i in range(len(points)):
            if points[i][0] > 1:
                points[i][0] -= 1

        super().__init__(points=points, **kwargs)


class SpherePattern(Pattern):
    """Generate N evenly distributed points on the unit sphere.

    Sphere is centered at the origin. Alrgorithm based on the 'Golden Spiral'.

    Code by Chris Colbert from the numpy-discussion list:
    http://mail.scipy.org/pipermail/numpy-discussion/2009-July/043811.html

    Attributes
    ----------
    normals : np.ndarray, shape=(n, 3)
        Outward unit normal at each point. Pass as `orientation` to
        Pattern.apply() to point a port away from the sphere.
    """

    def __init__(self, n, **kwargs):
        phi = (1 + np.sqrt(5)) / 2  # the golden ratio
        long_incr = 2 * np.pi / phi  # how much to increment the longitude
        dz = 2.0 / float(n)  # a unit sphere has diameter 2
        bands = np.arange(int(n))  # each band will have one point placed on it
        z = bands * dz - 1.0 + (dz / 2.0)  # the height z of each band/point
        r = np.sqrt(1.0 - z * z)  # project onto xy-plane
        az = bands * long_incr  # azimuthal angle of point modulo 2 pi
        x = r * np.cos(az)
        y = r * np.sin(az)
        points = np.column_stack((x, y, z))

        self.normals = points.copy()
        super().__init__(points=points, **kwargs)


class DiskPattern(Pattern):
    """Generate N evenly distributed points on the unit circle along z = 0.

    Disk is centered at the origin. Algorithm based on Vogel's method.

    Code by Alexandre Devert:
    http://blog.marmakoide.org/?p=1
    """

    def __init__(self, n, **kwargs):
        radius = np.sqrt(np.arange(n) / float(n))
        golden_angle = np.pi * (3 - np.sqrt(5))
        theta = golden_angle * np.arange(n)
        points = np.zeros((n, 3))
        points[:, 0] = np.cos(theta)
        points[:, 1] = np.sin(theta)
        points *= radius.reshape((n, 1))
        super().__init__(points=points, **kwargs)
