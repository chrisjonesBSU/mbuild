Paths
=====

The ``mbuild.path`` module generates the coordinates and bond graph of a coarse-grained
chain, or of a network of chains, before any atomistic detail is added.  A
:class:`~mbuild.path.Path` can be passed to :meth:`mbuild.Polymer.build_from_path` to build
a polymer that follows it, or to :func:`mbuild.coarse_graining.backmap` to resolve each bead
to atomistic detail.

.. contents:: Contents
   :local:
   :depth: 2

Path
----

.. autoclass:: mbuild.path.Path
   :members:
   :show-inheritance:

Path Generators
---------------

Each generator returns a :class:`~mbuild.path.Path`.  The generators are importable from
``mbuild.path``.

.. autosummary::
   :nosignatures:

   mbuild.path.straight_line
   mbuild.path.cyclic
   mbuild.path.helix
   mbuild.path.spiral_2D
   mbuild.path.zigzag
   mbuild.path.knot
   mbuild.path.lamellar
   mbuild.path.hard_sphere_random_walk

straight_line
~~~~~~~~~~~~~

.. autofunction:: mbuild.path.straight_line

cyclic
~~~~~~

.. autofunction:: mbuild.path.cyclic

helix
~~~~~

.. autofunction:: mbuild.path.helix

spiral_2D
~~~~~~~~~

.. autofunction:: mbuild.path.spiral_2D

zigzag
~~~~~~

.. autofunction:: mbuild.path.zigzag

knot
~~~~

.. autofunction:: mbuild.path.knot

lamellar
~~~~~~~~

.. autofunction:: mbuild.path.lamellar

hard_sphere_random_walk
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.path.hard_sphere_random_walk

Termination
-----------

:class:`~mbuild.path.termination.Termination` combines one or more terminators that decide
when :func:`~mbuild.path.hard_sphere_random_walk` stops adding sites.

.. autosummary::
   :nosignatures:

   mbuild.path.termination.Termination
   mbuild.path.termination.Terminator
   mbuild.path.termination.NumSites
   mbuild.path.termination.NumAttempts
   mbuild.path.termination.WallTime
   mbuild.path.termination.WithinCoordinate
   mbuild.path.termination.PairDistance
   mbuild.path.termination.RadiusOfGyration
   mbuild.path.termination.ContourLength
   mbuild.path.termination.EndToEndDistance

Termination
~~~~~~~~~~~

.. autoclass:: mbuild.path.termination.Termination
   :members:
   :show-inheritance:

Terminator
~~~~~~~~~~

.. autoclass:: mbuild.path.termination.Terminator
   :members:
   :show-inheritance:

NumSites
~~~~~~~~

.. autoclass:: mbuild.path.termination.NumSites
   :members:
   :show-inheritance:

NumAttempts
~~~~~~~~~~~

.. autoclass:: mbuild.path.termination.NumAttempts
   :members:
   :show-inheritance:

WallTime
~~~~~~~~

.. autoclass:: mbuild.path.termination.WallTime
   :members:
   :show-inheritance:

WithinCoordinate
~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.termination.WithinCoordinate
   :members:
   :show-inheritance:

PairDistance
~~~~~~~~~~~~

.. autoclass:: mbuild.path.termination.PairDistance
   :members:
   :show-inheritance:

RadiusOfGyration
~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.termination.RadiusOfGyration
   :members:
   :show-inheritance:

ContourLength
~~~~~~~~~~~~~

.. autoclass:: mbuild.path.termination.ContourLength
   :members:
   :show-inheritance:

EndToEndDistance
~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.termination.EndToEndDistance
   :members:
   :show-inheritance:

Biases
------

Biases change the probability of accepting each candidate step in
:func:`~mbuild.path.hard_sphere_random_walk`.

.. autosummary::
   :nosignatures:

   mbuild.path.bias.Bias
   mbuild.path.bias.TargetCoordinate
   mbuild.path.bias.AvoidCoordinate
   mbuild.path.bias.TargetType
   mbuild.path.bias.AvoidType
   mbuild.path.bias.TargetDirection
   mbuild.path.bias.AvoidDirection

Bias
~~~~

.. autoclass:: mbuild.path.bias.Bias
   :members:
   :show-inheritance:

TargetCoordinate
~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.bias.TargetCoordinate
   :members:
   :show-inheritance:

AvoidCoordinate
~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.bias.AvoidCoordinate
   :members:
   :show-inheritance:

TargetType
~~~~~~~~~~

.. autoclass:: mbuild.path.bias.TargetType
   :members:
   :show-inheritance:

AvoidType
~~~~~~~~~

.. autoclass:: mbuild.path.bias.AvoidType
   :members:
   :show-inheritance:

TargetDirection
~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.bias.TargetDirection
   :members:
   :show-inheritance:

AvoidDirection
~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.bias.AvoidDirection
   :members:
   :show-inheritance:

Volume Constraints
------------------

Constraints confine the sites of
:func:`~mbuild.path.hard_sphere_random_walk` to a region of space.

.. autosummary::
   :nosignatures:

   mbuild.path.constraints.Constraint
   mbuild.path.constraints.CuboidConstraint
   mbuild.path.constraints.SphereConstraint
   mbuild.path.constraints.CylinderConstraint

Constraint
~~~~~~~~~~

.. autoclass:: mbuild.path.constraints.Constraint
   :members:
   :show-inheritance:

CuboidConstraint
~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.constraints.CuboidConstraint
   :members:
   :show-inheritance:

SphereConstraint
~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.constraints.SphereConstraint
   :members:
   :show-inheritance:

CylinderConstraint
~~~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.constraints.CylinderConstraint
   :members:
   :show-inheritance:

Bond Angle Sampling
-------------------

Angle samplers draw the bond angle of each new step of
:func:`~mbuild.path.hard_sphere_random_walk` from a distribution.

.. autosummary::
   :nosignatures:

   mbuild.path.angles.AnglesSampler
   mbuild.path.angles.BoltzmannAngle
   mbuild.path.angles.HarmonicAngle
   mbuild.path.angles.CosineAngle
   mbuild.path.angles.CosineSquaredAngle

AnglesSampler
~~~~~~~~~~~~~

.. autoclass:: mbuild.path.angles.AnglesSampler
   :members:
   :show-inheritance:

BoltzmannAngle
~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.angles.BoltzmannAngle
   :members:
   :show-inheritance:

HarmonicAngle
~~~~~~~~~~~~~

.. autoclass:: mbuild.path.angles.HarmonicAngle
   :members:
   :show-inheritance:

CosineAngle
~~~~~~~~~~~

.. autoclass:: mbuild.path.angles.CosineAngle
   :members:
   :show-inheritance:

CosineSquaredAngle
~~~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.angles.CosineSquaredAngle
   :members:
   :show-inheritance:

Bead Namers
-----------

Bead namers assign a name to each site of a path, which sets the monomer or fragment used at
that site.  They are importable from ``mbuild.path``.

.. autosummary::
   :nosignatures:

   mbuild.path.BeadNamer
   mbuild.path.ConstantNamer
   mbuild.path.CyclicNamer
   mbuild.path.RandomNamer
   mbuild.path.MarkovNamer
   mbuild.path.GradientNamer

BeadNamer
~~~~~~~~~

.. autoclass:: mbuild.path.BeadNamer
   :members:
   :show-inheritance:

ConstantNamer
~~~~~~~~~~~~~

.. autoclass:: mbuild.path.ConstantNamer
   :members:
   :show-inheritance:

CyclicNamer
~~~~~~~~~~~

.. autoclass:: mbuild.path.CyclicNamer
   :members:
   :show-inheritance:

RandomNamer
~~~~~~~~~~~

.. autoclass:: mbuild.path.RandomNamer
   :members:
   :show-inheritance:

MarkovNamer
~~~~~~~~~~~

.. autoclass:: mbuild.path.MarkovNamer
   :members:
   :show-inheritance:

GradientNamer
~~~~~~~~~~~~~

.. autoclass:: mbuild.path.GradientNamer
   :members:
   :show-inheritance:

Crosslinking
------------

:func:`~mbuild.path.crosslink.crosslink` adds crosslinks between the backbone sites of an
existing path.

.. autosummary::
   :nosignatures:

   mbuild.path.crosslink.crosslink
   mbuild.path.crosslink.CrosslinkerGeometry
   mbuild.path.crosslink.direct_crosslink
   mbuild.path.crosslink.one_site_crosslink
   mbuild.path.crosslink.two_site_crosslink

crosslink
~~~~~~~~~

.. autofunction:: mbuild.path.crosslink.crosslink

CrosslinkerGeometry
~~~~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.path.crosslink.CrosslinkerGeometry
   :members:
   :show-inheritance:

direct_crosslink
~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.path.crosslink.direct_crosslink

one_site_crosslink
~~~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.path.crosslink.one_site_crosslink

two_site_crosslink
~~~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.path.crosslink.two_site_crosslink
