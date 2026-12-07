Packing and Patterns
====================

The ``mbuild.packing`` module fills boxes, regions, and spheres with compounds using
`Packmol <https://m3g.github.io/packmol>`_.  The ``mbuild.pattern`` module generates sets
of points that compounds can be placed on.  Everything on this page is importable directly
from the ``mbuild`` namespace.

.. contents:: Contents
   :local:
   :depth: 2

Packing
-------

.. autosummary::
   :nosignatures:

   mbuild.fill_box
   mbuild.fill_region
   mbuild.fill_sphere
   mbuild.solvate

fill_box
~~~~~~~~

.. autofunction:: mbuild.fill_box

fill_region
~~~~~~~~~~~

.. autofunction:: mbuild.fill_region

fill_sphere
~~~~~~~~~~~

.. autofunction:: mbuild.fill_sphere

solvate
~~~~~~~

.. autofunction:: mbuild.solvate

Patterns
--------

:class:`~mbuild.Pattern` is the base class for all patterns.  A pattern can be scaled and
used to place copies of a compound with :meth:`~mbuild.Pattern.apply` or onto the ports of
another compound with :meth:`~mbuild.Pattern.apply_to_compound`.

.. autosummary::
   :nosignatures:

   mbuild.Pattern
   mbuild.Random2DPattern
   mbuild.Random3DPattern
   mbuild.Grid2DPattern
   mbuild.Grid3DPattern
   mbuild.Triangle2DPattern
   mbuild.SpherePattern
   mbuild.DiskPattern

Pattern
~~~~~~~

.. autoclass:: mbuild.Pattern
   :members:
   :show-inheritance:

Random2DPattern
~~~~~~~~~~~~~~~

.. autoclass:: mbuild.Random2DPattern
   :members:
   :show-inheritance:

Random3DPattern
~~~~~~~~~~~~~~~

.. autoclass:: mbuild.Random3DPattern
   :members:
   :show-inheritance:

Grid2DPattern
~~~~~~~~~~~~~

.. autoclass:: mbuild.Grid2DPattern
   :members:
   :show-inheritance:

Grid3DPattern
~~~~~~~~~~~~~

.. autoclass:: mbuild.Grid3DPattern
   :members:
   :show-inheritance:

Triangle2DPattern
~~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.Triangle2DPattern
   :members:
   :show-inheritance:

SpherePattern
~~~~~~~~~~~~~

.. autoclass:: mbuild.SpherePattern
   :members:
   :show-inheritance:

DiskPattern
~~~~~~~~~~~

.. autoclass:: mbuild.DiskPattern
   :members:
   :show-inheritance:
