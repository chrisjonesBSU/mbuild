Core Classes
============

The core data structures used to build and represent a molecular system in mBuild.
All classes on this page are importable directly from the ``mbuild`` namespace.

.. contents:: Contents
   :local:
   :depth: 2

Compound
--------

:class:`~mbuild.Compound` is the central data structure in mBuild.  A compound holds an
ordered set of child compounds, forming a hierarchy whose leaves are individual particles.
Compounds track their own bond graph, box, and labels, and provide the methods used to
translate, rotate, connect, visualize, and save a system.

``mbuild.Particle`` is an alias of :class:`~mbuild.Compound`, used to signal that a
compound sits at the bottom of the hierarchy.

Summary
~~~~~~~

.. autosummary::
   :nosignatures:

   mbuild.Compound

Reference
~~~~~~~~~

.. autoclass:: mbuild.Compound
   :members:
   :show-inheritance:

clone
-----

:func:`~mbuild.clone` makes a deep copy of a compound, including its bonds, labels, and
ports.

.. autofunction:: mbuild.clone

Port
----

:class:`~mbuild.Port` is a special compound that marks where, and in which orientation,
two compounds can be joined.  :func:`~mbuild.force_overlap` uses a pair of ports to place
and bond two compounds.

.. autoclass:: mbuild.Port
   :members:
   :show-inheritance:

Polymer
-------

:class:`~mbuild.Polymer` builds linear or path-templated polymers from one or more
monomer compounds and optional end groups.

.. autoclass:: mbuild.Polymer
   :members:
   :show-inheritance:

Box
---

:class:`~mbuild.Box` stores the lengths and angles of a periodic simulation cell.

.. autoclass:: mbuild.Box
   :members:
   :show-inheritance:

Lattice
-------

:class:`~mbuild.Lattice` describes a crystal structure through its lattice vectors and
basis, and populates it with compounds to build bulk crystals and surfaces.

.. autoclass:: mbuild.Lattice
   :members:
   :show-inheritance:

BondGraph
---------

:class:`~mbuild.bond_graph.BondGraph` is the graph of bonded particles returned by
:attr:`mbuild.Compound.bond_graph`.

.. autoclass:: mbuild.bond_graph.BondGraph
   :members:
   :show-inheritance:
