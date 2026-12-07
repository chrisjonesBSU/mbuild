Simulation
==========

The ``mbuild.simulation`` module runs short simulations on a :class:`~mbuild.Compound` or
:class:`~mbuild.path.Path`, typically to relax a newly built structure.
:meth:`mbuild.Compound.energy_minimize` is a shortcut for the most common case.

Running these simulations requires `HOOMD-blue <https://hoomd-blue.readthedocs.io>`_ or
`OpenMM <https://openmm.org>`_, which are not installed with mBuild.

.. contents:: Contents
   :local:
   :depth: 1

HoomdSimulation
---------------

.. autoclass:: mbuild.simulation.HoomdSimulation
   :members:
   :show-inheritance:

ForcesHandler
-------------

.. autoclass:: mbuild.simulation.ForcesHandler
   :members:
   :show-inheritance:

OpenMMSimulation
----------------

.. autoclass:: mbuild.simulation.OpenMMSimulation
   :members:
   :show-inheritance:
