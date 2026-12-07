Loading, Saving, and Conversion
===============================

The ``mbuild.conversion`` module loads compounds from files, SMILES strings, and other
libraries, saves them to disk, and converts them to the in-memory representations used by
other molecular simulation libraries.

.. contents:: Contents
   :local:
   :depth: 2

Loading
-------

:func:`mbuild.load` is the main entry point for creating a :class:`~mbuild.Compound` from a
file, a SMILES string, or an object from a supported library.

.. autosummary::
   :nosignatures:

   mbuild.load
   mbuild.lattice.load_cif

load
~~~~

.. autofunction:: mbuild.load

load_cif
~~~~~~~~

.. autofunction:: mbuild.lattice.load_cif

Saving
------

:func:`~mbuild.conversion.save` is called by :meth:`mbuild.Compound.save`.  The file format is
chosen from the file extension.

.. autofunction:: mbuild.conversion.save

GMSO
----

`GMSO <https://gmso.mosdef.org>`_ stores a parameterized chemical topology and writes input
files for many simulation engines.

.. autosummary::
   :nosignatures:

   mbuild.conversion.from_gmso
   mbuild.conversion.to_gmso

from_gmso
~~~~~~~~~

.. autofunction:: mbuild.conversion.from_gmso

to_gmso
~~~~~~~

.. autofunction:: mbuild.conversion.to_gmso

ParmEd
------

`ParmEd <https://parmed.github.io/ParmEd>`_ is a library for editing and converting
molecular mechanics parameter files.

.. autosummary::
   :nosignatures:

   mbuild.conversion.from_parmed
   mbuild.conversion.to_parmed

from_parmed
~~~~~~~~~~~

.. autofunction:: mbuild.conversion.from_parmed

to_parmed
~~~~~~~~~

.. autofunction:: mbuild.conversion.to_parmed

RDKit
-----

`RDKit <https://www.rdkit.org>`_ is a cheminformatics toolkit.

.. autosummary::
   :nosignatures:

   mbuild.conversion.from_rdkit
   mbuild.conversion.to_rdkit
   mbuild.conversion.to_smiles

from_rdkit
~~~~~~~~~~

.. autofunction:: mbuild.conversion.from_rdkit

to_rdkit
~~~~~~~~

.. autofunction:: mbuild.conversion.to_rdkit

to_smiles
~~~~~~~~~

.. autofunction:: mbuild.conversion.to_smiles

Open Babel
----------

`Open Babel <https://openbabel.org>`_ is a chemical toolbox for converting between file
formats.

.. autosummary::
   :nosignatures:

   mbuild.conversion.from_pybel
   mbuild.conversion.to_pybel

from_pybel
~~~~~~~~~~

.. autofunction:: mbuild.conversion.from_pybel

to_pybel
~~~~~~~~

.. autofunction:: mbuild.conversion.to_pybel

MDTraj
------

`MDTraj <https://www.mdtraj.org>`_ is a library for analysing molecular dynamics
trajectories.

.. autosummary::
   :nosignatures:

   mbuild.conversion.from_trajectory
   mbuild.conversion.to_trajectory

from_trajectory
~~~~~~~~~~~~~~~

.. autofunction:: mbuild.conversion.from_trajectory

to_trajectory
~~~~~~~~~~~~~

.. autofunction:: mbuild.conversion.to_trajectory

HOOMD-blue
----------

`HOOMD-blue <https://hoomd-blue.readthedocs.io>`_ is a particle simulation toolkit.

.. autofunction:: mbuild.conversion.to_hoomdsnapshot

Other Libraries
---------------

.. autosummary::
   :nosignatures:

   mbuild.conversion.from_coxeter
   mbuild.conversion.to_freud
   mbuild.conversion.to_intermol
   mbuild.conversion.to_networkx

from_coxeter
~~~~~~~~~~~~

.. autofunction:: mbuild.conversion.from_coxeter

to_freud
~~~~~~~~

.. autofunction:: mbuild.conversion.to_freud

to_intermol
~~~~~~~~~~~

.. autofunction:: mbuild.conversion.to_intermol

to_networkx
~~~~~~~~~~~

.. autofunction:: mbuild.conversion.to_networkx
