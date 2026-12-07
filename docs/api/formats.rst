File Format Readers and Writers
===============================

The ``mbuild.formats`` module contains mBuild's native readers and writers.  These are
normally reached through :func:`mbuild.load` and :meth:`mbuild.Compound.save`, which choose
a reader or writer from the file extension.  Formats not listed here are handled by
`GMSO <https://gmso.mosdef.org>`_.

.. contents:: Contents
   :local:
   :depth: 2

PDB
---

Protein Data Bank (``.pdb``) files can be read and written.

.. autosummary::
   :nosignatures:

   mbuild.formats.pdb.read_pdb
   mbuild.formats.pdb.write_pdb
   mbuild.formats.pdb.pdb_residues
   mbuild.formats.pdb.PDBResidue

read_pdb
~~~~~~~~

.. autofunction:: mbuild.formats.pdb.read_pdb

write_pdb
~~~~~~~~~

.. autofunction:: mbuild.formats.pdb.write_pdb

pdb_residues
~~~~~~~~~~~~

.. autofunction:: mbuild.formats.pdb.pdb_residues

PDBResidue
~~~~~~~~~~

.. autoclass:: mbuild.formats.pdb.PDBResidue
   :members:
   :show-inheritance:

VASP
----

VASP ``POSCAR`` files store a periodic cell and the positions of the atoms in it.

.. autosummary::
   :nosignatures:

   mbuild.formats.vasp.read_poscar
   mbuild.formats.vasp.write_poscar

read_poscar
~~~~~~~~~~~

.. autofunction:: mbuild.formats.vasp.read_poscar

write_poscar
~~~~~~~~~~~~

.. autofunction:: mbuild.formats.vasp.write_poscar

MCF
---

Molecular connectivity files (MCF) are used by
`Cassandra <https://cassandra.nd.edu>`_ Monte Carlo.

.. autofunction:: mbuild.formats.cassandramcf.write_mcf

JSON
----

Compounds, including their hierarchy, can be serialized to and from JSON.

.. autosummary::
   :nosignatures:

   mbuild.formats.json_formats.compound_to_json
   mbuild.formats.json_formats.compound_from_json

compound_to_json
~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.formats.json_formats.compound_to_json

compound_from_json
~~~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.formats.json_formats.compound_from_json
