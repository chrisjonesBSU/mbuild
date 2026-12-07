----------------------------------------------
File Writers
----------------------------------------------

:meth:`mbuild.Compound.save` picks a writer from the file extension:

* ``.gro``, ``.top``, ``.gsd``, ``.data`` (LAMMPS), ``.xyz`` and ``.mcf`` (Cassandra) are
  written by `GMSO <https://gmso.mosdef.org>`_. The compound is converted with
  :meth:`~mbuild.Compound.to_gmso` and extra keyword arguments to ``save`` are passed to
  the GMSO writer.
* ``.pdb`` and ``.json`` are written by mBuild's own writers, documented in
  :doc:`/api/formats`.
* ``.sdf`` is written by `Open Babel <https://openbabel.org>`_.
* Any other extension, including ``.mol2``, is handed to
  `ParmEd <https://parmed.github.io/ParmEd/html/readwrite.html>`_.

``save`` writes positions, elements, bonds and the box. It does not apply a force field,
so any file that needs atom types or force field parameters (a GROMACS ``.top``, a
LAMMPS data file with coefficients, a Cassandra ``.mcf``) has to come from a
parameterized GMSO topology instead:

.. code-block:: python

    import gmso
    from gmso.parameterization import apply

    top = compound.to_gmso()
    top.identify_connections()
    ff = gmso.ForceField("my_forcefield.xml")
    top = apply(top, ff)
    top.save("system.top")

See the `GMSO documentation <https://gmso.mosdef.org>`_ for loading force fields and the
options ``apply`` accepts.

Supported engines
-----------------

Through GMSO, mBuild systems can be written for:

* `Cassandra <https://cassandra.nd.edu/>`_
* `GROMACS <https://www.gromacs.org/>`_
* `HOOMD-blue <https://hoomd-blue.readthedocs.io>`_
* `LAMMPS <https://www.lammps.org/>`_

`GOMC <http://gomc.eng.wayne.edu/>`_ input files can be written with the
`MoSDeF-GOMC <https://github.com/GOMC-WSU/MoSDeF-GOMC>`_ package.
