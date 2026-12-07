.. mBuild documentation master file

mBuild: A hierarchical, component based molecule builder
========================================================

.. image:: https://img.shields.io/badge/license-MIT-blue.svg
    :target: http://opensource.org/licenses/MIT

With just a few lines of `mBuild` code, you can assemble reusable components into complex
molecular systems for molecular simulation.  Together with `GMSO <https://gmso.mosdef.org>`_
and `foyer <https://foyer.mosdef.org>`_, users can rapidly prototype arbitrary
parameterized chemical systems and generate data files for a wide variety of simulation
engines.


mBuild is a part of the MoSDeF ecosystem
----------------------------------------

`mBuild` is a part of the `MoSDeF (Molecular Simulation and Design Framework)
<https://mosdef.org>`_ ecosystem.  Libraries in the MoSDeF ecosystem are designed to provide
utilities necessary to streamline a researcher's simulation workflow.  Together, the MoSDeF
tools support a wide range of simulation engines, including
`Cassandra <https://cassandra.nd.edu>`_, `GROMACS <https://www.gromacs.org>`_,
`HOOMD-blue <https://hoomd-blue.readthedocs.io>`_, and
`LAMMPS <https://www.lammps.org>`_, so a system built once can be simulated in any of them.
Systems can also be generated programmatically, enabling large-scale screening of chemicals
and materials with `signac <https://signac.io>`_ managing the simulations and data.

When setting up simulation studies we also recommend users follow the `TRUE
<https://www.tandfonline.com/doi/full/10.1080/00268976.2020.1742938>`_
(Transparent, Reproducible, Usable-by-others, and Extensible) standard.

The MoSDeF ecosystem is comprised of the following packages:

* `mBuild <https://mbuild.mosdef.org>`_ -- A hierarchical, component based molecule builder
* `GMSO <https://gmso.mosdef.org>`_ -- Flexible storage of chemical topology for molecular simulation
* `foyer <https://foyer.mosdef.org>`_ -- Atom-typing and forcefield application


Goals and Features
------------------

`mBuild`'s goal is to make building molecular systems reproducible, programmatic, and
independent of any particular simulation engine.

#.  **Hierarchical compounds**: every system is a :class:`~mbuild.Compound` whose children
    are other compounds, down to individual particles.  Any level of the hierarchy can be
    labelled, reused, and manipulated as a unit.

#.  **Connect, don't place**: :class:`~mbuild.Port` objects describe where and in which
    orientation compounds can be joined, so :func:`~mbuild.force_overlap` positions and
    bonds two pieces without manual translation or rotation.

#.  **Automatic bonding**: mBuild tracks the bond graph as compounds are added and
    connected, so bonds never need to be defined by hand.

#.  **Polymers and paths**: :class:`~mbuild.Polymer` builds chains from monomers, and the
    ``mbuild.path`` module generates chain conformations, random walks, and crosslinked
    networks to template them.

#.  **Coarse-graining and backmapping**: map atomistic compounds to coarse-grained paths and
    resolve coarse-grained structures back to atomistic detail with
    `CGsmiles <https://github.com/gruenewald-lab/CGsmiles>`_.

#.  **Bulk systems**: fill boxes, regions, and spheres with `Packmol
    <https://m3g.github.io/packmol>`_, and build crystals and surfaces with
    :class:`~mbuild.Lattice`.

#.  **Compatibility with existing community tools**: mBuild converts to and from

    * `GMSO`
    * `ParmEd`
    * `RDKit`
    * `Open Babel`
    * `MDTraj`
    * `HOOMD-blue`
    * `freud`
    * `NetworkX`

#.  **Reading and writing many common file formats**, either natively or through `GMSO`:

    * PDB
    * MOL2
    * SDF
    * XYZ
    * GRO / TOP
    * GSD
    * CIF
    * POSCAR
    * MCF
    * JSON


.. toctree::
   :hidden:
   :caption: Getting Started

   getting_started/example_system
   getting_started/installation/installation_toc
   getting_started/quick_start/quick_start
   getting_started/writers/writers
   getting_started/tutorials/tutorials

.. toctree::
   :hidden:
   :caption: Topic Guides

   topic_guides/data_structures
   topic_guides/recipe_development

.. toctree::
   :hidden:
   :caption: Reference

   reference/units
   reference/citing_mbuild
   contributing
   reference/older_documentation

.. toctree::
   :hidden:
   :caption: API Reference

   api/index
