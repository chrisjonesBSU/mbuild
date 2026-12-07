Coarse-Graining and Backmapping
===============================

The ``mbuild.coarse_graining`` module maps atomistic compounds to coarse-grained (CG)
paths and resolves CG paths or compounds back to atomistic detail, using
`CGsmiles <https://github.com/gruenewald-lab/CGsmiles>`_ fragment strings and/or tagged
mBuild compounds.  :func:`~mbuild.coarse_graining.coarse_grain` and
:func:`~mbuild.coarse_graining.backmap` are also importable from the ``mbuild`` namespace.

If you use these features, please cite:

   F. Grünewald, L. Seute, R. Alessandri, M. König, and P. C. Kroon, "CGsmiles: A Versatile
   Line Notation for Molecular Representations across Multiple Resolutions,"
   *J. Chem. Inf. Model.* **65** (7), 3405–3419 (2025).
   `doi:10.1021/acs.jcim.5c00064 <https://doi.org/10.1021/acs.jcim.5c00064>`_

.. contents:: Contents
   :local:
   :depth: 2

Coarse-Graining
---------------

.. autosummary::
   :nosignatures:

   mbuild.coarse_graining.coarse_grain
   mbuild.coarse_graining.CGMapping

coarse_grain
~~~~~~~~~~~~

.. autofunction:: mbuild.coarse_graining.coarse_grain

CGMapping
~~~~~~~~~

.. autoclass:: mbuild.coarse_graining.CGMapping
   :members:
   :show-inheritance:

Backmapping
-----------

.. autosummary::
   :nosignatures:

   mbuild.coarse_graining.backmap
   mbuild.coarse_graining.resolve

backmap
~~~~~~~

.. autofunction:: mbuild.coarse_graining.backmap

resolve
~~~~~~~

.. autofunction:: mbuild.coarse_graining.resolve

CGsmiles Conversion
-------------------

.. autosummary::
   :nosignatures:

   mbuild.coarse_graining.to_cgsmiles
   mbuild.coarse_graining.to_cgsmiles_graph
   mbuild.coarse_graining.compound_to_fragment_graph

to_cgsmiles
~~~~~~~~~~~

.. autofunction:: mbuild.coarse_graining.to_cgsmiles

to_cgsmiles_graph
~~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.coarse_graining.to_cgsmiles_graph

compound_to_fragment_graph
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.coarse_graining.compound_to_fragment_graph
