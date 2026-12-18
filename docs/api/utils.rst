Utilities
=========

.. contents:: Contents
   :local:
   :depth: 2

Visualization
-------------

:meth:`mbuild.Compound.visualize` and :meth:`mbuild.path.Path.visualize` call the functions
below.  They require `py3Dmol <https://pypi.org/project/py3Dmol>`_ or
`nglview <https://nglviewer.org/nglview>`_.

.. autosummary::
   :nosignatures:

   mbuild.utils.visualize.visualize_compound
   mbuild.utils.visualize.visualize_path

visualize_compound
~~~~~~~~~~~~~~~~~~

.. autofunction:: mbuild.utils.visualize.visualize_compound

visualize_path
~~~~~~~~~~~~~~

.. autofunction:: mbuild.utils.visualize.visualize_path

Geometry
--------

.. autosummary::
   :nosignatures:

   mbuild.utils.geometry.calc_dihedral
   mbuild.utils.geometry.bounding_box
   mbuild.utils.geometry.coord_shift
   mbuild.utils.geometry.wrap_coords
   mbuild.utils.geometry.kabsch

calc_dihedral
~~~~~~~~~~~~~

.. autofunction:: mbuild.utils.geometry.calc_dihedral

bounding_box
~~~~~~~~~~~~

.. autofunction:: mbuild.utils.geometry.bounding_box

coord_shift
~~~~~~~~~~~

.. autofunction:: mbuild.utils.geometry.coord_shift

wrap_coords
~~~~~~~~~~~

.. autofunction:: mbuild.utils.geometry.wrap_coords

kabsch
~~~~~~

.. autofunction:: mbuild.utils.geometry.kabsch

Exceptions
----------

.. autoexception:: mbuild.exceptions.MBuildError
   :show-inheritance:

.. autoexception:: mbuild.exceptions.PathConvergenceError
   :show-inheritance:
