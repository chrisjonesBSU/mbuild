Library
=======

The ``mbuild.lib`` package ships ready-made compounds and recipes.  Recipes are
parameterized builders for common systems.  ``Alkane``, ``Monolayer``, ``SilicaInterface``,
and ``TiledCompound`` are registered as plugins and are also available under
``mbuild.recipes`` (for example, ``mbuild.recipes.Alkane``); packages outside mBuild can
register their own recipes through the ``mbuild.plugins`` entry point group.

.. contents:: Contents
   :local:
   :depth: 2

Recipes
-------

.. autosummary::
   :nosignatures:

   mbuild.lib.recipes.Alkane
   mbuild.lib.recipes.Monolayer
   mbuild.lib.recipes.SilicaInterface
   mbuild.lib.recipes.TiledCompound
   mbuild.lib.recipes.water_box.Water3SiteBox

Alkane
~~~~~~

.. autoclass:: mbuild.lib.recipes.Alkane
   :members:
   :show-inheritance:

Monolayer
~~~~~~~~~

.. autoclass:: mbuild.lib.recipes.Monolayer
   :members:
   :show-inheritance:

SilicaInterface
~~~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.recipes.SilicaInterface
   :members:
   :show-inheritance:

TiledCompound
~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.recipes.TiledCompound
   :members:
   :show-inheritance:

Water3SiteBox
~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.recipes.water_box.Water3SiteBox
   :members:
   :show-inheritance:

Molecules
---------

.. autosummary::
   :nosignatures:

   mbuild.lib.molecules.Methane
   mbuild.lib.molecules.Ethane
   mbuild.lib.molecules.FattyAcid
   mbuild.lib.molecules.WaterSPC
   mbuild.lib.molecules.WaterTIP3P
   mbuild.lib.molecules.WaterTIP4P
   mbuild.lib.molecules.WaterTIP4P2005
   mbuild.lib.molecules.WaterTIP4PIce
   mbuild.lib.molecules.WaterOPC
   mbuild.lib.molecules.WaterOPC3

Methane
~~~~~~~

.. autoclass:: mbuild.lib.molecules.Methane
   :members:
   :show-inheritance:

Ethane
~~~~~~

.. autoclass:: mbuild.lib.molecules.Ethane
   :members:
   :show-inheritance:

FattyAcid
~~~~~~~~~

.. autoclass:: mbuild.lib.molecules.FattyAcid
   :members:
   :show-inheritance:

WaterSPC
~~~~~~~~

.. autoclass:: mbuild.lib.molecules.WaterSPC
   :members:
   :show-inheritance:

WaterTIP3P
~~~~~~~~~~

.. autoclass:: mbuild.lib.molecules.WaterTIP3P
   :members:
   :show-inheritance:

WaterTIP4P
~~~~~~~~~~

.. autoclass:: mbuild.lib.molecules.WaterTIP4P
   :members:
   :show-inheritance:

WaterTIP4P2005
~~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.molecules.WaterTIP4P2005
   :members:
   :show-inheritance:

WaterTIP4PIce
~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.molecules.WaterTIP4PIce
   :members:
   :show-inheritance:

WaterOPC
~~~~~~~~

.. autoclass:: mbuild.lib.molecules.WaterOPC
   :members:
   :show-inheritance:

WaterOPC3
~~~~~~~~~

.. autoclass:: mbuild.lib.molecules.WaterOPC3
   :members:
   :show-inheritance:

Moieties
--------

Molecular fragments with ports, intended to be joined into larger compounds.

.. autosummary::
   :nosignatures:

   mbuild.lib.moieties.CH2
   mbuild.lib.moieties.CH3
   mbuild.lib.moieties.Ester
   mbuild.lib.moieties.H2O
   mbuild.lib.moieties.Silane

CH2
~~~

.. autoclass:: mbuild.lib.moieties.CH2
   :members:
   :show-inheritance:

CH3
~~~

.. autoclass:: mbuild.lib.moieties.CH3
   :members:
   :show-inheritance:

Ester
~~~~~

.. autoclass:: mbuild.lib.moieties.Ester
   :members:
   :show-inheritance:

H2O
~~~

.. autoclass:: mbuild.lib.moieties.H2O
   :members:
   :show-inheritance:

Silane
~~~~~~

.. autoclass:: mbuild.lib.moieties.Silane
   :members:
   :show-inheritance:

Atoms
-----

Single atoms with ports.

.. autosummary::
   :nosignatures:

   mbuild.lib.atoms.C3
   mbuild.lib.atoms.H
   mbuild.lib.atoms.N4

C3
~~

.. autoclass:: mbuild.lib.atoms.C3
   :members:
   :show-inheritance:

H
~

.. autoclass:: mbuild.lib.atoms.H
   :members:
   :show-inheritance:

N4
~~

.. autoclass:: mbuild.lib.atoms.N4
   :members:
   :show-inheritance:

Surfaces and Bulk Materials
---------------------------

.. autosummary::
   :nosignatures:

   mbuild.lib.surfaces.Betacristobalite
   mbuild.lib.surfaces.AmorphousSilicaSurface
   mbuild.lib.bulk_materials.AmorphousSilicaBulk

Betacristobalite
~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.surfaces.Betacristobalite
   :members:
   :show-inheritance:

AmorphousSilicaSurface
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.surfaces.AmorphousSilicaSurface
   :members:
   :show-inheritance:

AmorphousSilicaBulk
~~~~~~~~~~~~~~~~~~~

.. autoclass:: mbuild.lib.bulk_materials.AmorphousSilicaBulk
   :members:
   :show-inheritance:
