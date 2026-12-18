Box
========================


Import the required mbuild package.

.. code:: ipython3

    import mbuild as mb


Orthogonal Box
------------------------

Build an empty orthogonal **mBuild** Box (i.e., the angle in degrees are 𝛼 = 90, 𝛽 = 90, 𝛾 = 90) measuring 4.0 nm in all the x, y, and z-dimensions.

.. note::
    Note: if the angles are not specified, the system will default to an orthogonal box
    (i.e., the angle in degrees are 𝛼 = 90, 𝛽 = 90, 𝛾 = 90).

.. code:: ipython3

    empty_box = mb.Box(lengths=[4.0, 4.0, 4.0], angles=[90, 90, 90])


Non-Orthogonal Box
------------------------

Build an empty non-orthogonal **mBuild** Box (i.e., the angle in degrees are 𝛼 = 90, 𝛽 = 90, 𝛾 = 120) measuring 4.0 nm in the x and y-dimensions, and 5.0 nm in the z-dimension.

.. code:: ipython3

    empty_box = mb.Box(lengths=[4.0, 4.0, 5.0], angles=[90, 90, 120])


Box Origin
------------------------

The origin of a Box is the corner from which the box vectors originate. If not specified, the origin is (0, 0, 0) and the box spans 0 to L in each dimension.
Set the origin to place the Box around particles that do not sit in this region, for example, a Compound centered at (0, 0, 0).

.. code:: ipython3

    centered_box = mb.Box(lengths=[4.0, 4.0, 4.0], origin=[-2.0, -2.0, -2.0])
    centered_box.center  # (0.0, 0.0, 0.0)

.. note::
    Packing functions, ``wrap_coords`` and ``Compound.to_freud`` use the origin to place the Box relative to the particle coordinates.
    The bounding box returned by ``Compound.get_boundingbox()`` has its origin set so that it encloses the Compound.
