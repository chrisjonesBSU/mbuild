import pytest

import mbuild as mb
from mbuild.lib.recipes import TiledCompound
from mbuild.tests.base_test import BaseTest


class TestTiledCompound(BaseTest):
    def test_2d_replication(self, betacristobalite):
        nx = 2
        ny = 2
        nz = 1
        tiled = TiledCompound(betacristobalite, [nx, ny, nz])
        assert tiled.n_particles == 1900 * nx * ny
        assert tiled.n_bonds == 2400 * nx * ny
        for at in tiled.particles():
            if at.name.startswith("Si"):
                assert len(list(tiled.bond_graph.neighbors(at))) <= 4
            elif at.name.startswith("O"):
                assert len(list(tiled.bond_graph.neighbors(at))) <= 2

    def test_no_replication(self, betacristobalite):
        nx = 1
        ny = 1
        nz = 1
        tiled = TiledCompound(betacristobalite, [nx, ny, nz])
        assert tiled.n_particles == 1900 * nx * ny
        assert tiled.n_bonds == 2400 * nx * ny

    def test_incorrect_periodicity(self, betacristobalite):
        nx = 2
        ny = 2
        nz = 2
        with pytest.raises(ValueError):
            TiledCompound(betacristobalite, [nx, ny, nz])

    def test_negative_periodicity(self, betacristobalite):
        nx = -2
        ny = 3
        nz = 2
        with pytest.raises(ValueError):
            TiledCompound(betacristobalite, [nx, ny, nz])

    def test_non_orthorhombic_box(self, betacristobalite):
        tile = mb.clone(betacristobalite)
        tile.box = mb.Box(lengths=tile.box.lengths, angles=[90.0, 90.0, 120.0])
        with pytest.raises(NotImplementedError):
            TiledCompound(tile, [2, 1, 1])

    def test_periodic_bonds_use_nearest_image(self):
        tile = mb.Compound(periodicity=(True, True, True))
        particles = [
            mb.Compound(name=f"P{i}", pos=[x, 0.2, 0.2])
            for i, x in enumerate([0.05, 0.15, 0.25, 0.35])
        ]
        tile.add(particles)
        for i in range(4):
            tile.add_bond((particles[i], particles[(i + 1) % 4]))
        tile.box = mb.Box([0.4, 0.4, 0.4])
        tiled = TiledCompound(tile, [4, 4, 4])
        assert tiled.n_bonds == 4 * 64
        for p1, p2 in tiled.bonds():
            assert tiled.min_periodic_distance(p1.pos, p2.pos) == pytest.approx(0.1)
