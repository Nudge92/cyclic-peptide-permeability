"""Geometry tests. Invariance first, then known values.

A geometric descriptor that silently depends on where the molecule sits in space,
or on how its atoms are ordered, would still produce plausible numbers and would
quietly become a source of noise the model cannot use. So those are checked
numerically against analytic cases, not assumed.
"""
from __future__ import annotations

import numpy as np
import pytest

from cycpep import geom3d


def test_radius_of_gyration_of_a_known_shape():
    """Four unit-mass points at the corners of a square of side 2: Rg = sqrt(2)."""
    sq = np.array([[1.0, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]])
    assert geom3d.radius_of_gyration(sq) == pytest.approx(np.sqrt(2.0))


def test_radius_of_gyration_is_translation_invariant():
    rng = np.random.default_rng(0)
    c = rng.normal(size=(40, 3))
    a = geom3d.radius_of_gyration(c)
    b = geom3d.radius_of_gyration(c + np.array([100.0, -50.0, 7.0]))
    assert a == pytest.approx(b)


def test_radius_of_gyration_is_rotation_invariant():
    rng = np.random.default_rng(1)
    c = rng.normal(size=(40, 3))
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    assert geom3d.radius_of_gyration(c) == pytest.approx(
        geom3d.radius_of_gyration(c @ q.T))


def test_principal_radii_are_rotation_invariant_and_ordered():
    rng = np.random.default_rng(2)
    c = rng.normal(size=(60, 3)) * np.array([3.0, 2.0, 1.0])
    r = geom3d.principal_radii(c)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    r_rot = geom3d.principal_radii(c @ q.T)
    assert r[0] >= r[1] >= r[2], "principal radii must come out sorted"
    for a, b in zip(r, r_rot):
        assert a == pytest.approx(b, rel=1e-8)


def test_a_sphere_gets_its_analytic_surface_area():
    """One atom: SASA = 4 pi (r + probe)^2, within the sampling error."""
    coords = np.zeros((1, 3))
    radii = np.array([1.70])
    got = geom3d.sasa(coords, radii)[0]
    want = 4 * np.pi * (1.70 + geom3d.PROBE) ** 2
    assert got == pytest.approx(want, rel=1e-12)


def test_two_fused_atoms_have_less_area_than_two_separate_ones():
    far = geom3d.sasa(np.array([[0.0, 0, 0], [50.0, 0, 0]]),
                      np.array([1.7, 1.7])).sum()
    close = geom3d.sasa(np.array([[0.0, 0, 0], [1.5, 0, 0]]),
                        np.array([1.7, 1.7])).sum()
    assert close < far
    assert far == pytest.approx(2 * 4 * np.pi * (1.7 + geom3d.PROBE) ** 2, rel=1e-12)


def test_a_buried_atom_has_no_accessible_surface():
    """An atom at the centre of a dense shell must report zero area."""
    shell = geom3d._sphere_points(120) * 3.0
    coords = np.vstack([np.zeros((1, 3)), shell])
    radii = np.full(len(coords), 1.7)
    per_atom = geom3d.sasa(coords, radii)
    assert per_atom[0] == pytest.approx(0.0, abs=1e-9)


def test_sasa_is_deterministic():
    """Random sphere sampling would make features irreproducible between runs."""
    rng = np.random.default_rng(3)
    c = rng.normal(size=(25, 3)) * 3
    r = np.full(25, 1.7)
    assert np.array_equal(geom3d.sasa(c, r), geom3d.sasa(c, r))


def test_sasa_is_rotation_invariant_to_sampling_tolerance():
    rng = np.random.default_rng(4)
    c = rng.normal(size=(30, 3)) * 3
    r = np.full(30, 1.7)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    a, b = geom3d.sasa(c, r).sum(), geom3d.sasa(c @ q.T, r).sum()
    assert abs(a - b) / a < 0.02, "SASA moved by more than the sampling error"


def test_molfile_path_produces_every_declared_feature():
    import pandas as pd

    from cycpep.paths import DATA_RAW

    files = sorted((DATA_RAW / "cycpeptmpdb_3d" / "h2o").glob("*.mol"))
    if not files:
        pytest.skip("3D files not downloaded -- run scripts/14_download_3d.py")
    g = geom3d.from_molfile(files[0])
    d = g.as_dict()
    assert set(d) == set(geom3d.FEATURE_NAMES)
    assert all(np.isfinite(v) for v in d.values()), d
    assert g.rg > 0 and g.sasa_total > 0
    assert 0.0 <= g.frac_sasa_polar <= 1.0
    assert g.r_principal_1 >= g.r_principal_3
    assert pd.notna(g.n_polar_contacts)


def test_the_two_solvents_give_different_geometry():
    """If water and chloroform conformers were identical, M4 would have no question.

    This is the premise of the whole experiment, so it is checked rather than
    assumed: the paired files must actually differ.
    """
    from cycpep.paths import DATA_RAW

    base = DATA_RAW / "cycpeptmpdb_3d"
    w = sorted((base / "h2o").glob("*.mol"))
    if not w or not (base / "chcl3").exists():
        pytest.skip("3D files not downloaded")
    differ = 0
    checked = 0
    for wf in w[:10]:
        ident = wf.name.replace("_H2O.mol", "")
        cf = base / "chcl3" / f"{ident}_CHCl3.mol"
        if not cf.exists():
            continue
        checked += 1
        gw, gc = geom3d.from_molfile(wf), geom3d.from_molfile(cf)
        if abs(gw.rg - gc.rg) > 1e-6 or abs(gw.sasa_polar - gc.sasa_polar) > 1e-6:
            differ += 1
    if checked == 0:
        pytest.skip("no paired files yet")
    assert differ > 0, ("water and chloroform conformers are geometrically "
                        "identical in every pair checked -- M4 would be testing "
                        "nothing")
