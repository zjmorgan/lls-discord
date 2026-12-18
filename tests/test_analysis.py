import numpy as np

from lls_discord.analysis import Correlations, read_shells, write_shells


def table():
    """Four pairs: two A-A at 1 A (one orbit), one A-B at 2 A, and a self term."""
    r = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 2.0, 0], [0, 0, 0]])
    return Correlations(
        quantity="occupancy",
        sites=np.array([[0, 0], [0, 0], [0, 1], [0, 0]]),
        labels=["A-A", "A-A", "A-B", "A-A"],
        orbits=np.array([[0, 0], [0, 0], [0, 1], [0, 0]]),
        dR=np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 0]]),
        r=r,
        distance=np.linalg.norm(r, axis=1),
        value=np.array([0.1, 0.1, -0.05, 0.25]),
        error=np.array([0.01, 0.01, 0.02, 0.0]),
        count=np.array([1, 1, 2, 1]),
    )


def test_selection():
    c = table()
    assert len(c) == 4
    assert len(c.pair("A")) == 3 and len(c.pair("B", "A")) == 1
    assert np.allclose(c.within(1.5).distance, [1, 1, 0])
    assert c.select([2]).labels == ["A-B"]


def test_shells_skip_self_terms_and_average_orbits():
    s = table().shells()
    assert list(s["label"]) == ["A-A", "A-B"]
    assert np.allclose(s["distance"], [1, 2])
    assert np.allclose(s["value"], [0.1, -0.05])
    assert np.allclose(s["error"], [0.01, 0.02])  # one orbit: errors fully correlated
    assert list(s["n"]) == [2, 1]


def test_save_load_and_shell_csv(tmp_path):
    c = table()
    c.save(tmp_path / "c.h5")
    d = Correlations.load(tmp_path / "c.h5")
    assert d.quantity == "occupancy" and d.labels == c.labels
    for key in ("sites", "dR", "r", "value", "error", "count"):
        assert np.allclose(getattr(d, key), getattr(c, key))

    write_shells(c.shells(), tmp_path / "s.csv")
    s = read_shells(tmp_path / "s.csv")
    assert list(s["label"]) == ["A-A", "A-B"] and np.allclose(s["value"], [0.1, -0.05])
