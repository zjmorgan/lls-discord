import numpy as np
import pytest

from lls_discord.data import volume
from lls_discord.data.volume import Volume


def synthetic_volume(W, step=0.05, extent=1.5, seed=0):
    n = int(round(2 * extent / step))
    edges = [np.linspace(-extent, extent, n + 1) for _ in range(3)]
    rng = np.random.default_rng(seed)
    signal = rng.random((n, n, n)) + 1.0
    variance = rng.random((n, n, n)) * 0.1 + 0.01
    signal[0, 0, 0] = np.nan
    return Volume(signal=signal, variance=variance, edges=edges, W=np.asarray(W, float))


def test_save_load_round_trip(tmp_path):
    vol = synthetic_volume([[1, -1, 0], [1, 1, 0], [0, 0, 1]], step=0.25)
    filename = tmp_path / "volume.nxs"
    volume.save(vol, filename)
    back = volume.load(filename)
    ok = np.isfinite(vol.signal)
    assert np.allclose(back.signal[ok], vol.signal[ok])
    assert np.allclose(back.variance[ok], vol.variance[ok])
    assert np.allclose(back.W, vol.W)
    for a in range(3):
        assert np.allclose(back.edges[a], vol.edges[a], atol=1e-5)


def test_load_bixbyite(private_data):
    files = sorted((private_data / "bixbyite").glob("bixbyite_006K_*.nxs"))
    vol = volume.load(files[0])
    assert vol.shape == (201, 201, 201)
    assert np.allclose(vol.W, np.eye(3))
    assert np.allclose(vol.widths, 0.1, atol=1e-6)
    assert np.allclose(vol.hkl([[100, 100, 100]]), 0, atol=1e-6)
    assert 0.9 < np.isfinite(vol.signal).mean() < 1.0


def test_volume_division_propagates_variance():
    rng = np.random.default_rng(3)
    n = 30
    edges = [np.linspace(-1.5, 1.5, n + 1) for _ in range(3)]
    norm = rng.random((n, n, n)) * 10 + 1
    counts = rng.poisson(2.0 * norm).astype(float)
    data = Volume(signal=counts, variance=counts.copy(), edges=edges, W=np.eye(3))
    normalization = Volume(signal=norm, variance=np.zeros_like(norm), edges=edges, W=np.eye(3))

    ratio = data / normalization
    assert np.allclose(ratio.signal, counts / norm)
    assert np.allclose(ratio.variance, counts / norm**2)


def test_placeholder_errors_and_scatter_variance():
    rng = np.random.default_rng(0)
    n = 48
    x = np.linspace(-1, 1, n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    smooth = 10 + 5 * np.exp(-(X**2 + Y**2 + Z**2) / 0.5)  # broad diffuse feature
    sigma = 0.2 + 0.8 * (X + 1) / 2  # noise growing along one axis
    signal = smooth + sigma * rng.normal(size=smooth.shape)
    signal[:3] = np.nan  # unmeasured slab
    assert volume.placeholder_errors(signal, signal**2) and volume.placeholder_errors(signal, np.zeros_like(signal))
    assert not volume.placeholder_errors(signal, sigma**2)
    var = volume.scatter_variance(signal, 7)
    assert np.isnan(var[:3]).all() and np.isfinite(var[3:]).all()
    inner = (slice(8, -4), slice(4, -4), slice(4, -4))
    ratio = var[inner] / sigma[inner] ** 2
    assert 0.85 < np.median(ratio) < 1.15  # recovers the local noise level
    lo, hi = np.median(var[8:14, 4:-4, 4:-4]), np.median(var[-10:-4, 4:-4, 4:-4])
    assert hi / lo > 4  # and follows its variation


def test_inject_errors(tmp_path):
    pytest.importorskip("mantid")
    import h5py

    edges = [np.linspace(-1, 1, 9)] * 3
    signal = np.random.default_rng(1).random((8, 8, 8)) + 1
    filename = tmp_path / "vol.nxs"
    volume.save(Volume(signal=signal, variance=signal**2, edges=edges, W=np.eye(3)), filename)
    with h5py.File(filename, "r") as f:
        stored = f["MDHistoWorkspace/data/signal"][()]
    volume.inject_errors(filename, 0.01 * stored, "test model")
    loaded = volume.load(filename)
    assert np.allclose(loaded.variance, 0.01 * loaded.signal)
    with h5py.File(filename, "r") as f:
        assert f["MDHistoWorkspace/data/errors_squared"].attrs["lls_discord_error_model"] == "test model"
    with pytest.raises(ValueError):
        volume.inject_errors(filename, np.ones((2, 2, 2)), "wrong shape")


def test_gui_load_estimates_placeholder_errors(tmp_path):
    pytest.importorskip("mantid")
    from lls_discord.gui.models.data import DataModel

    rng = np.random.default_rng(2)
    edges = [np.linspace(-1, 1, 21)] * 3
    signal = 5 + 0.3 * rng.normal(size=(20, 20, 20))
    filename = tmp_path / "placeholder.nxs"
    volume.save(Volume(signal=signal, variance=signal**2, edges=edges, W=np.eye(3)), filename)
    loaded = DataModel(None).load(str(filename))
    assert "placeholders" in loaded["warning"]
    assert 0.6 < np.median(loaded["display"].variance) / 0.09 < 1.4
    real = tmp_path / "real.nxs"
    volume.save(Volume(signal=signal, variance=np.full_like(signal, 0.09), edges=edges, W=np.eye(3)), real)
    loaded = DataModel(None).load(str(real))
    assert loaded["warning"] is None and np.allclose(loaded["display"].variance, 0.09)


def test_radial_percentile_background(tmp_path):
    rng = np.random.default_rng(0)
    n = 41
    edges = [np.linspace(-2.05, 2.05, n + 1)] * 3
    v = Volume(signal=np.zeros((n, n, n)), variance=np.ones((n, n, n)), edges=edges, W=np.eye(3))
    B = np.diag([1 / 5.0, 1 / 6.0, 1 / 7.0])
    Q = volume.bin_Q(v, B)
    h, k, l = np.meshgrid(*v.centers, indexing="ij")
    assert np.allclose(Q, 2 * np.pi * np.sqrt((h / 5) ** 2 + (k / 6) ** 2 + (l / 7) ** 2))
    smooth = 3 + 2 * np.exp(-Q)
    signal = smooth + rng.exponential(1.0, Q.shape)  # 15th percentile of Exp(1): -ln(0.85)
    signal[rng.random(Q.shape) < 0.01] = 1e3  # sparse "Bragg peaks" barely move a low percentile
    q, value, error, count = volume.radial_percentile(signal, Q, 15, width=0.1, min_bins=200)
    assert len(q) > 10 and np.all(count >= 200) and np.all(error > 0)
    truth = 3 + 2 * np.exp(-q) - np.log(0.85)
    assert np.all(np.abs(value - truth) < 5 * error + 0.02)

    filename = tmp_path / "v.nxs"
    pytest.importorskip("mantid")
    import h5py

    volume.save(Volume(signal=signal, variance=np.ones_like(signal), edges=edges, W=np.eye(3)), filename)
    sub = signal - np.interp(Q, q, value)
    volume.inject_signal(filename, sub, "percentile", variance=2 * np.ones_like(signal), attrs=dict(q=q, value=value))
    loaded = volume.load(filename)
    assert np.allclose(loaded.signal, sub) and np.allclose(loaded.variance, 2)
    with h5py.File(filename, "r") as f:
        assert np.allclose(f["MDHistoWorkspace/data/signal"].attrs["value"], value)
    with pytest.raises(ValueError):
        volume.inject_signal(filename, np.ones((2, 2, 2)), "wrong shape")
