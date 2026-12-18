"""
Tables of refined pair correlations.

:class:`Correlations` holds one quantity's correlations, one row per pair
vector, with uncertainties; :meth:`Correlations.shells` averages them over
shells of equal distance, and :func:`write_shells`/:func:`read_shells` store
those as CSV.
"""
from dataclasses import dataclass

import numpy as np

QUANTITIES = ("occupancy", "spin", "displacement")


@dataclass
class Correlations:
    """
    Pair correlations of one quantity.

    Attributes
    ----------
    quantity : str
        ``"occupancy"``, ``"size effect"``, ``"displacement"``,
        ``"spin"``, or ``"stacking"``.
    sites : ndarray, (n, 2), int
        Active-site indices :math:`j, j'` of each pair.
    labels : list of str
        ``"site-site"``, each site named by its occupants' CIF labels
        (e.g. ``"Fe1/Mn1-Fe2/Mn2"``).
    orbits : ndarray, (n, 2), int
        Asymmetric-unit indices of the two sites.
    dR : ndarray, (n, 3), int
        Lattice separation (minimum image of the pair vector).
    r : ndarray, (n, 3)
        Cartesian separation vector (A).
    distance : ndarray, (n,)
        Pair distance (A).
    value : ndarray, (n,)
        Refined correlation of the pair's orbit: occupancy covariance
        :math:`\\langle\\delta n_i\\,\\delta n_j\\rangle`, size effect along the
        bond, :math:`\\operatorname{tr}V` (A^2), :math:`\\langle\\hat{\\mathbf{S}}_i
        \\cdot\\hat{\\mathbf{S}}_j\\rangle`, or a stacking coefficient;
        normalized to a correlation coefficient if requested.
    error : ndarray, (n,)
        Least-squares standard uncertainty.
    count : ndarray, (n,)
        Multiplicity of the pair vector.
    tensor : ndarray, (n, 3, 3) or None
        Cartesian :math:`\\langle\\mathbf{u}_i \\otimes \\mathbf{u}_j\\rangle`
        (A^2) for displacements, :math:`\\langle\\mathbf{S}_i \\otimes
        \\mathbf{S}_j\\rangle` for spins (needed for the magnetic
        recalculation); ``value`` is its trace.
    normalized : bool
        Values are correlation coefficients (``normalize=True``).

    """

    quantity: str
    sites: np.ndarray
    labels: list
    orbits: np.ndarray
    dR: np.ndarray
    r: np.ndarray
    distance: np.ndarray
    value: np.ndarray
    error: np.ndarray
    count: np.ndarray
    tensor: np.ndarray = None
    normalized: bool = False

    def __len__(self):
        return len(self.value)

    def pair(self, a, b=None):
        """
        Pairs between sites named ``a`` and ``b`` (either order).

        Names match a site's full name (``"Fe1/Mn1"``) or any one of its
        occupant labels (``"Fe1"``); ``b`` defaults to ``a``.
        """

        b = a if b is None else b

        def match(name, key):
            return name == key or key in name.split("/")

        keep = np.zeros(len(self), dtype=bool)
        for i, label in enumerate(self.labels):
            s, t = label.split("-")
            keep[i] = (match(s, a) and match(t, b)) or (match(s, b) and match(t, a))
        return self.select(keep)

    def within(self, r_max, r_min=0.0):
        """Pairs with ``r_min <= distance <= r_max``."""
        return self.select((self.distance >= r_min) & (self.distance <= r_max))

    def save(self, filename):
        """
        Write to HDF5.

        Parameters
        ----------
        filename : str or Path
            Output file; overwritten if it exists.

        """

        import h5py

        with h5py.File(filename, "w") as f:
            f.attrs["quantity"] = self.quantity
            f.attrs["format"] = "lls_discord.correlations/1"
            f.attrs["normalized"] = bool(self.normalized)
            for key in ("sites", "orbits", "dR", "r", "distance", "value", "error", "count"):
                f.create_dataset(key, data=getattr(self, key), compression="gzip")
            f.create_dataset("labels", data=np.array(self.labels, dtype=object), dtype=h5py.string_dtype())
            if self.tensor is not None:
                f.create_dataset("tensor", data=self.tensor, compression="gzip")

    @classmethod
    def load(cls, filename):
        """Read a file written by :meth:`save`."""

        import h5py

        with h5py.File(filename, "r") as f:
            data = {key: f[key][()] for key in f}
            quantity = f.attrs["quantity"]
            normalized = bool(f.attrs.get("normalized", False))
        labels = [v.decode() if isinstance(v, bytes) else str(v) for v in data.pop("labels")]
        return cls(quantity=str(quantity), labels=labels, tensor=data.pop("tensor", None),
                   normalized=normalized, **data)

    def select(self, keep):
        """Subset of the pairs."""
        keep = np.asarray(keep)
        idx = np.flatnonzero(keep) if keep.dtype == bool else keep
        return Correlations(
            self.quantity,
            self.sites[idx],
            [self.labels[i] for i in idx],
            self.orbits[idx],
            self.dR[idx],
            self.r[idx],
            self.distance[idx],
            self.value[idx],
            self.error[idx],
            self.count[idx],
            None if self.tensor is None else self.tensor[idx],
            self.normalized,
        )

    def shells(self, tol=1e-3, r_max=None):
        """
        Correlations averaged over pairs of equal distance and orbit pair.

        Parameters
        ----------
        tol : float, optional
            Distances within ``tol`` (A) form one shell.
        r_max : float, optional
            Largest distance.

        Returns
        -------
        shells : dict of ndarray
            ``label``, ``distance``, ``value``, ``error``, and ``n`` (number
            of pair vectors), sorted by pair label then distance. Self terms
            (zero distance) are excluded.

        """

        keep = self.distance > 1e-8
        if r_max is not None:
            keep &= self.distance <= r_max
        c = self.select(keep)
        pair = np.array(["-".join(sorted(label.split("-"))) for label in c.labels])
        _, pair_key = np.unique(pair, return_inverse=True)
        d_key = np.round(c.distance / tol).astype(np.int64)
        keys = np.column_stack([pair_key.ravel(), d_key])
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        w = c.count.astype(float)
        sw = np.bincount(inverse, w)
        value = np.bincount(inverse, w * c.value) / sw
        # pairs of one orbit carry the same (symmetrized or refined) value, so their
        # errors are fully correlated: the weighted mean error, not a quadrature sum
        error = np.bincount(inverse, w * c.error) / sw
        distance = np.bincount(inverse, w * c.distance) / sw
        n = np.bincount(inverse)
        first = np.zeros(len(uniq), dtype=np.int64)
        first[inverse[::-1]] = np.arange(len(inverse))[::-1]
        labels = np.array(["-".join(sorted(c.labels[i].split("-"))) for i in first])
        return {"label": labels, "distance": distance, "value": value, "error": error, "n": n}


def write_shells(shells, filename):
    """
    Write a :meth:`Correlations.shells` table as CSV.

    Columns are ``label, distance, value, error, n``.
    """

    with open(filename, "w") as f:
        f.write("label,distance,value,error,n\n")
        for row in zip(shells["label"], shells["distance"], shells["value"], shells["error"], shells["n"]):
            f.write("%s,%.6f,%.8g,%.8g,%d\n" % row)


def read_shells(filename):
    """Read a CSV written by :func:`write_shells`."""

    rows = [line.rstrip("\n").split(",") for line in open(filename)][1:]
    return {
        "label": np.array([r[0] for r in rows]),
        "distance": np.array([float(r[1]) for r in rows]),
        "value": np.array([float(r[2]) for r in rows]),
        "error": np.array([float(r[3]) for r in rows]),
        "n": np.array([int(r[4]) for r in rows]),
    }


