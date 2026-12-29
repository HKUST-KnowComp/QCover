"""Hub charge: what a surviving vertex owes the capacity for its hub triples."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def hub_charge(A, mask_H):
    """h(x) = weighted number of triples from x into H; 0 for x in H.

    Those triples belong to x's region, count as covered (they cannot be cut),
    and occupy the same retrieval budget -- so they ride along in the capacity.
    """
    hv = sp.csr_matrix(mask_H.astype(np.float64).reshape(-1, 1))
    h = np.asarray((A @ hv).todense()).ravel()
    h[mask_H] = 0.0
    return h
