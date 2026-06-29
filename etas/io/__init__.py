"""Catalogue input/output: download, caching, container, preprocessing.

* :mod:`etas.io.catalog`    -- the :class:`~etas.io.catalog.Catalog` container
* :mod:`etas.io.download`   -- authentic catalogue download (USGS / FDSN)
* :mod:`etas.io.preprocess` -- completeness filtering, ordering, deduplication

No synthetic data is produced anywhere in this subpackage; catalogues come from
official seismological web services and are cached locally.
"""

from etas.io.catalog import Catalog
from etas.io.download import download_catalog, download_fdsn, download_usgs
from etas.io.preprocess import preprocess_catalog

__all__ = [
    "Catalog",
    "download_catalog",
    "download_usgs",
    "download_fdsn",
    "preprocess_catalog",
]
