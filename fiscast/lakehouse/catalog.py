from __future__ import annotations

from pyiceberg.catalog import Catalog, load_catalog

from fiscast.config import FiscastSettings


def load_iceberg_catalog(settings: FiscastSettings | None = None) -> Catalog:
    cfg = settings or FiscastSettings()
    if cfg.catalog_type == "glue":
        props: dict[str, str] = {
            "type": "glue",
            "warehouse": cfg.resolved_warehouse_uri(),
        }
        if "aws_region" in cfg.model_fields_set:
            props["client.region"] = cfg.aws_region
        return load_catalog(cfg.catalog_name, **props)

    return load_catalog(
        cfg.catalog_name,
        **{
            "type": "sql",
            "uri": cfg.resolved_catalog_uri(),
            "warehouse": cfg.resolved_warehouse_uri(),
        },
    )
