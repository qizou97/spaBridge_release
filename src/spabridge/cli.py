"""Command line: ``spabridge SECTION_A.h5ad SECTION_B.h5ad --output DIR``."""
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="spabridge", description="Reconstruct the unmeasured features of two "
                                     "sections with disjoint measured features.")
    parser.add_argument("section_a", help="h5ad file of section a (its measured features only)")
    parser.add_argument("section_b", help="h5ad file of section b (its measured features only)")
    parser.add_argument("--output", required=True, help="output directory for section_a.h5ad and section_b.h5ad")
    parser.add_argument("--gene-graph", help="CSV edge table: feature, feature, weight")
    parser.add_argument("--layer", default="log1p", help="layer holding log1p expression; 'X' reads AnnData.X")
    parser.add_argument("--spatial-key", default="spatial", help="obsm key of the coordinates")
    parser.add_argument("--config", help="JSON file with optional 'translation', 'pairing' and 'refinement' "
                        "objects of parameter overrides")
    parser.add_argument("--device", help="torch device, e.g. 'cuda' or 'cpu' (default: CUDA when available)")
    args = parser.parse_args(argv)

    import anndata as ad

    from . import PairingConfig, PanelCompletion, RefinementConfig, TranslationConfig

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    overrides = json.loads(Path(args.config).read_text()) if args.config else {}
    unknown = set(overrides) - {"translation", "pairing", "refinement"}
    if unknown:
        parser.error(f"unknown sections in --config: {sorted(unknown)}")
    model = PanelCompletion(args.gene_graph, translation=TranslationConfig(**overrides.get("translation", {})),
                            pairing=PairingConfig(**overrides.get("pairing", {})),
                            refinement=RefinementConfig(**overrides.get("refinement", {})),
                            layer=None if args.layer == "X" else args.layer, spatial_key=args.spatial_key,
                            device=args.device)
    completed_a, completed_b = model.run(ad.read_h5ad(args.section_a), ad.read_h5ad(args.section_b))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    completed_a.write_h5ad(output / "section_a.h5ad")
    completed_b.write_h5ad(output / "section_b.h5ad")
    logging.getLogger("spabridge").info("Wrote %s.", output)


if __name__ == "__main__":
    main()
