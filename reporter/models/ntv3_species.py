"""
Paper use: species conditioning for NTv3-650M-Post (`ntv3_650m_post`)

Reviewed nearest-clade conditioning for the pinned 24-species NTv3 post model.

See docs/models.md (NTv3-650M-Post) for taxonomy sources and the tie policy. These
are MRCA relationships, not estimated branch lengths or learned similarities.
Unknown assemblies/vocabularies fail rather than silently selecting a token.
"""

from __future__ import annotations

ANIMALS = frozenset({
    "amphiprion_ocellaris", "bison_bison_bison", "caenorhabditis_elegans",
    "canis_lupus_familiaris", "chinchilla_lanigera", "ciona_intestinalis",
    "danio_rerio", "drosophila_melanogaster", "felis_catus", "gallus_gallus",
    "gorilla_gorilla", "human", "macaca_nemestrina", "mouse",
    "rattus_norvegicus", "salmo_trutta", "serinus_canaria", "tetraodon_nigroviridis",
})
DICOTS = frozenset({"arabidopsis_thaliana", "glycine_max", "gossypium_hirsutum"})
SPECIES = ANIMALS | DICOTS | {"oryza_sativa", "triticum_aestivum", "zea_mays"}
EXACT = {
    "hg38": "human", "hg19": "human", "mm10": "mouse",
    "dm3": "drosophila_melanogaster", "dm6": "drosophila_melanogaster",
    "TAIR10": "arabidopsis_thaliana", "Bur-0": "arabidopsis_thaliana",
    "B73_RefGen_v4": "zea_mays",
}
FALLBACK = {
    "Sorghum_bicolor_NCBIv3": ("sorghum_bicolor", {"zea_mays"}, "Andropogoneae"),
    "SL3.0": ("solanum_lycopersicum", DICOTS, "Pentapetalae"),
    "sacCer3": ("saccharomyces_cerevisiae", ANIMALS, "Opisthokonta"),
}


def resolve_species_conditioning(src_values, vocabulary, policy, *, source_group=None):
    """Choose one token per run and return auditable exact/fallback decisions.

    Bacterial tasks are excluded: this entirely eukaryotic vocabulary has no
    suitable species token. Reject the former mixed-prokaryote source group too.
    """
    if policy.get("method") != "nearest_clade_v1":
        raise ValueError("NTv3-post requires the explicit nearest_clade_v1 policy")
    represented = {name for name in vocabulary if not name.startswith("<")}
    if represented != SPECIES:
        raise ValueError("NTv3-post species vocabulary changed; review the phylogenetic mapping")
    preference = policy["tie_break_order"]
    if len(set(preference)) != len(preference) or set(preference) - represented:
        raise ValueError("Invalid NTv3-post species tie-break order")
    if source_group == "johns_2018_prokaryotes" or "ASM584v2" in src_values:
        raise ValueError("NTv3-post excludes bacterial and mixed-prokaryote tasks")
    if source_group is not None:
        raise ValueError(f"Unknown NTv3 source group {source_group!r}")
    sources = sorted(set(src_values))
    if not sources:
        raise ValueError("Cannot select an NTv3 species without source assemblies")
    mappings = []
    for src in sources:
        if src in EXACT:
            organism = EXACT[src]
            candidates, clade = {organism}, organism
        elif src in FALLBACK:
            organism, candidates, clade = FALLBACK[src]
        else:
            raise ValueError(f"Genome build {src!r} has no reviewed NTv3-post species mapping")
        ordered = [name for name in preference if name in candidates]
        chosen = (ordered or sorted(candidates))[0]
        mode = "exact" if organism == chosen else "tie_break" if len(candidates) > 1 else "nearest_clade"
        mappings.append({
            "src": src, "source_species": organism, "species": chosen,
            "mode": mode, "shared_clade": clade, "nearest_candidates": sorted(candidates),
        })
    selected = {mapping["species"] for mapping in mappings}
    if len(selected) != 1:
        raise ValueError(f"Study requires multiple NTv3 species tokens: {sorted(selected)}")
    species = selected.pop()
    return {
        "policy": dict(policy), "source_group": source_group, "species": species,
        "token_id": vocabulary[species], "mappings": mappings,
    }
