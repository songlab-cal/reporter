# Licenses and attribution

REPORTER's project code is distributed under the MIT license in [LICENSE](../LICENSE), as
declared by the package metadata. This does not relicense external dependencies,
assay data, reference genomes, or model weights.

Study attribution, assay checksums, and source identifiers are retained in
[configs/sources.yaml](../configs/sources.yaml). Reference accession URLs and sequence checksums are in
[configs/reference_genomes.json](../configs/reference_genomes.json). Model repositories and immutable revisions are
listed in [configs/backbones/](../configs/backbones/) and by `reporter list models`.

The bundled BiGamba compatibility implementation derives from
[Microsoft Gamba](https://github.com/microsoft/gamba) and includes the Caduceus
architecture components described in its source. Gamba's upstream notice is
preserved in [gamba-MIT.txt](gamba-MIT.txt) (copyright 2024 Microsoft), and
the Caduceus license is in [caduceus-Apache-2.0.txt](caduceus-Apache-2.0.txt).
Local changes adapt imports and model loading for REPORTER's Transformers runtime.
The ArGamba module reconstructs the published architecture using Transformers.
Its source describes the differences from upstream training code.

Dependencies retain their upstream licenses. Consult the pinned model provider
for access and weight redistribution terms. Downloaded or converted pretrained
weights are not included in the source distribution.

## Upstream sources

The bundled texts retain their upstream notices. The source revisions and
SHA-256 hashes are:

- [microsoft/gamba](https://raw.githubusercontent.com/microsoft/gamba/e83984ea20bb4ee017993144fbe17e7bae3cdddc/LICENSE) at `e83984ea20bb4ee017993144fbe17e7bae3cdddc`: [gamba-MIT.txt](gamba-MIT.txt). SHA-256: `14f39536f5cbdb27e9ae843402d2f207bd2a2cd5113dbe08306b831bd839fc88`.
- [kuleshov-group/caduceus](https://raw.githubusercontent.com/kuleshov-group/caduceus/0060a6d8079b6a040fc55d505e15972a327b70a6/LICENSE) at `0060a6d8079b6a040fc55d505e15972a327b70a6`: [caduceus-Apache-2.0.txt](caduceus-Apache-2.0.txt). SHA-256: `53c3bce42b068bd4c9a7831e18d4d7e7eab1b9cd00b8a3faac0aa96793c99bc5`.
