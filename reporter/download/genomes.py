"""Fetch a public reference and verify sequence content against the release receipt."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import pysam


_NCBI_LOCK = threading.Lock()
_NCBI_LAST_REQUEST = 0.0


def retrieval_url(spec):
    """RefSeq accessions are served by NCBI; ENA rejects these with HTTP 400."""
    url = spec['url']
    parsed = urlsplit(url)
    accession = parsed.path.rsplit('/', 1)[-1]
    if parsed.netloc == 'www.ebi.ac.uk' and '/ena/browser/api/fasta/' in parsed.path and accession.startswith(('NC_', 'NZ_', 'NT_', 'NW_')):
        return 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?' + urlencode({
            'db': 'nuccore', 'id': accession, 'rettype': 'fasta', 'retmode': 'text',
            'tool': 'REPORTER',
        })
    return url


def _throttle_ncbi(url):
    global _NCBI_LAST_REQUEST
    if urlsplit(url).netloc != 'eutils.ncbi.nlm.nih.gov':
        return
    with _NCBI_LOCK:
        time.sleep(max(0, 0.4 - (time.monotonic() - _NCBI_LAST_REQUEST)))
        _NCBI_LAST_REQUEST = time.monotonic()


def reference_path(spec, root):
    """Map the frozen manifest's study subdirectory to the flat genome root."""
    destination = Path(spec['destination'])
    if destination.parent == Path('johns'):
        destination = Path(destination.name)
    return root / destination


def verify_reference(name, spec, root):
    path = reference_path(spec, root)
    if not path.exists() and path.with_suffix(path.suffix + '.gz').exists():
        path = path.with_suffix(path.suffix + '.gz')
    with pysam.FastaFile(str(path)) as fasta:
        for contig, expected in spec['contigs'].items():
            sequence = fasta.fetch(contig).upper()
            if len(sequence) != expected['length'] or hashlib.sha256(sequence.encode()).hexdigest() != expected['sha256']:
                raise ValueError(f'{name}/{contig}: local reference differs from the pinned sequence')
    return path


def download(name, spec, root):
    destination = reference_path(spec, root)
    if destination.exists() or destination.with_suffix(destination.suffix + '.gz').exists():
        installed = verify_reference(name, spec, root)
        print(f'Verified existing {name}: {installed}', flush=True)
        return {'source_url': None, 'size_bytes': installed.stat().st_size, 'cached': True}
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.genome-', dir=root) as temporary:
        temporary = Path(temporary)
        payload = temporary / 'download'
        url = retrieval_url(spec)
        for attempt in range(4):
            try:
                _throttle_ncbi(url)
                request = Request(url, headers={'User-Agent': 'REPORTER/0.1'})
                with urlopen(request, timeout=120) as response, payload.open('wb') as stream:
                    shutil.copyfileobj(response, stream)
                break
            except Exception as error:
                if attempt == 3 or (isinstance(error, HTTPError) and 400 <= error.code < 500 and error.code != 429):
                    raise
                time.sleep(2 ** attempt)
        fasta = temporary / 'source.fa'
        with payload.open('rb') as stream:
            compressed = stream.read(2) == b'\x1f\x8b'
        opener = gzip.open if compressed else open
        with opener(payload, 'rb') as source, fasta.open('wb') as target:
            shutil.copyfileobj(source, target)
        pysam.faidx(str(fasta))
        with pysam.FastaFile(str(fasta)) as source:
            by_digest = {}
            for contig in source.references:
                sequence = source.fetch(contig).upper()
                by_digest[hashlib.sha256(sequence.encode()).hexdigest()] = contig
            normalized = temporary / 'verified.fa'
            with normalized.open('w') as target:
                for contig, expected in spec['contigs'].items():
                    match = by_digest.get(expected['sha256'])
                    if match is None:
                        raise ValueError(f'{name}/{contig}: public sequence does not match historical reference')
                    sequence = source.fetch(match).upper()
                    if len(sequence) != expected['length']:
                        raise ValueError(f'{name}/{contig}: changed sequence length')
                    target.write(f'>{contig}\n')
                    for offset in range(0, len(sequence), 80):
                        target.write(sequence[offset:offset + 80] + '\n')
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Hard-link publication refuses to replace a concurrently created reference.
        destination.hardlink_to(normalized)
        pysam.faidx(str(destination))
    print(f'Verified {name}: {destination}', flush=True)
    return {'source_url': url, 'size_bytes': destination.stat().st_size}


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('configs/reference_genomes.json'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--genome', help='One manifest key, or omit for all references')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--check', action='store_true', help='Verify installed sequence content without network access')
    args = parser.parse_args(argv)
    output = args.data_root / 'raw' / 'genomes'
    specs = json.loads(args.manifest.read_text())['references']
    if args.list:
        print('\n'.join(specs))
        return
    if args.genome and args.genome not in specs:
        parser.error('Unknown genome. Use --list.')
    for name in ([args.genome] if args.genome else specs):
        if args.check:
            print(f'Verified {name}: {verify_reference(name, specs[name], output)}')
            continue
        download(name, specs[name], output)
        if name.startswith('johns:'):
            time.sleep(0.4)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
