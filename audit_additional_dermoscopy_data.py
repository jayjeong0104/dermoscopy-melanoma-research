"""Read-only source-data audit; outputs live in a separate dated artifact directory."""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts' / 'additional_data_20261107'
URLS = {
    'milk10k.csv': 'https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/milk10k.csv',
    'milk10k_training_supp.csv': 'https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/supplements/training_supp.csv',
    'milk10k_training_gt.csv': 'https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/supplements/training_gt.csv',
    'milk10k_training_input.csv': 'https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/supplements/training_input.csv',
    'prove-ai.csv': 'https://isic-archive.s3.amazonaws.com/dois/10.34970-576276/prove-ai.csv',
    'milk10k_challenge_metadata.csv': 'https://isic-archive.s3.amazonaws.com/challenges/milk10k/MILK10k_Training_Metadata.csv',
    'milk10k_challenge_supplement.csv': 'https://isic-archive.s3.amazonaws.com/challenges/milk10k/MILK10k_Training_Supplement.csv',
    'milk10k_challenge_gt.csv': 'https://isic-archive.s3.amazonaws.com/challenges/milk10k/MILK10k_Training_GroundTruth.csv',
    'clonal_sk_534.csv': 'https://api.isic-archive.com/collections/534/metadata/',
    'mel_self_485.csv': 'https://api.isic-archive.com/collections/485/metadata/',
    'bcc_subtypes_487.csv': 'https://api.isic-archive.com/collections/487/metadata/',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download():
    dest = OUT / 'metadata'
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in URLS.items():
        path = dest / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=90) as response:
                payload = response.read(20_000_001)
            if len(payload) > 20_000_000:
                raise ValueError('Metadata size bound exceeded')
            path.write_bytes(payload)
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames
            rows = list(reader)
        records.append(dict(file=str(path), url=url, sha256=sha256(path),
                            bytes=path.stat().st_size, rows=len(rows), columns=columns))
    result = dict(retrieved_utc=datetime.now(timezone.utc).isoformat(), files=records,
                  limits=['Metadata only; no model inference, no image download, no complete byte/patient overlap claim.'])
    (OUT / 'metadata_provenance.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    download()
