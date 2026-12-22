"""Verify immutable inputs, fresh numerical replay and published output bytes."""
import argparse
import json
from pathlib import Path
import tempfile
from src.offline import install,sha256,verify_inputs
import replay

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=replay.ROOT/'results')
    args=parser.parse_args()
    install()
    count=verify_inputs(replay.ROOT/'inputs')
    expected=json.loads((replay.ROOT/'provenance/output_hashes.json').read_text())
    with tempfile.TemporaryDirectory(prefix='rice numerical verification ') as tmp:
        out=Path(tmp)/'fresh'
        receipt=replay.build(replay.ROOT/'inputs',out)
        actual={p.name:sha256(p) for p in out.iterdir() if p.is_file()}
        if actual!=expected:raise ValueError('Independent output hash verification failed')
        for name,digest in actual.items():
            if sha256(args.results/name)!=digest:raise ValueError('Changed generated result: '+name)
    receipt.update(verified_output_files=len(expected),input_checks=count,numerical_mismatches=0)
    print(json.dumps(receipt,sort_keys=True))

if __name__=='__main__':main()
