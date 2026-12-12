"""Restore the exact frozen SFT DatasetDict from public encoded gzip artifacts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from agentposttrain.portable_sft_data import materialize_sft_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-run', type=Path, required=True, help='Completed clean execution directory containing public encoded gzip and run.json')
    parser.add_argument('--output', type=Path, required=True, help='New directory; creates tokenized/ and separate run.json, refuses overwrite')
    args = parser.parse_args()
    result = materialize_sft_data(args.data_run, args.output)
    print(json.dumps({'status': result['status'], 'row_counts': result['row_counts'],
                      'tokenized_directory': result['tokenized_binding']['directory'],
                      'physical_bytes_equal_to_clean_run': True}))
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
