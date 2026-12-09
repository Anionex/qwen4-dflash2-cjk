"""Recheck the original three controls and a later checkpoint on the identical panels."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

from prepare import ROOT, pin, sha
import measure_panel
from followup import NAME, WEIGHT, CONFIG
import reduce
import analyze


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, help='Use when rebuilding the tables from private per-request records.')
    p.add_argument('--out', type=Path, default=ROOT / 'evidence/flores200/followup')
    p.add_argument('--panels', nargs='+', choices=['primary', 'auxiliary'], default=['primary', 'auxiliary'])
    a = p.parse_args()
    master = ROOT / 'evidence/flores200'
    primary = json.loads((ROOT / 'evidence/capacity/expanded-validation/decision.json').read_bytes())
    assert primary['winner'] == NAME and primary['candidate_sha256'] == WEIGHT
    assert primary['config_sha256'] == CONFIG
    # The old six-mode study remains byte-for-byte intact in its own directory.
    controls = ['ar', 'original', 'incoai']
    modes = [*controls, NAME]
    previous = measure_panel.MODES[:]
    with patch.dict(measure_panel.CUSTOM, {NAME: WEIGHT}, clear=True):
        try:
            measure_panel.MODES[:] = modes
            pin(a.out / 'commitment.json', (master / 'commitment.json').read_bytes())
            for panel in a.panels:
                if a.raw:
                    opts = ['reduce.py', '--panel', panel, '--root', str(a.raw), '--out', str(a.out)]
                    with patch.object(sys, 'argv', opts):
                        reduce.main()
                study = json.loads((master / panel / 'measurements.json').read_bytes())
                current = json.loads((a.out / panel / 'measurements.json').read_bytes())
                for label in controls:
                    assert current['modes'][label] == study['modes'][label]
                old = (master / panel / 'trials.jsonl').read_bytes()
                table = (a.out / panel / 'trials.jsonl').read_bytes()
                assert study['table_sha256'] == sha(old)
                def baseline(data):
                    return [line for line in data.splitlines() if json.loads(line)['mode'] in controls]
                assert baseline(old) == baseline(table)
                latest = current['modes'][NAME]
                assert latest['manifest']['draft_config_sha256'] == CONFIG
                assert latest['driver']['driver'] == sha(Path(__file__).with_name('followup.py').read_bytes())
                assert latest['driver']['benchmark'] == current['modes']['original']['driver']['benchmark']
            opts = ['analyze.py', '--root', str(a.out), '--panels', *a.panels]
            with patch.object(sys, 'argv', opts):
                analyze.main()
        finally:
            measure_panel.MODES[:] = previous


if __name__ == '__main__':
    main()
