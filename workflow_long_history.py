"""Long, single-design Fusion continuations from the original author timelines."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

from fusion import FUSION, PREFIX, OutsideGrammar, ext_tokens, sketch_tokens, split_for_project
from workflow_corpus import DEFAULT, digest, lines, observed, record


ALIAS = re.compile(r'([GPRD])(\d+)$')
COMPACT = {'G': 32, 'P': 64, 'R': 16, 'D': 33}


def aliases(tokens):
    """Use the original vocabulary for long sketch-local names. BEGIN/NEXT delimit base-16 digits."""
    for token in tokens:
        m = ALIAS.fullmatch(token)
        if m and int(m[2]) >= COMPACT[m[1]]:
            yield 'BEGIN'
            for nibble in format(int(m[2]), 'x'):
                yield m[1] + str(int(nibble, 16))
            yield 'NEXT'
        elif token.startswith('USE_PREV') and token[8:].isdigit() and int(token[8:]) > 3:
            yield 'BEGIN'
            yield 'USE_PREV'
            yield from ('G' + str(int(d, 16)) for d in format(int(token[8:]), 'x'))
            yield 'NEXT'
        else:
            yield token


def fingerprint(tokens):
    return hashlib.sha256('\x00'.join(tokens).encode()).hexdigest()


def cases(doc, part, min_native_tokens, blocked, extended):
    project = part.split('_')[0]
    history, sketches = ['BOS_PUBLIC'], {}
    for cut, entry in enumerate(sorted(doc['timeline'], key=lambda r: r['index'])):
        key = entry['entity']
        item = doc['entities'][key]
        try:
            if item['type'] == 'Sketch':
                if extended and 'profiles' not in item and 'curves' in item and 'points' in item:
                    item = {**item, 'profiles': {}}
                feature = sketch_tokens(item, bounded=False)
                sketches[key] = item
            elif item['type'] == 'ExtrudeFeature':
                feature = ext_tokens(item, sketches, bounded=not extended)
                if len(history) >= min_native_tokens:
                    # Count the unexpanded original sketch tokens to make long-context bins conservative.
                    context = observed(['author_feature_after_sketch'], ['STATE.UNOBSERVED'], list(aliases(history)))
                    yield record(split_for_project(project), 'fusion:' + project, 'fusion', context,
                                 ['OP.extrude', *aliases(feature[1:-1])], source='Fusion360Gallery-r1.0.1',
                                 source_id=part, prefix_length=len(history), timeline_position=cut)
            else:
                raise OutsideGrammar('unsupported timeline feature')
            history.extend(feature)
        except (OutsideGrammar, KeyError, ValueError, TypeError, IndexError) as exc:
            blocked[str(exc)] += 1
            break


def collect(archive, base_rows, out, minimum, extended=False):
    known, existing, seen = set(), {}, defaultdict(list)
    for row in lines(base_rows):
        if row['split'] == 'train':
            known.update(row['context'] + row['target'] + row.get('rejected', []))
        if row['domain'] == 'fusion' and len(row['context']) >= minimum:
            existing[fingerprint(row['context'])] = row['split']
    blocked, dropped = Counter(), Counter()
    with zipfile.ZipFile(archive) as z:
        members = sorted(n for n in z.namelist() if n.startswith(PREFIX) and n.endswith('.json'))
        for name in members:
            doc = json.loads(z.read(name))
            part = PurePosixPath(name).stem
            for row in cases(doc, part, minimum, blocked, extended):
                code = fingerprint(row['context'])
                if code in existing:
                    dropped['prefix_already_in_primary'] += 1
                elif not set(row['target'] + row['context']).issubset(known):
                    dropped['unseen_in_primary_training_vocabulary'] += 1
                elif len(row['target']) + 1 > 24:
                    dropped['target_exceeds_current_decoder_budget'] += 1
                else:
                    seen[code].append(row)
    accepted = []
    for group in seen.values():
        if len({r['split'] for r in group}) > 1:
            dropped['identical_prefix_crosses_project_splits'] += len(group)
            continue
        unique = {}
        for row in group:
            unique.setdefault(tuple(row['target']), row)
        accepted.extend(unique.values())
        dropped['same_prefix_and_target_in_split'] += len(group) - len(unique)
    out.mkdir(parents=True, exist_ok=True)
    label = '-extended' if extended else ''
    path = out / f'long-rows{label}.jsonl'
    with path.open('w', encoding='utf8', newline='\n') as stream:
        for row in accepted:
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')
    summary = {}
    for split in ('train', 'val', 'test'):
        rows = [row for row in accepted if row['split'] == split]
        summary[split] = {'rows': len(rows), 'projects': len({r['family'] for r in rows}),
                          'designs': len({r['source_id'] for r in rows}),
                          'max_input_tokens': max((len(r['context']) for r in rows), default=0),
                          'prefixes_at_least': {n: sum(r['prefix_length'] >= n for r in rows) for n in [2048, 4096, 8192, 16384]}}
    report = dict(source='Fusion 360 Gallery Reconstruction r1.0.1', archive_sha256=digest(archive),
                  base_rows_sha256=digest(base_rows), rows_sha256=digest(path), input_designs=len(members),
                  min_native_tokens=minimum, splits=summary, exclusions=dict(dropped), stopped_scans=dict(blocked),
                  target='Original next extrusion including its selected sketch/profile, feature mode, direction and extent type.',
                  state='Unobserved. No future geometry or target features in the input.',
                  source_split='fusion.split_for_project(source_id before first underscore), consistent with primary dataset.',
                  scope='Counts by native prefix length before lossless expansion of large local symbol IDs. These are author histories, predominantly sketch topology and geometric constraints; the archive contains sketch/extrude workflows.')
    report['extended'] = extended
    (out / f'long-history-manifest{label}.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive', type=Path, default=FUSION)
    cli.add_argument('--corpus', type=Path, default=DEFAULT / 'workflow_rows.jsonl')
    cli.add_argument('--out', type=Path, default=DEFAULT)
    cli.add_argument('--min-native-tokens', type=int, default=2048)
    cli.add_argument('--extended', action='store_true', help='Permit long relative sketch/profile references and sketches with no recorded profile.')
    args = cli.parse_args()
    print(json.dumps(collect(args.archive, args.corpus, args.out, args.min_native_tokens, args.extended)['splits']))
