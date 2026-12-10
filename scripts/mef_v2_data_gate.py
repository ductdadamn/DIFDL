"""Audit proposed receipt-only crossed training additions; does not generate or train."""
import argparse, json, sys
from pathlib import Path
from collections import Counter, defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'MEF_FULL_CYCLE'))
from run import read_rows
from full_cycle import audit, sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--extra-manifest',required=True);p.add_argument('--size',type=int,default=512);p.add_argument('--check-only',action='store_true',required=True);a=p.parse_args()
    base=read_rows(a.manifest);extra=read_rows(a.extra_manifest)
    known={r['source_id']:r['split'] for r in base};train_gens={r['generator'].lower() for r in base if r['split']=='train'}
    protected={r['generator'].lower() for r in base if r['split']=='test'}-train_gens
    protected|={'anytext','textdiffuser','textdiffuser2','textdiffuser-2','td2'}
    errors=[];paths={r['image'] for r in base}
    for r in extra:
        g=r['generator'].lower();op=r['operation'].lower()
        if r['split']!='train' or known.get(r['source_id'])!='train':errors.append('not a known train source: '+r['source_id'])
        if g in protected:errors.append('protected generator: '+g)
        if op not in {'replacement','removal','insertion','clean'}:errors.append('unknown operation: '+op)
        if r['image'] in paths:errors.append('duplicate image path: '+r['image'])
        paths.add(r['image'])
    if errors:raise ValueError(json.dumps(errors[:20]))
    aud=audit(base+extra,a.size)
    if aud['invalid'] or aud['cross_split_exact_duplicates'] or aud['decoded_exact_duplicates_within_or_across_by_later_split']:raise ValueError('content audit failed: '+json.dumps(aud))
    train=[r for r in base+extra if r['split']=='train' and r['operation']!='clean'];coverage=Counter((r['generator'],r['operation']) for r in train);ops=defaultdict(set);gens=defaultdict(set)
    for g,o in coverage:ops[o].add(g);gens[g].add(o)
    report={'base_sha256':sha(a.manifest),'extra_sha256':sha(a.extra_manifest),'extra_n':len(extra),'train_coverage':{g+' / '+o:n for (g,o),n in sorted(coverage.items())},'generators_per_operation':{o:sorted(ops[o]) for o in ['replacement','removal','insertion']},'multi_operation_generators':{g:sorted(v) for g,v in gens.items() if len(v)>1},'coverage_minimum_met':all(len(ops[o])>=2 for o in ['replacement','removal','insertion']) and sum(len(v)>1 for v in gens.values())>=2,'note':'Coverage is not proof of semantic mask correctness, generator independence, or matched training budget. Manual QA and separate approved development holdout required. No model trained.'}
    print(json.dumps(report,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
