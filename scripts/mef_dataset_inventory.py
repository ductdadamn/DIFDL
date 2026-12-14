#!/usr/bin/env python3
"""CPU-only, read-only inventory of MEF development data. Never opens test images."""
import argparse, csv, hashlib, json, re, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ID = re.compile(r'(?i)X\d{8,}')
GENS = {'anytext','textdiffuser','textdiffuser2','td2','commercial','gpt','chatgpt','gemini','canva'}
def norm(s): return re.sub(r'[^a-z0-9]','',s.lower())
def sid(s):
    m=ID.search(str(s)); return m.group(0).upper() if m else str(s).strip().upper()
def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def imagehash(a):
    h=hashlib.sha256(str(a.shape).encode());h.update(a.tobytes());return h.hexdigest()
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def counts(c): return dict(sorted(c.items()))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--benchmark',type=Path,action='append',default=[]);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    root=a.root.resolve(); manifest=a.manifest.resolve(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    rows=readcsv(manifest); req={'image','mask','source_id','split','generator','operation'}
    if not rows or not req.issubset(rows[0]): raise ValueError('Bad MEF manifest')
    errors=[]; warnings=[]; protected=set(); origins={}; canonical={}; coverage=Counter(); sources=defaultdict(set); inventory=[]; details=[]; hash_index=defaultdict(list); path_index=defaultdict(list)
    # Canonical split lists, not a scan of test images. Prefer normalized release lists.
    candidates=[root/'data_synth'/'splits',root/'findit2',root/'data_synth'/'data_synth'/'splits']
    for base in candidates:
        names={s:next((p for p in [base/f'findit2_clean_{s}.txt',base/f'{s}.txt'] if p.is_file()),None) for s in ('train','val','test')}
        if not all(names.values()): continue
        for s,p in names.items():
            ids={m.group(0).upper() for m in ID.finditer(p.read_text(encoding='utf-8-sig'))}
            canonical[s]=ids;origins[s]=str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
        break
    if canonical:
        protected.update(canonical['test']);
        for x,y in [('train','val'),('train','test'),('val','test')]:
            overlap=canonical[x]&canonical[y]
            if overlap: warnings.append(f'Canonical lists overlap {x}/{y}: {len(overlap)}; protect all test IDs; resolve before reuse')
    else: warnings.append('No complete canonical FindIt2 split lists located; cannot certify source separation')
    # Reserve every test source from MEF and explicit group manifest(s); never open test pixels.
    for r in rows:
        if r['split'].strip().lower()=='test': protected.add(sid(r['source_id']))
    benchmarks=list(a.benchmark)
    for d in [root/'manifests',root/'results_benchmark']:
        if d.is_dir(): benchmarks.extend(p for p in sorted(d.glob('*.csv')) if 'manifest' in p.name.lower() or 'all4test' in p.name.lower() or p.name.lower() == 'benchmark.csv')
    bm=[]
    for p in dict.fromkeys(x.resolve() for x in benchmarks):
        try:
            rr=readcsv(p)
            if not rr or not {'source_id','split'}.issubset(rr[0]): raise ValueError('missing source_id/split')
            ids={sid(r['source_id']) for r in rr if r['split'].strip().lower()=='test' and r['source_id'].strip()}
            protected.update(ids);bm.append({'path':str(p),'sha256':filehash(p),'test_sources':len(ids)})
        except Exception as e: warnings.append(f'Benchmark manifest not read: {p}: {e}')
    if not bm: warnings.append('Common benchmark manifest not found; supply --benchmark before locking new splits')
    for i,r in enumerate(rows,2):
        sp=r['split'].strip().lower(); g=r['generator'].strip().lower(); op=r['operation'].strip().lower(); source=sid(r['source_id']); key=f'{sp}/{g}/{op}'
        coverage[key]+=1;sources[sp].add(source)
        if not source or sp not in {'train','val','test'}: errors.append(f'row {i}: invalid split/source');continue
        if sp=='test': continue
        if source in protected: errors.append(f'row {i}: reserved test source {source}')
        if norm(g) in GENS: errors.append(f'row {i}: protected generator {g}')
        if canonical and source not in canonical.get(sp,set()): warnings.append(f'row {i}: source {source} not listed in canonical {sp}')
        try:
            p=(manifest.parent/r['image']).resolve(); path_index[str(p)].append((i,sp));
            with Image.open(p) as im:
                fmt=im.format; w,h=im.size; sampling=im.info.get('subsampling'); rgb=np.asarray(im.convert('RGB')); quant=bool(getattr(im,'quantization',None))
            digest=imagehash(rgb); hash_index[digest].append((i,sp,source)); del rgb
            pix=0; boxw=boxh=0; ambiguous=0; after=0
            if r['mask'].strip():
                m=(manifest.parent/r['mask']).resolve()
                with Image.open(m) as im:
                    if im.size!=(w,h): raise ValueError('mask/image size mismatch')
                    raw=np.asarray(im.convert('L'))
                # Compare both binary conventions; report ambiguity rather than silently relabel.
                mask=raw> (0 if raw.max()<=1 else 127);pix=int(mask.sum());ambiguous=int(((raw>0)&(raw<=127)).sum()) if raw.max()>1 else 0
                if pix:
                    yy,xx=np.where(mask);boxw=int(xx.max()-xx.min()+1);boxh=int(yy.max()-yy.min()+1)
                factor=min(512/w,512/h,1);after=int((np.asarray(Image.fromarray(mask.astype('uint8')).resize((max(1,round(w*factor)),max(1,round(h*factor))),Image.Resampling.NEAREST))>0).sum())
            if (op=='clean') != (pix==0): raise ValueError('clean/forged mask contradicts operation')
            frac=pix/(w*h);size_bin='clean' if not pix else 'tiny' if frac<.001 else 'small' if frac<.01 else 'large'
            details.append(dict(row=i,split=sp,source_id=source,generator=g,operation=op,format=fmt,width=w,height=h,jpeg_quantization=quant,mask_pixels=pix,mask_fraction=frac,mask_bbox_width=boxw,mask_bbox_height=boxh,mask_pixels_after_512=after,ambiguous_low_mask_pixels=ambiguous,size_bin=size_bin,decoded_sha256=digest))
            if pix and not after: warnings.append(f'row {i}: forged mask disappears after 512 resize')
        except Exception as e: errors.append(f'row {i}: {type(e).__name__}: {e}')
    for x,y in [('train','val'),('train','test'),('val','test')]:
        both=sources[x]&sources[y]
        if both: errors.append(f'MEF manifest {x}/{y} source overlap: {sorted(both)}')
    exact=[v for v in hash_index.values() if len(v)>1]; cross=[v for v in exact if len({x[1] for x in v})>1]
    if cross:errors.append(f'{len(cross)} decoded-exact cross-development-split duplicate groups')
    dup_paths=[v for v in path_index.values() if len(v)>1]
    if dup_paths: warnings.append(f'{len(dup_paths)} repeated development image paths')
    # Inventory paths and counts only for additional released development data.
    for base in [root/'data_synth',root/'data_synth'/'data_synth']:
        if not base.is_dir():continue
        for gen in sorted(base.iterdir()):
            if not gen.is_dir():continue
            for sp in ['train','val']:
                d=gen/sp
                if not d.is_dir():continue
                inventory.append({'generator_directory':gen.name,'split':sp,'images':sum(p.is_file() for p in (d/'images').glob('*')),'masks':sum(p.is_file() for p in (d/'masks').glob('*')),'pristine':sum(p.is_file() for p in (d/'pristine').glob('*')),'path':str(d)})
    report={'manifest_sha256':filehash(manifest),'coverage_all_splits':counts(coverage),'source_counts':{k:len(v) for k,v in sources.items()},'canonical_split_paths':origins,'canonical_counts':{k:len(v) for k,v in canonical.items()},'benchmark_manifests':bm,'protected_test_source_count':len(protected),'development_rows_inspected':len(details),'format_by_generator':counts(Counter(f"{r['split']}/{r['generator']}/{r['format']}" for r in details)),'size_by_operation':counts(Counter(f"{r['split']}/{r['operation']}/{r['size_bin']}" for r in details)),'duplicate_groups_dev':len(exact),'cross_split_duplicate_groups_dev':len(cross),'available_development_directories':inventory,'error_count':len(errors),'warning_count':len(warnings),'errors':errors,'warnings':warnings,'decision':'BLOCK' if errors or not canonical or not bm else 'STRUCTURAL_CHECK_ONLY','limitations':['No test pixels opened; test protection uses source IDs, not content matching.','No near-duplicate/template or semantic mask verification, no generation, no GPU training.','Inventory directories are not approved training data.','Source identifiers and hashes are metadata; no raw images or OCR text exported.']}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(out/'reserved_test_ids.txt').write_text('\n'.join(sorted(protected))+'\n',encoding='utf-8')
    with (out/'development_rows.csv').open('w',newline='',encoding='utf-8') as f:
        if details: writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
    zip_path=out.parent/(out.name+'_RESULTS_UPLOAD.zip')
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for n in ['report.json','reserved_test_ids.txt','development_rows.csv']:z.write(out/n,n)
    print(json.dumps({k:report[k] for k in ['decision','development_rows_inspected','protected_test_source_count','error_count','warning_count']},indent=2));print('RESULT ZIP:',zip_path)
    return 2 if report['decision']=='BLOCK' else 0
if __name__=='__main__':raise SystemExit(main())
