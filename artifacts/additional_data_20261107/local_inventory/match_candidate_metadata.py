"""Match public candidate identity metadata to the local union; no image downloads."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import re

OUT=Path(__file__).resolve().parent
META=OUT.parent/'metadata'
SOURCES={
    'MILK10k':['milk10k.csv','milk10k_training_input.csv','milk10k_challenge_metadata.csv'],
    'PROVe-AI':['prove-ai.csv'],
    'Clonal_SK':['clonal_sk_534.csv'],
    'MEL_SELF':['mel_self_485.csv'],
    'BCC_subtypes':['bcc_subtypes_487.csv'],
}


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def values(text):return set(filter(None,str(text or '').split('|')))


def main():
    local_path=OUT/'canonical_identity_union.csv';local=read(local_path)
    indexes={kind:defaultdict(list) for kind in ('image','lesion','patient','sha256','md5')}
    for record in local:
        if re.fullmatch(r'ISIC_\d+',record['image_id']):indexes['image'][record['image_id']].append(record)
        for field,kind,pattern in [('lesion_ids','lesion',r'IL_\d+'),('patient_ids','patient',r'IP_\d+')]:
            for value in values(record[field]):
                if re.fullmatch(pattern,value):indexes[kind][value].append(record)
        for kind in ('sha256','md5'):
            for value in values(record[kind]):indexes[kind][value].append(record)
    candidates={};inputs={'canonical_identity_union.csv':sha(local_path)};metadata_counts={}
    allowed={'isic_id','image_id','image_name','image_filename','filename','lesion_id','patient_id','image_type','sha256','md5','image_manipulation'}
    for collection,names in SOURCES.items():
        for name in names:
            path=META/name;inputs['../metadata/'+name]=sha(path);raw=read(path);metadata_counts[name]=len(raw)
            for full in raw:
                row={k:v for k,v in full.items() if k in allowed}
                image_id=row.get('isic_id') or row.get('image_id') or row.get('image_name') or row.get('image_filename') or row.get('filename')
                image_id=Path(image_id).stem if image_id else ''
                if not re.fullmatch(r'ISIC_\d+',image_id):raise ValueError((name,image_id))
                value=candidates.setdefault((collection,image_id),{'collection':collection,'isic_id':image_id,
                    **{k:set() for k in ('lesion','patient','image_types','manipulations','metadata_files','sha256','md5')}})
                value['metadata_files'].add(name)
                for field,key,pattern in [('lesion_id','lesion',r'IL_\d+'),('patient_id','patient',r'IP_\d+')]:
                    item=row.get(field,'')
                    if item:
                        if not re.fullmatch(pattern,item):raise ValueError((name,field,item))
                        value[key].add(item)
                for field,key in [('image_type','image_types'),('image_manipulation','manipulations'),('sha256','sha256'),('md5','md5')]:
                    if row.get(field):value[key].add(row[field])
    candidate_indexes={kind:defaultdict(set) for kind in ('image','lesion','patient')}
    for (collection,image),record in candidates.items():
        candidate_indexes['image'][image].add(collection)
        for kind in ('lesion','patient'):
            for value in record[kind]:candidate_indexes[kind][value].add(collection)
    ledger=[];edges=[]
    for (collection,image),record in sorted(candidates.items()):
        matches={kind:{} for kind in indexes}
        for kind,keys in {'image':{image},'lesion':record['lesion'],'patient':record['patient'],'sha256':record['sha256'],'md5':record['md5']}.items():
            for key in keys:
                for local_record in indexes[kind].get(key,[]):
                    identity=(local_record['source'],local_record['image_id'])
                    matches[kind][identity]=local_record
                    edges.append({'collection':collection,'candidate_isic_id':image,'match_type':kind,'matched_key':key,
                        'local_source':identity[0],'local_image_id':identity[1],'local_roles':local_record['roles']})
        matched_keys=set().union(*(set(v) for v in matches.values()))
        matched_roles=set();matched_sources=set()
        for group in matches.values():
            for local_record in group.values():
                matched_roles.update(values(local_record['roles']));matched_sources.add(local_record['source'])
        paired={}
        for kind,keys in {'image':{image},'lesion':record['lesion'],'patient':record['patient']}.items():
            paired[kind]=set().union(*(candidate_indexes[kind].get(key,set()) for key in keys))-{collection}
        ledger.append({'collection':collection,'isic_id':image,'global_lesion_ids':'|'.join(sorted(record['lesion'])),
            'global_patient_ids':'|'.join(sorted(record['patient'])),'image_types':'|'.join(sorted(record['image_types'])),
            'is_dermoscopic':any('dermoscop' in kind.lower() for kind in record['image_types']),
            'image_manipulation':'|'.join(sorted(record['manipulations'])),'metadata_files':'|'.join(sorted(record['metadata_files'])),
            **{f'local_{kind}_matched_images':len(group) for kind,group in matches.items()},
            'local_unique_matched_images':len(matched_keys),'local_matched_sources':'|'.join(sorted(matched_sources)),
            'local_matched_roles':'|'.join(sorted(matched_roles)),
            **{f'other_candidate_{kind}_matched_collections':'|'.join(sorted(v)) for kind,v in paired.items()},
            'patient_id_available':bool(record['patient']),'lesion_id_available':bool(record['lesion']),
            'hash_comparison_available':bool(record['sha256'] or record['md5']),
            'identity_screen':'known_overlap_or_linked_case' if matched_keys else 'no_known_identifier_overlap',
            'fresh_independence_certified':False})
    ledger_path=OUT/'candidate_overlap_ledger.csv'
    with ledger_path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(ledger[0]));writer.writeheader();writer.writerows(ledger)
    edge_path=OUT/'candidate_local_overlap_edges.csv'
    with edge_path.open('w',encoding='utf-8',newline='') as stream:
        fields=['collection','candidate_isic_id','match_type','matched_key','local_source','local_image_id','local_roles']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(edges)
    summary=[]
    for collection in SOURCES:
        for subset in ('all_metadata','dermoscopic_only'):
            records=[r for r in ledger if r['collection']==collection and (subset=='all_metadata' or r['is_dermoscopic'])]
            summary.append({'collection':collection,'subset':subset,'images':len(records),
                'global_lesion_ids':len(set().union(*(values(r['global_lesion_ids']) for r in records))),
                'global_patient_ids':len(set().union(*(values(r['global_patient_ids']) for r in records))),
                'images_missing_lesion_id':sum(not r['lesion_id_available'] for r in records),
                'images_missing_patient_id':sum(not r['patient_id_available'] for r in records),
                **{f'images_with_local_{kind}_match':sum(r[f'local_{kind}_matched_images']>0 for r in records) for kind in indexes},
                'images_with_any_known_local_identity_or_hash_link':sum(r['local_unique_matched_images']>0 for r in records),
                'images_with_no_known_local_identity_link':sum(r['local_unique_matched_images']==0 for r in records),
                'images_with_any_candidate_collection_link':sum(any(r[f'other_candidate_{kind}_matched_collections'] for kind in ('image','lesion','patient')) for r in records),
                'available_hash_images':sum(r['hash_comparison_available'] for r in records)})
    pairs=[]
    for i,a in enumerate(SOURCES):
        for b in list(SOURCES)[i+1:]:
            arows=[r for r in ledger if r['collection']==a];brows=[r for r in ledger if r['collection']==b]
            pairs.append({'collection_a':a,'collection_b':b,
                'shared_image_ids':len({r['isic_id'] for r in arows}&{r['isic_id'] for r in brows}),
                **{f'shared_global_{kind}_ids':len(set().union(*(values(r[f'global_{kind}_ids']) for r in arows)) & set().union(*(values(r[f'global_{kind}_ids']) for r in brows))) for kind in ('lesion','patient')}})
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'scope':'Public candidate identity metadata versus local identity union; no labels/outcomes used for matching, no image download or inference.',
        'input_sha256':inputs,'metadata_file_counts':metadata_counts,'summary':summary,'candidate_pairwise_overlap':pairs,
        'outputs_sha256':{ledger_path.name:sha(ledger_path),edge_path.name:sha(edge_path)},'code_sha256':sha(Path(__file__)),
        'limitations':['No candidate image bytes or hashes supplied by these CSV metadata files; exact byte overlap has NOT been ruled out.',
            'Global ISIC image IDs and IL_/IP_ identifiers are matched exactly. Legacy BCN/HAM lesion and local DERM patient namespaces are not guessed to be global equivalents.',
            'MILK variants do not provide a prior-ISIC-ID crosswalk here; transformed/renamed earlier images may evade identifier matching.',
            'Missing patient IDs prevent proof of independence; no known identifier overlap is only a screening result.',
            'Any matched local role is retained. Protected test/HIBA/DERM-test/PH2 links require exclusion from training or review before eligibility.',
            'Candidate collections can share patients or lesions even without identical image IDs; linked cases cannot be split into fit versus confirmation cohorts.']}
    (OUT/'candidate_overlap_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'summary':summary,'candidate_pairwise_overlap':pairs,'edges':len(edges)},indent=2))


if __name__=='__main__':main()
