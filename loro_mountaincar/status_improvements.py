"""Read-only progress for all planned cases. Python standard library, no GPU access."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/improvements'
OLD=ROOT/'results'
WORK=ROOT/'.runs/improvements'
SEEDS=range(42069,42074)
EXTRA=range(42074,42079)
MAIN='A B C14 D BC F S T Z P R RD RBC'.split()
SUPP='Dperm BCperm Rperm JSdemo JSeq JSoff JSon JSD JSBC Raw HeadA HeadD HeadBC'.split()
CONFIRM='A D BC Dperm BCperm'.split()
ARCHIVE='R RD RBC RBCperm M7 M7D M7BC Rstd RDstd RBCstd R10 R10D R10BC HeadR HeadRD HeadRBC'.split()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def cases():
    optional=[x for x in ('J','Zeq','Peq','Jeq') if (OUT/f'train/{x}_42069/b290/progress.json').exists()]
    for a in MAIN+optional:
        n=270 if a in ('R','RD','RBC') else 290
        for s in SEEDS:
            p=OUT/f'train/{a}_{s}/b{n}'
            imported=False
            if a in ('A','B','C14'):
                p=(OLD/f'teacher14/train/C_{s}/b290' if a=='C14' else OLD/f'prompt_ab/train/{a}_{s}/b290')
                imported=True
            if a=='R' and s==42069:
                p=OLD/'step6_gpu251/local/32b_30_3000/r1_main'
                imported=True
            yield 'main',a,s,n,p,OUT/f'tests/{a}_{s}',imported
    for phase,arms,seeds in [('supplement',SUPP,SEEDS),('confirm',CONFIRM,EXTRA)]:
        for a in arms:
            for s in seeds:
                p=OUT/f'extra/{a}_{s}'
                yield phase,a,s,270 if a=='Rperm' else 290,p/'run',p/'tests',False
    for a in ARCHIVE:
        for s in EXTRA if a in ('R','RD','RBC') else SEEDS:
            root=OUT/f'archive32/{a}_{s}'
            old=a=='R10' and s==42069
            p=OLD/'step6_gpu251/local/32b_10_3000/r1_main' if old else root/'run'
            yield 'archive32',a,s,290 if a.startswith('R10') else 270,p,root/'tests',old


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--detail',action='store_true')
    opts=cli.parse_args()
    stats={}
    active=[]
    for phase,arm,s,n,p,test,old in cases():
        summary=stats.setdefault((phase,arm),Counter())
        summary['expected']+=1
        summary['imported']+=int(old)
        if (p/'progress.json').exists():
            meta=read(p/'progress.json')
            assert meta['seed']==s and meta['online_blocks']==n
            if meta['status']=='complete':
                summary['done']+=1
                summary['tested']+=int((test/'summary.json').exists())
            else:
                active.append(f"{arm} {s} {meta['status']} {meta['completed']}/{n}")
    count=Counter()
    for (phase,arm),rec in stats.items():
        count.update(rec)
        if opts.detail:
            print(f"{phase:11} {arm:9} {rec['done']}/{rec['expected']} complete, {rec['tested']} tested, {rec['imported']} reused")
    print(f"{count['done']}/{count['expected']} complete incl. {count['imported']} reused; {count['tested']} evaluated")
    for line in active:
        print(line)
    for a in ('P','Z'):
        progress=WORK/f'progress_{a}.json'
        p=read(progress) if progress.exists() else None
        ready=sum((OUT/f'collection/{a}/{i}.json').exists() for i in (a+'0',a+'1',a+'2'))
        if p:
            latest=len(list((WORK/f"calls/{a}{p['group']}").glob('*.npz')))
            print(f"{a}: {ready}/3 groups complete; last logged batch {p['group']+1}, step {p['step']}, {latest} new cached calls")
    extra=OUT/'jev_score/continuity'
    if extra.exists():
        done=tested=0
        progress=[]
        for s in SEEDS:
            path=extra/str(s)/'run/progress.json'
            if path.is_file():
                meta=read(path)
                if meta['status']=='complete':
                    done+=1
                    tested+=int((path.parent.parent/'tests/summary.json').is_file())
                else:
                    progress.append(f"{s} {meta['status']} {meta['completed']}/290")
        print(f"Separate JSboth: {done}/5 complete, {tested} evaluated",*progress)
    interruptions={'extra_queue2b':'HeadD_42069_b1','extra_queue3':'BC_42078_offline'}
    for p in sorted(WORK.glob('*queue*.log')):
        text=p.read_text(encoding='utf-8-sig',errors='replace').splitlines()
        error=any('Traceback' in row for row in text)
        last=text[-1][:100] if text else ''
        note='ERROR' if error else ''
        resume=p.stem+'_resume'
        if error and p.stem in interruptions and (WORK/(resume+'.log')).exists():
            saved=OUT/'interruptions'/interruptions[p.stem]/p.name
            if saved.exists() and saved.read_bytes()==p.read_bytes():
                note='recorded interruption'
                last='see '+resume
        print(p.stem,sum(row.startswith('DONE ') for row in text),'done',note,last)


if __name__=='__main__':
    main()
