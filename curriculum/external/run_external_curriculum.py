"""External TSD curriculum bridge. Uses the preserved curriculum V5/V6 modules."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

PIECES = 'ITLJZSO'
EMPTY = '_N-.0'


def records(path):
    with path.open(encoding='utf-8-sig') as f:
        for i,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except json.JSONDecodeError as e: raise ValueError(f'{path}:{i}: {e}') from e


def board_grid(board):
    if not 1 <= len(board) <= 20 or any(len(row)!=10 for row in board):
        raise ValueError('Expected 1–20 top-down rows of width 10')
    def cell(x):
        if x in (0,1): return int(x)
        if isinstance(x,str) and len(x)==1:
            if x in EMPTY: return 0
            if x in PIECES+'GX#1': return 1
        raise ValueError(f'Unknown cell {x!r}')
    return [[0]*10 for _ in range(20-len(board))]+[[cell(x) for x in row] for row in board]


def normalize(r):
    b=board_grid(r['board']); stream=''.join(r['stream']).upper()
    hold=r.get('hold') or None
    if r.get('no_hold') and hold is not None: raise ValueError('Synthetic no-hold record has held piece')
    if len(stream)<2 or any(p not in PIECES for p in stream) or (hold is not None and hold not in list(PIECES)):
        raise ValueError('Need current piece + known preview stream and valid optional hold')
    if any(all(row) for row in b): raise ValueError('Uncleared full row')
    return b,stream,hold


def record_key(r):
    b,s,h=normalize(r)
    return hashlib.sha256(json.dumps([b,s,h]).encode()).hexdigest()


def write_line(f,r):
    f.write(json.dumps(r,separators=(',',':'))+'\n'); f.flush()


def curated(a):
    """Import the site's documented learnfromai JSON schema (not its PC database)."""
    data=json.loads(a.input.read_text(encoding='utf-8-sig')); counts=Counter()
    with a.output.open('x',encoding='utf8') as f:
        for k,v in data.items():
            if not v.get('winning_requirement',{}).get('tsd'): continue
            r=dict(id=f'learnfromai:{k}',source='learnfromai',family=f'learnfromai:{k}',board=v['board'],stream=v['queue'],hold=None,goal=v['winning_requirement'])
            normalize(r); write_line(f,r); counts['exported']+=1
    print(dict(counts))


def extract(a):
    """Extract literal Fumen codes from the local fancy-t-spin Markdown collection."""
    root=a.input/'src'/'routes'/'blog'
    if not root.is_dir(): raise ValueError('Expected local fancy-t-spin repository')
    seen=set()
    with a.output.open('x',encoding='utf8') as f:
        for p in sorted(root.rglob('*.md')):
            relative=p.relative_to(root)
            if 'pc-table' in relative.parts: continue
            for code in re.findall(r'\{\{fumen\s+data="(v(?:110|115)@[A-Za-z0-9+/?]+)"',p.read_text(encoding='utf8')):
                if code in seen: continue
                seen.add(code); key=hashlib.sha256(code.encode()).hexdigest()[:16]
                write_line(f,dict(id=f'fancy:{key}',family=str(relative),fumen=code,source='https://github.com/eight04/fancy-t-spin'))
    print('FUMENS',len(seen))


def generate(a):
    """Generate candidates using a user-authorized local copy of upstream practice site."""
    from functools import partial
    from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
    from threading import Thread
    from playwright.sync_api import sync_playwright
    if not (a.site/'tspin-challenge.html').is_file(): raise ValueError('Expected local practice site checkout')
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(a.site.resolve())))
    Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{server.server_port}'
    revision=hashlib.sha256((a.site/'script7.js').read_bytes()).hexdigest()
    seen={record_key(r) for r in records(a.output)} if a.output.exists() else set()
    try:
        with sync_playwright() as p, a.output.open('a',encoding='utf8') as f:
            browser=p.chromium.launch(); page=browser.new_page()
            page.route('**/*',lambda route: route.continue_() if route.request.url.startswith(url+'/') else route.abort())
            page.goto(url+'/tspin-challenge.html',wait_until='domcontentloaded')
            page.wait_for_function("typeof play_a_map === 'function' && typeof Config !== 'undefined' && typeof Record !== 'undefined'")
            page.evaluate("""seed => {let s=seed>>>0; Math.random=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296;};}""",a.seed)
            if getattr(a,'demonstrations',False):
                page.evaluate("""() => {const original=play, originalMove=try_a_move;
                    window.backwardMoves=[];
                    try_a_move=function(){const ok=originalMove(); if(ok) window.backwardMoves[Record.board.length-1]=game.to_shape().map(([x,y])=>[x,19-y]); return ok;};
                    play=function(){
                    window.backwardRecord=JSON.parse(JSON.stringify({boards:Record.board,pieces:Record.piece_added,cells:window.backwardMoves,finished:Record.finished_map}));
                    return original();
                };}""")
            accepted=len(seen)
            for i in range(a.attempts):
                if accepted>=a.count: break
                # Source stores rows bottom-up and uses G as locked garbage, N as empty.
                r=page.evaluate("""opts => {
                    Config.no_of_piece=opts.pieces; Record.shuffled_queue=[]; play_a_map('tsd');
                    if(Record.shuffled_queue.length!==opts.pieces) return null;
                    const board=b=>b.slice().reverse().map(r=>r.join(''));
                    if(!opts.demonstrations) return {board:board(game.board),stream:Record.shuffled_queue.join(''),hold:null};
                    const record=window.backwardRecord;
                    const clean=b=>b.slice().reverse().map(r=>r.map(c=>c==='G'?'G':'N').join(''));
                    const n=Math.min(3,record.boards.length);
                    if(n<1) return null;
                    const moves=[];
                    for(let j=n-1;j>=0;j--) moves.push({piece:record.pieces[j],cells:record.cells[j],before:clean(record.boards[j]),after:clean(j?record.boards[j-1]:record.finished)});
                    moves.push({piece:'T',before:clean(record.finished),goal:'tsd'});
                    return {board:moves[0].before,stream:moves.map(m=>m.piece).join(''),hold:null,no_hold:true,moves,
                            queue_origin:'synthetic_solution_order',demonstration_kind:'backwards_board_transitions'};
                }""",dict(pieces=a.pieces,demonstrations=getattr(a,'demonstrations',False)))
                if r is None: continue
                r.update(id=f'practice:{a.seed}:{i}',source='practice_generated',family=f'practice:{a.seed}:{i}',source_url='https://github.com/himitsuconfidential/downstack-practice',source_revision=revision)
                if getattr(a,'demonstrations',False): r['source']='practice_backward_demonstration'
                try: key=record_key(r)
                except (ValueError,TypeError): continue
                if key in seen: continue
                seen.add(key); write_line(f,r); accepted+=1
                if accepted%100==0: print('GENERATED',accepted,'attempts',i+1,flush=True)
                if accepted>=a.count: break
            browser.close(); print('GENERATED_DONE',accepted,flush=True)
    finally: server.shutdown(); server.server_close()


def mine(a):
    """Mine normalized per-lock JSONL; each line is a replay game with a locks array."""
    n=0
    with a.output.open('x',encoding='utf8') as f:
        for game in records(a.input):
            locks=game['locks']; gid=str(game['game_id'])
            for end,lock in enumerate(locks):
                if lock.get('spin')!='T Full' or lock.get('lines')!=2: continue
                for depth in range(2,min(a.depth,end+1)+1):
                    start=end-depth+1; root=locks[start]
                    seq=locks[start:end+1]
                    if any('cells' not in x or 'placed' not in x for x in seq): continue
                    r=dict(id=f'{gid}:{start}:{end}',source='human_replay',family=gid,board=root['board'],stream=root['stream'],hold=root.get('hold'),moves=[dict(cells=x['cells'],piece=x['placed'],before=x['board']) for x in seq])
                    normalize(r); write_line(f,r); n+=1
    print('MINED',n)


def make_root(r,teacher,seed):
    from tetris_ai.multiplayer import BattleMatch
    board,stream,hold=normalize(r)
    # Fill only missing preview tail, deterministically; never certify a path consuming it.
    rng=random.Random(seed); ids=[PIECES.index(p) for p in stream]
    while len(ids)<12:
        bag=list(range(7)); rng.shuffle(bag); ids.extend(bag)
    env=BattleMatch('balanced','balanced',seed,300,player_pps=1.,recovery_weight=teacher.recovery_weight,observation_version=teacher.observation_version)
    b=env.player; qlen=len(b.queue); b.board=[[0]*10 for _ in range(b.hidden_rows)]+board
    b.current_piece=ids[0]; b.queue=ids[1:1+qlen]; b.bag=ids[1+qlen:]; b.held_piece=-1 if hold is None else PIECES.index(hold); b.hold_used=False
    b.current_pos=[3,0]; b.current_rotation=0
    if not b.is_valid_position(b._get_rotated_piece(0),b.current_pos): return None
    return env


def follow(root,moves,known,teacher,device,no_hold=False):
    import curriculum.legacy.run_curriculum_v5 as v
    from tetris_ai.tetris import TETROMINOS
    # Branch over legal lock histories sharing a footprint, including hold variants.
    frontier=[(copy.deepcopy(root),[],0)]; teacher_result=None
    for move in moves:
        nxt=[]; target={tuple(x) for x in move['cells']} if 'cells' in move else None
        if (target is not None and len(target)!=4) or move['piece'] not in PIECES: return []
        if target is None and 'after' not in move and move.get('goal')!='tsd': return []
        for env,path,used in frontier:
            if env.outcome: continue
            if 'before' in move and env.player.board[env.player.hidden_rows:]!=board_grid(move['before']): continue
            for e in v.items(env):
                k,(state,_)=e; piece=int(state[2][3]); x,y=k[0]
                if no_hold and k[2]: continue
                if PIECES[piece]!=move['piece']: continue
                if move.get('goal')=='tsd' and int(state[1][8])!=2: continue
                footprint={(x+int(dx),y+int(dy)-env.player.hidden_rows) for dx,dy in TETROMINOS[piece][k[1]]}
                if target is not None and footprint!=target: continue
                consumed=1+int(bool(k[2]) and env.player.held_piece==-1)
                if used+consumed>known: continue
                child=v.advance(copy.deepcopy(env),e); new=path+[k]
                if 'after' in move and child.player.board[child.player.hidden_rows:]!=board_grid(move['after']): continue
                if move.get('goal')=='tsd' and not v.hit(child): continue
                if v.hit(child):
                    if len(new)==len(moves) and len(new)>=2:
                        if teacher_result is None: teacher_result=v.greedy(root,teacher,device,len(new))
                        already,ref,_=teacher_result
                        if not already and v.safe(child,ref,root): nxt.append((child,new,used+consumed))
                elif len(new)<len(moves) and not child.outcome:
                    holes,height=v.health(child.player); start_holes,_=v.health(root.player)
                    if height<19 and holes<=start_holes+4: nxt.append((child,new,used+consumed))
        frontier=nxt[:32]
        if not frontier: return []
    return [p for env,p,_ in frontier if v.hit(env)]


def fork_bank(base,dest,external_only=False):
    import curriculum.run_curriculum_v6 as v6
    if dest.resolve()==base.resolve(): raise ValueError('Use a separate destination bank')
    if dest.exists():
        if not (dest/'external_config.json').exists(): raise ValueError('Destination is not a completed external bank')
        existing=v6.read_json(dest/'external_config.json')
        if existing['base']!=str(base.resolve()) or existing.get('external_only',False)!=external_only: raise ValueError('Different base bank or external-only setting')
        return
    stage=dest.with_name(dest.name+'.creating')
    if stage.exists(): raise ValueError(f'Incomplete staging directory {stage}; inspect/remove it before retrying')
    stage.mkdir(parents=True)
    shutil.copy2(base/'collection_config.json',stage/'collection_config.json')
    for split in ('train','validation','test'):
        (stage/split).mkdir()
    for m in v6.manifests(base):
        if external_only and m['split']=='train': continue
        src=base/m['file']; dst=stage/m['file']
        if v6.digest(src)!=m['sha256']: raise ValueError(f'Corrupt source {src}')
        shutil.copy2(src,dst); shutil.copy2(src.with_suffix('.json'),dst.with_suffix('.json'))
    v6.atomic_json(stage/'external_config.json',dict(base=str(base.resolve()),base_signature=v6.Bank(base).signature(),external_only=external_only))
    stage.rename(dest)


def certify(a):
    from tetris_ai.collection_io import writer_lock
    with writer_lock(a.bank.with_name(a.bank.name+'.writer.lock')):
        return certify_locked(a)


def pin_import(settings, signature, input_path, batches=False):
    """Legacy single-input pinning or explicitly opted-in immutable batches."""
    if not batches:
        if 'imports' in settings: raise ValueError('Batch bank requires --batches')
        if 'import' in settings and settings['import']!=signature:
            raise ValueError('Import settings changed; choose new bank')
        settings['import']=signature
        return
    shared={k:v for k,v in signature.items() if k!='input_sha256'}
    previous=settings.get('import_settings')
    if 'import' in settings:
        raise ValueError('Use a new bank for batch imports; legacy bank remains pinned')
    if previous is not None and previous!=shared: raise ValueError('Batch certification settings changed')
    imports=settings.setdefault('imports',{})
    name=str(input_path.resolve())
    if name in imports and imports[name]!=signature['input_sha256']: raise ValueError('Completed input batch changed')
    imports[name]=signature['input_sha256']; settings['import_settings']=shared


def certify_locked(a):
    import curriculum.legacy.run_curriculum_v5 as v
    import curriculum.run_curriculum_v6 as v6
    from tetris_ai.model import load_multiplayer_weights
    v6.seed_all(a); teacher=load_multiplayer_weights(a.teacher,a.device).eval().requires_grad_(False)
    fork_bank(a.base,a.bank,a.external_only)
    cfg=v6.read_json(a.bank/'collection_config.json')
    if [teacher.observation_version,teacher.recovery_weight]!=cfg['semantics'] or v6.digest(a.teacher)!=cfg['teacher']['sha256']: raise ValueError('Teacher differs from original bank')
    ext=a.bank/'external_config.json'; settings=v6.read_json(ext)
    signature=dict(input_sha256=v6.digest(a.input),seed=a.seed,depth=a.depth,beam=a.beam,width=a.width,teacher=v6.digest(a.teacher),device=a.device,backend=a.backend)
    if getattr(a,'exclude_bank',[]) or getattr(a,'exclude_mirrors',False):
        signature['exclusions']={str(p.resolve()):v6.Bank(p,cache=1).signature() for p in getattr(a,'exclude_bank',[])}
        signature['exclude_mirrors']=getattr(a,'exclude_mirrors',False)
    pin_import(settings,signature,a.input,getattr(a,'batches',False)); v6.atomic_json(ext,settings)
    from tetris_ai.collection_io import next_shard_index
    meta=v6.manifests(a.bank); seen={k for m in meta for k in m['keys']}; done={m.get('external_id') for m in meta}; seen_external={m.get('external_geometry') for m in meta}; idx=next_shard_index(a.bank/'train')
    counts=Counter(); accepted=sum(m['positive'] for m in meta if 'external_id' in m)
    bank=v6.Bank(a.bank); heldout_boards=set()
    for split in ('validation','test'):
        for ref in bank.refs[split]+bank.controls[split]:
            b=bank.get(ref)['env'].player
            heldout_boards.add(tuple(tuple(int(bool(x)) for x in row) for row in b.board[b.hidden_rows:]))
    del bank
    # Independent external evaluation only: exclude previously trained geometry.
    for other_path in getattr(a,'exclude_bank',[]):
        other=v6.Bank(other_path,cache=1)
        for split in ('train','validation','test'):
            for ref in other.refs[split]+other.controls[split]:
                b=other.get(ref)['env'].player
                heldout_boards.add(tuple(tuple(int(bool(x)) for x in row) for row in b.board[b.hidden_rows:]))
        del other
    if getattr(a,'exclude_mirrors',False):
        heldout_boards.update(tuple(tuple(reversed(row)) for row in board) for board in list(heldout_boards))
    print('IMPORT_START',accepted,'protected_eval_boards',len(heldout_boards),flush=True)
    import time
    started=time.monotonic(); processed=0
    progress=a.bank/('import_'+signature['input_sha256']+'.json')
    cursor=v6.read_json(progress).get('processed',0) if progress.exists() else 0
    for number,r in enumerate(records(a.input),1):
        if accepted>=a.count: break
        if number<=cursor: continue
        if processed and processed%10==0:
            v6.atomic_json(progress,dict(processed=number-1,accepted=accepted,counts=dict(counts)))
            print('IMPORT_PROGRESS',number-1,'accepted',accepted,'seconds',round(time.monotonic()-started,1),dict(counts),flush=True)
        processed+=1
        rid=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        if rid in done: continue
        try: ext_key=record_key(r)
        except (ValueError,TypeError,KeyError): counts['invalid']+=1; continue
        if ext_key in seen_external: counts['duplicate_external']+=1; continue
        if tuple(map(tuple,board_grid(r['board']))) in heldout_boards: counts['heldout_geometry']+=1; continue
        seed=int(rid[:12],16)^a.seed; root=make_root(r,teacher,seed)
        if root is None: counts['spawn']+=1; continue
        key=v6.geometry_key(root)
        if key in seen: counts['duplicate']+=1; continue
        known=len(''.join(r['stream'])); depth=min(a.depth,known-1) # reserve one for empty-hold consumption
        if depth<2 and not r.get('no_hold'): counts['short_queue']+=1; continue
        if r.get('moves'):
            limit=min(a.depth,known) if r.get('no_hold') else depth
            paths=follow(root,r['moves'],known,teacher,a.device,r.get('no_hold',False)) if len(r['moves'])<=limit else []
            reason='demonstrated' if paths else 'demo_rejected'
        else:
            paths,reason=v.search(root,teacher,a.device,depth,a.beam,a.width,random.Random(seed))
        counts[reason]+=1
        if not paths:
            if sum(counts.values())%100==0: print('IMPORT',accepted,dict(counts),flush=True)
            continue
        d=len(paths[0]); _,ref,_=v.greedy(root,teacher,a.device,d)
        row=dict(env=root,reference=ref,nodes=v.replay_nodes(root,paths),depth=d,paths=paths,key=key,external_source=r.get('source','unknown'),external_family=r.get('family',r.get('id')),external_id=rid,external_known_stream=r['stream'],external_hold=r.get('hold'),external_synthetic_context=True,external_record=r)
        p=a.bank/'train'/f'game_{idx:07d}.pt'; v6.atomic_torch(p,dict(rows=[row],controls=[]))
        v6.atomic_json(p.with_suffix('.json'),dict(split='train',index=idx,seed=seed,positive=1,controls=0,keys=[key],probes=1,reasons={reason:1},file=str(p.relative_to(a.bank)),sha256=v6.digest(p),external_id=rid,external_source=row['external_source'],external_family=row['external_family'],external_geometry=ext_key))
        seen.add(key); done.add(rid); seen_external.add(ext_key); idx+=1; accepted+=1
        if accepted%25==0: print('IMPORT',accepted,dict(counts),flush=True)
    if processed:
        # If the target stopped iteration, the next record has not been processed.
        v6.atomic_json(progress,dict(processed=cursor+processed,accepted=accepted,counts=dict(counts)))
    print('IMPORT_DONE',accepted,dict(counts),flush=True)
    if accepted<a.count: print('IMPORT_SHORTFALL',a.count-accepted,flush=True)


def status(a):
    import curriculum.run_curriculum_v6 as v6
    totals=Counter(); sources=Counter()
    for m in v6.manifests(a.bank):
        totals[m['split']]+=m['positive']; sources[m.get('external_source','original')]+=m['positive'] if m['split']=='train' else 0
    print('STATUS',json.dumps(dict(puzzles=dict(totals),training_sources=dict(sources)),sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    def io(name):
        q=sub.add_parser(name); q.add_argument('--input',type=Path,required=True); q.add_argument('--output',type=Path,required=True); return q
    io('curated'); io('extract'); m=io('mine'); m.add_argument('--depth',type=int,default=4)
    g=sub.add_parser('generate'); g.add_argument('--site',type=Path,required=True); g.add_argument('--output',type=Path,required=True); g.add_argument('--count',type=int,default=1000); g.add_argument('--attempts',type=int,default=5000); g.add_argument('--pieces',type=int,default=5); g.add_argument('--seed',type=int,default=42300)
    g.add_argument('--demonstrations',action='store_true',help='Export backwards board transitions with an explicitly synthetic solution-order queue')
    st=sub.add_parser('status'); st.add_argument('--bank',type=Path,required=True)
    c=sub.add_parser('certify'); c.add_argument('--external-only',action='store_true'); c.add_argument('--base',type=Path,required=True); c.add_argument('--bank',type=Path,required=True); c.add_argument('--input',type=Path,required=True); c.add_argument('--teacher',type=Path,default=Path('best_models/s1_round_20000/model.pth')); c.add_argument('--count',type=int,default=1000); c.add_argument('--depth',type=int,default=4); c.add_argument('--beam',type=int,default=4); c.add_argument('--width',type=int,default=8); c.add_argument('--seed',type=int,default=42300); c.add_argument('--threads',type=int,default=4); c.add_argument('--backend',choices=['native','auto','python'],default='native'); c.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    c.add_argument('--batches',action='store_true',help='Accept multiple immutable input files in a new bank with identical certification settings')
    c.add_argument('--exclude-bank',type=Path,nargs='*',default=[],help='Exclude every puzzle/control board from these immutable banks')
    c.add_argument('--exclude-mirrors',action='store_true',help='Also exclude horizontal reflections of protected boards')
    a=p.parse_args()
    for key in ('count','attempts','depth','beam','width','threads'):
        if hasattr(a,key) and getattr(a,key)<=0: p.error(key+' must be positive')
    if a.cmd=='generate' and not 3<=a.pieces<=7: p.error('pieces must be 3–7')
    if hasattr(a,'output'): a.output.parent.mkdir(parents=True,exist_ok=True)
    globals()[a.cmd](a)

if __name__=='__main__': main()
