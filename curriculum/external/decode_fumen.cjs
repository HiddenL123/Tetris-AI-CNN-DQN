// Read JSONL containing {id, fumen, stream?, hold?, family?}; emit normalized puzzle JSONL.
// A missing queue is constructed from the demonstrated lock order, NOT a human preview.
const fs = require('fs');
const crypto = require('crypto');
const { decoder } = require('tetris-fumen');
const [input, output, option] = process.argv.slice(2);
if(option && option!=='--static') throw Error('Unknown option');
if (!input || !output) throw Error('Usage: node decode_fumen.cjs input.jsonl output.jsonl');
const fd = fs.openSync(output, 'wx');
let count=0, rejected=0;
function board(field) {
  for(let y=20;y<23;y++) for(let x=0;x<10;x++) if(field.at(x,y)!=='_') throw Error('Occupied hidden rows');
  return Array.from({length:20},(_,i)=>Array.from({length:10},(_,x)=>field.at(x,19-i)==='_'?'0':'1').join(''));
}
try {
  for(const line of fs.readFileSync(input,'utf8').split(/\r?\n/).filter(x=>x.trim())) {
    try {
      const r=JSON.parse(line); const pages=decoder.decode(r.fumen);
      const moves=[];
      for(const page of pages) {
        if(page.flags.rise || page.flags.mirror) throw Error('Field transformation not supported');
        if(!page.operation) continue;
        if(!page.flags.lock) throw Error('Nonlocking operation');
        const cells=page.mino().positions().map(({x,y})=>[x,19-y]);
        if(cells.some(([x,y])=>x<0||x>9||y<0||y>19)) throw Error('Outside visible field');
        moves.push({piece:page.operation.type,cells,before:board(page.field)});
      }
      if (!moves.length && option==='--static' && pages.length) {
        // Static diagrams do not have a demonstrated solution or an authentic queue.
        // A deterministic synthetic 7-piece permutation is used for bounded search only.
        let seed=crypto.createHash('sha256').update(r.fumen).digest().readUInt32LE();
        const q=[...'ITLJZSO'];
        for(let i=q.length-1;i>0;i--) { seed=(Math.imul(seed,1664525)+1013904223)>>>0; const j=seed%(i+1); [q[i],q[j]]=[q[j],q[i]]; }
        const t=q.indexOf('T'); q.splice(t,1); q.splice(2+seed%3,0,'T');
        fs.writeSync(fd,JSON.stringify({id:r.id||`static:${count}`,family:r.family||r.id||r.fumen,source:'fumen_static_synthetic_queue',source_url:r.source,source_fumen:r.fumen,queue_origin:r.stream?'provided':'synthetic',board:board(pages[0].field),stream:r.stream||q.join(''),hold:r.hold||null})+'\n'); count++;
      }
      // One candidate for each 2–4-lock window ending with a T. Engine verifies actual TSD.
      for(let end=1;end<moves.length;end++) {
        if(moves[end].piece!=='T') continue;
        // An explicit queue applies to the first operation only. Do not invent its shifted hold state.
        for(let depth=2;depth<=Math.min(4,end+1);depth++) {
          const start=end-depth+1;
          if(r.stream && start!==0) continue;
          const seq=moves.slice(start,end+1);
          // Synthetic queue includes one extra known piece only if explicitly supplied; otherwise
          // leave the exact lock sequence and use the no-hold-specific import allowance.
          const stream=r.stream || seq.map(x=>x.piece).join('');
          fs.writeSync(fd,JSON.stringify({id:`${r.id||count}:${start}:${end}`,family:r.family||r.id||r.fumen,source:r.stream?'fumen_known_queue':'fumen_synthetic_queue',source_url:r.source,source_fumen:r.fumen,queue_origin:r.stream?'provided':'synthetic',board:seq[0].before,stream,hold:r.stream?(r.hold||null):null,moves:seq,no_hold:!r.stream})+'\n');count++;
        }
      }
    } catch(e) { rejected++; console.error('REJECT',e.message); }
  }
} finally { fs.closeSync(fd); }
console.log('FUMEN_WINDOWS',count,'REJECTED',rejected);
