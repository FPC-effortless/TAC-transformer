"""Actual TAC-WSUA versus native TAC full attention. Full-width torch reference; no fused kernel claim."""
import argparse,hashlib,json,math,mmap,pathlib,sys,random,time,signal
from array import array
import dataclasses
import torch
import torch.nn.functional as F
from torch import nn
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
from tac_transformer import TACConfig,TACTransformerLM
from tape_contract import tape_admit,tape_dir,make_batch,cursor_valid,durable,sha,need,stamp,BUDGET,TAPE_SHA,TOKENIZER_SHA
from neural_capture import inspect_forward
PARAMS={'wsua':21818592,'attention':21526400}
SEED=9301
STOP=False
def on_signal(*args):
 global STOP
 STOP=True
def config(arm,context):
 return TACConfig(vocab_size=6400,d_model=384,n_heads=12,n_kv_heads=12,n_layers=8,n_programs=16,max_seq_len=context,position_type='rope',sequence_mixer_type=arm,dropout=0.0)
def build(arm,context,device):
 torch.manual_seed(SEED)
 m=TACTransformerLM(config(arm,context)).to(device)
 need(sum(p.numel() for p in m.parameters())==PARAMS[arm],'parameter count mismatch')
 return m
def optimizer(m):
 return torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
def predict(m,x,carry=None):
 return m(x,identity_states=carry,collect_auxiliary=False,collect_metrics=False)
def step(m,opt,x,y,n,collect_gradients=True,micro_batch=None):
 opt.zero_grad(set_to_none=True);loss_sum=0.
 micro_batch=micro_batch or len(x)
 for b,t in zip(x.split(micro_batch),y.split(micro_batch)):
  z=predict(m,b).logits
  loss=F.cross_entropy(z.flatten(0,1),t.flatten(),ignore_index=-100,reduction='sum')/n
  need(bool(loss.isfinite()),'nonfinite loss');loss.backward();loss_sum+=float(loss.detach())
 grads={}
 for name,p in m.named_parameters():
  if collect_gradients and 'state_mixer.' in name and p.grad is not None: grads[name]=float(p.grad.detach().abs().sum())
 gn=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
 opt.step();return loss_sum,float(gn),grads
def hashes():
 paths=[*sorted((HERE.parent.parent/'tac_transformer').rglob('*.py')), HERE/'runner.py',HERE/'tape_contract.py',HERE/'neural_capture.py']
 return {str(p.relative_to(HERE.parent.parent)):sha(p) for p in paths if '__pycache__' not in str(p)}
def equal(x,y):
 if torch.is_tensor(x):return isinstance(y,torch.Tensor) and torch.equal(x,y)
 if type(x)!=type(y):return False
 if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
 if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
 return x==y
def state_size(v):
 seen=set();n=0
 def walk(z):
  nonlocal n
  if torch.is_tensor(z):
   s=z.untyped_storage();k=(str(z.device),s.data_ptr())
   if k not in seen:seen.add(k);n+=s.nbytes()
  elif dataclasses.is_dataclass(z):
   for f in dataclasses.fields(z):walk(getattr(z,f.name))
  elif isinstance(z,(list,tuple)): 
   for a in z:walk(a)
  elif isinstance(z,dict):
   for a in z.values():walk(a)
 walk(v);return n
def sync(dev):
 if dev.type=='cuda':torch.cuda.synchronize(dev)
def wiki_batch(path,tokenizer,nrows,ctx):
 from tokenizers import Tokenizer
 import pyarrow.parquet as pq
 need(sha(tokenizer)==TOKENIZER_SHA,'tokenizer mismatch')
 enc=Tokenizer.from_file(str(tokenizer));rows=[]
 for t in pq.ParquetFile(path).iter_batches(batch_size=128):
  for line in t.column(0).to_pylist():
   if not line or line.strip().startswith('='):continue
   ids=enc.encode(line,add_special_tokens=False).ids
   if len(ids)>ctx and min(ids)>=3 and max(ids)<6400:rows.append(ids[:ctx+1])
   if len(rows)==nrows:return torch.tensor(rows)
 raise ValueError('not enough real text rows')
def real_batches(a,dev):
 if a.wiki:
  need(a.tokenizer is not None,'wiki qualification requires pinned tokenizer')
  z=wiki_batch(a.wiki,a.tokenizer,a.batch*3,a.context)
  return [(b[:,:-1].to(dev),b[:,1:].to(dev),b.shape[0]*a.context) for b in z.split(a.batch)],{'source':'WikiText train parquet, independent from heldout','sha256':sha(a.wiki),'tokenizer_sha256':TOKENIZER_SHA}
 path=tape_dir(a.tape,a.out);o=tape_admit(path)
 rows=[];j=pos=done=0
 with (path/'train.u16le').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
  for _ in range(3):
   x,y,l,(j,pos,done)=make_batch(mm,o,j,pos,done,a.context,a.batch)
   rows.append((torch.tensor(x,device=dev),torch.tensor(y,device=dev),sum(l)))
 return rows,{'source':'exact FineWeb-Edu train tape','sha256':TAPE_SHA,'tokenizer_sha256':TOKENIZER_SHA}
def gate(a,dev):
 rows,binding=real_batches(a,dev)
 m=build(a.arm,a.context,dev);op=optimizer(m);m.train()
 x,y,n=rows[0];sync(dev);st=time.monotonic()
 first=step(m,op,x,y,n,micro_batch=a.micro_batch);sync(dev);duration=time.monotonic()-st
 cp=a.out/'gate-checkpoint.pt';durable({'model':m.state_dict(),'opt':op.state_dict(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(dev) if dev.type=='cuda' else None},cp,pt=True)
 x,y,n=rows[1];sync(dev);st=time.monotonic();second=step(m,op,x,y,n,micro_batch=a.micro_batch);sync(dev);duration+=time.monotonic()-st
 # Compare independently restored state, actual Adam moments, and next logits.
 x2,y2,n2=rows[2];m.eval()
 with torch.no_grad():prior=predict(m,x2).logits.cpu()
 r=build(a.arm,a.context,dev);o=optimizer(r);s=torch.load(cp,map_location='cpu',weights_only=True);r.load_state_dict(s['model'],strict=True);o.load_state_dict(s['opt']);torch.set_rng_state(s['rng'])
 if dev.type=='cuda':torch.cuda.set_rng_state(s['cuda_rng'],dev)
 r.train();replayed=step(r,o,x,y,n,micro_batch=a.micro_batch)
 replay_equal=equal(m.state_dict(),r.state_dict()) and equal(op.state_dict(),o.state_dict())
 r.eval()
 with torch.no_grad():
  after=predict(r,x2);z=after.logits.cpu();cap=inspect_forward(r,lambda:predict(r,x2[:1]),module_names=['final_norm'],max_values=1_000_000)
  sham=torch.equal(cap['result'].logits,predict(r,x2[:1]).logits)
  split=max(1,x2.shape[1]//2);changed=x2.clone();changed[:,split:]=x2[:,split:].roll(1,-1)
  caus=float((predict(r,changed).logits[:,:split]-after.logits[:,:split]).abs().max())
  stream=None;carry_bytes=state_size(after.identity_states)
  if a.arm=='wsua':
   left=predict(r,x2[:,:split]);right=predict(r,x2[:,split:],left.identity_states)
   stream=float((torch.cat([left.logits,right.logits],1)-after.logits).abs().max())
   need(stream<1e-4,'WSUA chunk parity')
  need(torch.equal(prior,z) and replay_equal and replayed[:2]==second[:2],'optimizer restart mismatch')
  need(sham and caus<1e-5,'capture/causality gate failed')
 if a.arm=='wsua':
  for i in range(8):
   for k in ('query_write_proj.weight','erase_proj.weight','value_proj.weight','retention_logits','gate_proj.weight','relation_proj.weight'):
    need(first[2].get(f'blocks.{i}.state_mixer.{k}',0)>0,'missing native gradient '+k)
 result=dict(schema='WSUA-native-gate-v1',arm=a.arm,parameters=PARAMS[a.arm],source=binding,code=hashes(),context=a.context,batch=a.batch,micro_batch=a.micro_batch,torch=str(torch.__version__),device=str(dev),gpu=torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,passed=True,optimizer_restart_exact=replay_equal,logit_restart_exact=torch.equal(prior,z),veritas_capture_sham_exact=sham,causal_max_error=caus,stream_max_error=stream,state_bytes=carry_bytes,first_loss=first[0],second_loss=second[0],grad_norms=[first[1],second[1]],native_gradients=first[2],scored_targets=rows[0][2]+rows[1][2],scored_tok_s=(rows[0][2]+rows[1][2])/duration,peak_gpu_bytes=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None)
 durable(result,a.out/'gate.json');cp.unlink();stamp('gate_passed',**result)
def train(a,dev):
 need(dev.type=='cuda' and a.tape and not a.wiki,'full campaign requires actual exact CUDA tape')
 g=json.loads(a.gate.read_text());need(g['passed'] and g['arm']==a.arm and g['code']==hashes() and g['source']['sha256']==TAPE_SHA and g['gpu']==torch.cuda.get_device_name(dev) and g['torch']==str(torch.__version__) and g['batch']==a.batch and g['context']==a.context and g['micro_batch']==a.micro_batch,'exact native GPU gate required')
 need(a.context==256 and a.batch==16,'matched 425M campaign uses batch16/context256')
 path=tape_dir(a.tape,a.out);o=tape_admit(path);m=build(a.arm,a.context,dev);op=optimizer(m)
 bind=dict(arm=a.arm,params=PARAMS[a.arm],seed=SEED,context=a.context,batch=a.batch,micro_batch=a.micro_batch,tape=TAPE_SHA,tokenizer=TOKENIZER_SHA,code=hashes(),gate_sha256=sha(a.gate),device=torch.cuda.get_device_name(dev),torch=str(torch.__version__),precision='native FP32')
 j=pos=done=updates=0;nll_sum=0.;cp=a.out/'training.pt';need(cp.exists()==a.resume,'resume mismatch')
 if a.resume:
  s=torch.load(cp,map_location='cpu',weights_only=True);need(s['binding']==bind,'checkpoint binding mismatch');j,pos=s['cursor'];done=s['targets'];updates=s['updates'];nll_sum=s['nll_sum'];need(cursor_valid(o,j,pos,done),'cursor mismatch');m.load_state_dict(s['model'],strict=True);op.load_state_dict(s['optimizer']);torch.set_rng_state(s['rng']);torch.cuda.set_rng_state(s['cuda_rng'],dev)
 start=time.monotonic();initial=done;last=done
 def save(reason):
  durable(dict(binding=bind,model=m.state_dict(),optimizer=op.state_dict(),cursor=[j,pos],targets=done,updates=updates,nll_sum=nll_sum,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(dev)),cp,pt=True)
  r=dict(binding=bind,targets=done,updates=updates,sha256=sha(cp),bytes=cp.stat().st_size,reason=reason,nll=nll_sum/max(1,done),seconds=time.monotonic()-start);durable(r,a.out/'latest.json');stamp('checkpoint',**r)
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,on_signal)
 with (path/'train.u16le').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
  while done<min(BUDGET,a.until_targets) and time.monotonic()-start<a.seconds and not STOP:
   x,y,l,new=make_batch(mm,o,j,pos,done,a.context,a.batch);n=sum(l);need(n==new[2]-done and cursor_valid(o,*new),'cursor mismatch');loss,gn,_=step(m,op,torch.tensor(x,device=dev),torch.tensor(y,device=dev),n,collect_gradients=False,micro_batch=a.micro_batch);sync(dev);j,pos,done=new;updates+=1;nll_sum+=loss*n
   if updates%20==0:stamp('progress',targets=done,updates=updates,loss=loss,tok_s=(done-initial)/(time.monotonic()-start))
   if done-last>=a.save_every:save('periodic');last=done
 save('budget_reached' if done==BUDGET else 'segment_end')
def evaluate(a,dev):
 need(a.tape and a.checkpoint,'evaluation requires exact heldout tape and candidate checkpoint')
 path=tape_dir(a.tape,a.out);tape_admit(path);s=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 bind=s['binding'];need(bind['arm']==a.arm and bind['params']==PARAMS[a.arm] and bind['tape']==TAPE_SHA and bind['code']==hashes(),'candidate binding mismatch')
 m=build(a.arm,bind['context'],dev);m.load_state_dict(s['model'],strict=True);m.eval()
 o=array('Q');o.frombytes((path/'validation.offsets.u64le').read_bytes())
 n=hit=0;nl=0.;docs=[];t=time.monotonic();j=pos=done=0
 with (path/'validation.u16le').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm,torch.no_grad():
  while done<1_000_000:
   x,y,l,new=make_batch(mm,o,j,pos,done,bind['context'],a.batch,budget=1_000_000)
   yy=torch.tensor(y,device=dev);z=predict(m,torch.tensor(x,device=dev)).logits
   n+=sum(l);nl+=float(F.cross_entropy(z.flatten(0,1),yy.flatten(),ignore_index=-100,reduction='sum'));hit+=int(((z.argmax(-1)==yy)&(yy!=-100)).sum());j,pos,done=new
  # Same real recent tokens with distinct older source; select eligible documents deterministically.
  ids=[i for i in range(len(o)-1) if o[i+1]-o[i]>=257][:64]
  need(len(ids)==64,'insufficient heldout long documents')
  differences=[];sham=True
  for i,k in zip(ids[:32],ids[32:]):
   def take(doc):
    z=array('H');z.frombytes(mm[2*o[doc]:2*(o[doc]+257)]);return torch.tensor(list(z),device=dev).unsqueeze(0)
   real=take(i);wrong=take(k);mixed=torch.cat([wrong[:,:192],real[:,192:]],1); x=real[:,:256];y=real[:,1:]
   a1=predict(m,x).logits; a2=predict(m,mixed[:,:256]).logits
   l1=F.cross_entropy(a1[:,192:].flatten(0,1),y[:,192:].flatten());l2=F.cross_entropy(a2[:,192:].flatten(0,1),y[:,192:].flatten());differences.append(float(l2-l1))
   cap=inspect_forward(m,lambda:predict(m,x),module_names=['final_norm'],max_values=1_000_000);sham=sham and torch.equal(cap['result'].logits,a1)
  need(sham,'Veritas capture changed logits')
 rec=dict(arm=a.arm,checkpoint_sha256=sha(a.checkpoint),trained_targets=s['targets'],validation_targets=n,nll=nl/n,perplexity=math.exp(nl/n),top1=hit/n,correct_history_advantage=sum(differences)/len(differences),history_documents=len(differences),history_scope='first192 replaced, last64 fixed; relative prediction NLL, not exact long recall',veritas_sham_exact=sham,seconds=time.monotonic()-t);durable(rec,a.out/'evaluation.json');stamp('evaluation',**rec)

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=PARAMS,required=True);p.add_argument('--device',default='cpu');p.add_argument('--tape',type=pathlib.Path);p.add_argument('--wiki',type=pathlib.Path);p.add_argument('--tokenizer',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--context',type=int,default=256);p.add_argument('--batch',type=int,default=16);p.add_argument('--micro-batch',type=int);p.add_argument('--threads',type=int,default=2);p.add_argument('--gate',type=pathlib.Path);p.add_argument('--checkpoint',type=pathlib.Path);p.add_argument('--seconds',type=float,default=3300);p.add_argument('--until-targets',type=int,default=BUDGET);p.add_argument('--save-every',type=int,default=1_000_000);p.add_argument('--resume',action='store_true');a=p.parse_args()
 a.micro_batch=a.micro_batch or a.batch;need(0<a.micro_batch<=a.batch,'invalid microbatch');need(bool(a.wiki)^bool(a.tape),'supply exactly one data source');need(0<a.until_targets<=BUDGET and a.seconds>0 and a.save_every>0,'invalid controls');a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 dev=torch.device(a.device)
 if dev.type=='cuda':torch.cuda.set_device(dev)
 if a.checkpoint:evaluate(a,dev)
 elif a.gate:train(a,dev)
 else:gate(a,dev)
if __name__=='__main__':main()
