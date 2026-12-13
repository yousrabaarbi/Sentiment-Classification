import argparse, collections, html, json, random, re, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from gensim.models import Word2Vec

ROOT=Path(__file__).resolve().parent
class Classifier(nn.Module):
    def __init__(self,kind,weights,hidden,dropout,length):
        super().__init__(); self.kind=kind
        self.embedding=nn.Embedding.from_pretrained(weights,freeze=False,padding_idx=0)
        self.drop=nn.Dropout(dropout); dim=weights.shape[1]
        if kind=='cnn':
            self.convs=nn.ModuleList(nn.Conv1d(dim,hidden,k,padding=k//2) for k in (3,5,7)); self.out=nn.Linear(hidden*3,1)
        elif kind=='gru':
            self.gru=nn.GRU(dim,hidden,batch_first=True,bidirectional=True); self.out=nn.Linear(hidden*4,1)
        else:
            self.proj=nn.Linear(dim,hidden); self.pos=nn.Embedding(length,hidden)
            layer=nn.TransformerEncoderLayer(hidden,4,hidden*2,dropout,batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False); self.norm=nn.LayerNorm(hidden); self.out=nn.Linear(hidden,1)
    def forward(self,x):
        mask=x.ne(0); e=self.drop(self.embedding(x))
        if self.kind=='cnn':
            h=torch.cat([torch.relu(c(e.transpose(1,2))).masked_fill(~mask.unsqueeze(1),-1e4).amax(2) for c in self.convs],1)
        elif self.kind=='gru':
            packed=nn.utils.rnn.pack_padded_sequence(e,mask.sum(1).clamp(min=1).cpu(),batch_first=True,enforce_sorted=False)
            h,_=self.gru(packed); h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=x.shape[1]); m=mask.unsqueeze(-1)
            h=torch.cat([(h*m).sum(1)/m.sum(1).clamp(min=1),h.masked_fill(~m,-1e4).amax(1)],1)
        else:
            h=self.proj(e)+self.pos(torch.arange(x.shape[1],device=x.device))[None]; h=self.norm(self.encoder(h,src_key_padding_mask=~mask)); h=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        return self.out(self.drop(h)).squeeze(1)

def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def tokenize(s):
    return re.findall(r"[a-z]+(?:'[a-z]+)?",re.sub(r'<[^>]+>',' ',html.unescape(s).lower())) or ['<unk>']
def load(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            with z.open(next(n for n in z.namelist() if n.lower().endswith('.csv'))) as f: df=pd.read_csv(f)
    else: df=pd.read_csv(path)
    df=df.dropna(subset=['review','sentiment']).copy(); df['tokens']=df.review.map(tokenize); df['normalized']=df.tokens.map(' '.join)
    bad=df.groupby('normalized').sentiment.nunique(); df=df[~df.normalized.isin(bad[bad>1].index)].drop_duplicates('normalized').reset_index(drop=True)
    df['label']=df.sentiment.map({'negative':0,'positive':1}); assert df.label.notna().all(); return df

def prepare(a):
    df=load(a.data); tr,rest=train_test_split(df,test_size=.2,stratify=df.label,random_state=a.seed); va,te=train_test_split(rest,test_size=.5,stratify=rest.label,random_state=a.seed)
    if a.quick:
        tr,va,te=[train_test_split(p,train_size=n,stratify=p.label,random_state=a.seed)[0] for p,n in zip((tr,va,te),(6000,1200,2000))]
    words=tr.tokens.tolist(); vocab={'<pad>':0,'<unk>':1}
    for w,c in collections.Counter(w for seq in words for w in seq).most_common(a.vocab_size-2):
        if c>=2 and w not in vocab: vocab[w]=len(vocab)
    if a.embeddings=='local-word2vec': vectors=Word2Vec(words,vector_size=48 if a.quick else 100,window=5,min_count=2,workers=1,epochs=5,seed=a.seed).wv
    elif a.embeddings=='file':
        from gensim.models import KeyedVectors
        vectors=KeyedVectors.load_word2vec_format(a.embedding_file,binary=a.embedding_binary)
    else:
        import gensim.downloader as api
        vectors=api.load(a.embeddings)
    weights=np.random.default_rng(a.seed).normal(0,.05,(len(vocab),vectors.vector_size)).astype('float32'); weights[0]=0; covered=0
    for w,i in vocab.items():
        if i>1 and w in vectors: weights[i]=vectors[w]; covered+=1
    def encode(p):
        x=np.zeros((len(p),a.length),np.int64)
        for i,seq in enumerate(p.tokens):
            if len(seq)>a.length: k=a.length//2; seq=seq[:k]+seq[-(a.length-k):]
            ids=[vocab.get(w,1) for w in seq]; x[i,:len(ids)]=ids
        return TensorDataset(torch.from_numpy(x),torch.tensor(p.label.to_numpy(),dtype=torch.float32))
    meta={'cleaned_rows':len(df),'split_sizes':dict(zip(('train','validation','test'),map(len,(tr,va,te)))),'positive_counts':dict(zip(('train','validation','test'),[int(p.label.sum()) for p in (tr,va,te)])),'seed':a.seed,'max_length':a.length,'vocab_size':len(vocab),'embedding_source':a.embeddings,'embedding_dimension':vectors.vector_size,'embedding_coverage':covered/max(1,len(vocab)-2),'quick':a.quick,'device':str(a.device),'epochs_per_trial':a.epochs,'batch_size':a.batch}
    return [encode(p) for p in (tr,va,te)],torch.from_numpy(weights),vocab,meta

def evaluate(model,loader,device):
    model.eval(); truth=[]; scores=[]; loss=0; n=0
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device); z=model(x); loss+=nn.functional.binary_cross_entropy_with_logits(z,y,reduction='sum').item(); n+=len(y); truth.extend(y.cpu().tolist()); scores.extend(z.sigmoid().cpu().tolist())
    pred=np.asarray(scores)>=.5; p,r,f,_=precision_recall_fscore_support(truth,pred,average='binary',zero_division=0)
    return dict(loss=loss/n,accuracy=accuracy_score(truth,pred),precision=p,recall=r,f1=f,roc_auc=roc_auc_score(truth,scores),confusion_matrix=confusion_matrix(truth,pred,labels=[0,1]).tolist())

def run(kind,data,weights,vocab,meta,a):
    tr,va,te=data; val=DataLoader(va,batch_size=a.batch*2); test=DataLoader(te,batch_size=a.batch*2)
    configs=[dict(name='baseline',hidden=24 if a.quick else 64,dropout=.1,lr=.002,weight_decay=0.,clip=None,scheduler=False),dict(name='regularized',hidden=32 if a.quick else 96,dropout=.3,lr=.003,weight_decay=.001,clip=1.,scheduler=True)]
    trials=[]; best=None
    for c in configs:
        seed(a.seed); loader=DataLoader(tr,batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed)); model=Classifier(kind,weights.clone(),c['hidden'],c['dropout'],a.length).to(a.device)
        opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay']); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs) if c['scheduler'] else None
        hist=[]; trial_best=-1; stale=0; start=time.monotonic()
        for epoch in range(1,a.epochs+1):
            model.train(); loss=0; n=0
            for x,y in loader:
                x,y=x.to(a.device),y.to(a.device); opt.zero_grad(set_to_none=True); l=nn.functional.binary_cross_entropy_with_logits(model(x),y); l.backward()
                if c['clip'] is not None: nn.utils.clip_grad_norm_(model.parameters(),c['clip'])
                opt.step(); loss+=l.item()*len(y); n+=len(y)
            m=evaluate(model,val,a.device); hist.append(dict(epoch=epoch,train_loss=loss/n,lr=opt.param_groups[0]['lr'],validation=m)); print(kind,c['name'],epoch,m['f1'],m['accuracy'],flush=True)
            if sched: sched.step()
            if m['f1']>trial_best: trial_best=m['f1']; best_epoch=epoch; stale=0
            else: stale+=1
            if best is None or m['f1']>best['f1']:
                best=m; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; selected={**c,'epoch':epoch}
            if stale>=3: break
        trials.append(dict(config=c,best_epoch=best_epoch,best_validation_f1=trial_best,seconds=time.monotonic()-start,history=hist))
    model=Classifier(kind,weights.clone(),selected['hidden'],selected['dropout'],a.length).to(a.device); model.load_state_dict(state)
    result=dict(model=kind,experiment=meta,selection_metric='validation F1 (positive class)',selected_config=selected,validation=best,test=evaluate(model,test,a.device),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),trials=trials)
    folder=a.output/kind; folder.mkdir(parents=True,exist_ok=True); (folder/'results.json').write_text(json.dumps(result,indent=2)+'\n'); torch.save(dict(model=kind,state_dict=state,config=selected,vocab=vocab,max_length=a.length),folder/'checkpoint.pt'); print(kind,'TEST',result['test'],flush=True)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True,type=Path); p.add_argument('--quick',action='store_true'); p.add_argument('--models',nargs='+',choices=['cnn','gru','transformer'],default=['cnn','gru','transformer']); p.add_argument('--embeddings',default='local-word2vec'); p.add_argument('--embedding-file'); p.add_argument('--embedding-binary',action='store_true'); p.add_argument('--length',type=int); p.add_argument('--vocab-size',type=int); p.add_argument('--epochs',type=int); p.add_argument('--batch',type=int); p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=4); p.add_argument('--device',default='auto'); p.add_argument('--output',type=Path,default=ROOT/'models'); a=p.parse_args()
    a.length=a.length or (64 if a.quick else 200); a.vocab_size=a.vocab_size or (10000 if a.quick else 30000); a.epochs=a.epochs or (3 if a.quick else 10); a.batch=a.batch or (128 if a.quick else 64); a.device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    torch.set_num_threads(a.threads); seed(a.seed); data,w,v,meta=prepare(a); print(json.dumps(meta),flush=True); rows=[]
    for kind in a.models:
        r=run(kind,data,w,v,meta,a); rows.append({'model':kind,'selected_trial':r['selected_config']['name'],'validation_f1':r['validation']['f1'],**{k:v for k,v in r['test'].items() if k!='confusion_matrix'}})
    pd.DataFrame(rows).to_csv(a.output/'comparison.csv',index=False)
if __name__=='__main__': main()
