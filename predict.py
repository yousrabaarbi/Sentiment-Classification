import argparse
import torch
from train import Classifier, tokenize

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('review'); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    vocab=ck['vocab']; length=ck['max_length']; config=ck['config']; state=ck['state_dict']
    model=Classifier(ck['model'],torch.zeros_like(state['embedding.weight']),config['hidden'],config['dropout'],length)
    model.load_state_dict(state); model.eval()
    words=tokenize(a.review)
    if len(words)>length:
        k=length//2; words=words[:k]+words[-(length-k):]
    ids=[vocab.get(w,1) for w in words]; ids += [0]*(length-len(ids))
    with torch.no_grad(): prob=model(torch.tensor([ids])).sigmoid().item()
    print(f'Sentiment: {"positive" if prob>=.5 else "negative"}\nPositive probability: {prob:.4f}')
if __name__=='__main__': main()
