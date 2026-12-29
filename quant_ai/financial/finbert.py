"""Optional local-only financial transformer inference; no downloads or execution of remote code."""
from pathlib import Path
from hashlib import sha256
from quant_ai.features.domain import digest

class LocalFinBERT:
    def __init__(self,model_dir,device="auto"):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        if device not in ("auto","mps","cpu"):raise ValueError("Only auto, MPS or CPU supported")
        self.torch=torch;path=Path(model_dir).resolve()
        if not path.is_dir():raise ValueError("Provide a trusted local FinBERT model directory")
        # Hash actual inference artifacts (model/config/tokenizer) for reproducibility.
        files=[p for p in path.rglob("*") if p.is_file() and p.suffix in (".json",".txt",".model",".safetensors")]
        if not any(p.suffix==".safetensors" for p in files):raise ValueError("Only safetensors model weights accepted")
        hashes={}
        for p in sorted(files):
            h=sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
            hashes[p.relative_to(path).as_posix()]=h.hexdigest()
        self.model_id=digest(hashes)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
        self.labels={int(k):str(v).lower() for k,v in self.model.config.id2label.items()}
        if set(self.labels.values())!={"positive","negative","neutral"} or len(self.labels)!=3:raise ValueError("Expected FinBERT positive/negative/neutral label mapping")
        self.device="mps" if device!="cpu" and torch.backends.mps.is_available() else "cpu"
        self.fallback=False
        try:self.model.to(self.device)
        except (RuntimeError,NotImplementedError):
            if self.device!="mps":raise
            self.device="cpu";self.fallback=True;self.model.to("cpu")
    def score(self,text):
        if not isinstance(text,str) or not 1<=len(text)<=16000:raise ValueError("Invalid text length")
        torch=self.torch
        data=self.tokenizer(text,return_tensors="pt",truncation=True,max_length=512)
        def predict():
            with torch.inference_mode():
                logits=self.model(**{k:v.to(self.device) for k,v in data.items()}).logits
                return torch.softmax(logits.float(),dim=-1).cpu().tolist()[0]
        try:p=predict()
        except (RuntimeError,NotImplementedError):
            if self.device!="mps":raise
            self.device="cpu";self.fallback=True;self.model.to("cpu");p=predict()
        scores={self.labels[i]:v for i,v in enumerate(p)}
        return {"model_id":self.model_id,"device":self.device,"mps_fallback":self.fallback,"probabilities":scores,
                "score":scores["positive"]-scores["negative"],"research_only":True}
