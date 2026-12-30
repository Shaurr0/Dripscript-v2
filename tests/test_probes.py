"""Check stored classifiers on held-out catalog embeddings without user images."""
from pathlib import Path
import json
import torch
from backend.probes import decide, models

root=Path(__file__).resolve().parent.parent
reports=json.loads((root/"reports/probe-results.json").read_text())
features,_=torch.load(root/"data/probe-features-v1.pt",map_location="cpu",weights_only=True)
assert set(models())=={"category","fit","cut"}
for task,head in models().items():
    report=reports[task]
    accepted=correct=total=0
    for label in head["labels"]:
        examples=features[task,label]
        n=len(examples)//5
        for vector in examples[n:2*n]:
            result=decide(task,vector)
            total+=1
            accepted+=result["accepted"]
            correct+=result["label"]==label
    assert total==report["sizes"][2]
    assert accepted==report["accepted"]
    assert abs(correct/total-report["probe"]["accuracy"])<1e-6
    assert not decide(task,head["center"])["accepted"]
    print(task,total,accepted,"passed")
