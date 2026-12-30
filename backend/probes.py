"""Optional local classifiers. Margins are score differences, not probabilities."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def models():
    import torch
    path=Path(__file__).resolve().parent.parent/"runs/probes.pt"
    return torch.load(path,map_location="cpu",weights_only=True) if path.is_file() else {}


def decide(task,vector):
    head=models().get(task)
    if not head or not head["enabled"]:
        return None
    scores=(vector.float().cpu()-head["center"])@head["head"]
    top=scores.topk(2)
    gap=float(top.values[0]-top.values[1])
    return dict(label=head["labels"][int(top.indices[0])],margin=round(gap,4),
                accepted=bool(gap>=head["threshold"]))
