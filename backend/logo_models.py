"""Local detector ensemble. Normalized box coordinates refer to the full crop."""
from pathlib import Path
from functools import lru_cache
ROOT = Path(__file__).resolve().parent.parent
NEW_THRESHOLD = .80
CALIBRATED={"New Balance":.75,**{k:.55 for k in (
    "Zara","Timberland","Abercrombie","Birkenstock","The North Face","Balenciaga")}}


@lru_cache(maxsize=2)
def detector(path):
    import os
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO
    return YOLO(path)


def predict(path, view, size):
    model = detector(path)
    try:
        return model.predict(view,device="cpu",imgsz=size,conf=.30,rect=False,verbose=False)[0]
    finally:
        # Cache weights only. Never retain a previous user's images or masks.
        model.predictor = None


def candidates(photo):
    w,h=photo.size
    area=(int(.2*w),int(.15*h),int(.8*w),int(.75*h))
    views=[(photo,384,(0,0,w,h))]
    if min(w,h)>24:
        views.append((photo.crop(area),640,area))
    hits={}
    for folder,limit in (("logos",.55),("logos_extra",NEW_THRESHOLD)):
        path=ROOT/"runs"/folder/"weights/best.pt"
        if not path.is_file() and folder=="logos_extra":
            continue
        for view,size,(left,top,right,bottom) in views:
            pred=predict(path,view,size)
            for box in pred.boxes:
                label=pred.names[int(box.cls.item())]
                score=box.conf.item()
                if label in hits and hits[label]["score"]>=score:
                    continue
                x1,y1,x2,y2=box.xyxyn[0].tolist()
                coords=[(left+x1*(right-left))/w,(top+y1*(bottom-top))/h,
                        (left+x2*(right-left))/w,(top+y2*(bottom-top))/h]
                hits[label]=dict(name=label,score=score,box=coords,accepted=score>=CALIBRATED.get(label,limit))
    return sorted(hits.values(),key=lambda hit:-hit["score"])
