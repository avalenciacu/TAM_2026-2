import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import prepare, decision
from PIL import Image, ImageDraw
import numpy as np

def test_blank():
    assert not prepare(Image.new("RGB",(260,260),"white")).any()

def test_symbol():
    img=Image.new("RGB",(260,260),"white")
    ImageDraw.Draw(img).line((50,50,200,200),fill="black",width=12)
    x=prepare(img)
    assert x.shape==(1,1024) and x.max()==1

def test_rejection():
    assert decision([.9,.025,.025,.025,.025])[2]
    assert not decision([.025,.025,.025,.025,.9])[2]
    assert not decision([.5,.45,.02,.02,.01])[2]
