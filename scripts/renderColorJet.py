"""Render a synchronized comparison using acquisition timestamps, with no image interpolation."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def compose(folders, versions, index, labels, zoom=False):
    frames = [v["frames"][index] for v in versions]
    a, b = frames
    assert all(a[key] == b[key] for key in ("frame","time","phase","station","geometry"))
    w, h = versions[0]["width"], versions[0]["height"]
    out = Image.new("RGB",(2*w+4,h+76),(12,21,30))
    draw = ImageDraw.Draw(out)
    for side,(folder,frame,label) in enumerate(zip(folders, frames, labels)):
        im = Image.open(folder/frame["file"]).convert("RGB")
        if zoom:
            x,y=frame["geometry"]["x"],frame["geometry"]["y"]
            box=(round(x-64),round(y-51),round(x+64),round(y+51))
            im=im.crop(box).resize((w,h),Image.Resampling.BICUBIC)
            # Mark the independently projected orifice with two open ticks, keeping its centre clear.
            d=ImageDraw.Draw(im)
            for xa,xb in [(w/2-26,w/2-16),(w/2+16,w/2+26)]:
                d.line((xa,h/2,xb,h/2), fill=(123,241,221),width=3)
        x=side*(w+4)
        out.paste(im,(x,38));draw.text((x+15,9),label,font=font(19),fill=(206,235,240))
    maneuvers=["Centro","+4°","−4°","Regreso al centro"]
    elapsed=1000*b["phase"]*b["rr"]
    legend=f'{maneuvers[b["station"]]}    ·    {elapsed:.0f} ms desde el inicio del latido    ·    Flujo regurgitante del modelo {b["q"]:.0f} mL/s'
    draw.text((14,h+49),legend,font=font(17),fill="white")
    return out


def render(first,second,out,labels,still=None):
    folders=[first,second]
    series=[json.loads((p/"serie.json").read_text()) for p in folders]
    assert series[0]["probes"] == series[1]["probes"] and series[0]["settings"] == series[1]["settings"]
    frames=series[0]["frames"]
    out.parent.mkdir(parents=True,exist_ok=True)
    if still is not None:
        compose(folders,series,still,labels,True).save(out.with_suffix(".jpg"),quality=95)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        listing=["ffconcat version 1.0"]
        for i, frame in enumerate(frames):
            name=f"{i:04}.png"
            compose(folders,series,i,labels).save(tmp/name)
            interval=frames[i+1]["time"]-frame["time"] if i+1<len(frames) else frame["time"]-frames[i-1]["time"]
            listing.extend((f"file {name}", "option framerate 120",f"duration {interval:.8f}"))
        listing.extend((f"file {name}","option framerate 120"))
        (tmp/"frames.txt").write_text("\n".join(listing)+"\n")
        subprocess.run(["ffmpeg","-loglevel","error","-y","-safe","0","-f","concat","-i",str(tmp/"frames.txt"),
                        "-vf","fps=60","-an","-c:v","libx264","-crf","18","-pix_fmt","yuv420p",
                        "-movflags","+faststart",str(out)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before",type=Path);p.add_argument("after",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--labels",nargs=2,default=["Antes","Después"]);p.add_argument("--still",type=int)
    a=p.parse_args()
    render(a.before,a.after,a.out,a.labels,a.still)
