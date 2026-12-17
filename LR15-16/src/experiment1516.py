#!/usr/bin/env python3
"""ЛР15–16, вариант 7. Запуск из любого каталога: python experiment1516.py --help."""
from __future__ import annotations
import argparse
import csv
import json
import os
import platform
import random
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path

from protocol1516 import (ARCHIVE_SHA, CRITERIA, INTEROP, LABELS, SEEDS, THREADS,
    agreement, classify_delta, file_sha, load_scores, read, score_by_series, utc, verify_six, write)

LAB = Path(__file__).resolve().parents[1]
PKGS = ("torch","torchvision","diffusers","transformers","numpy","Pillow","safetensors","huggingface-hub")
def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("check","generate","style","metrics","blind","repeat","ratings"))
    p.add_argument("--lab",type=Path,default=LAB,help="Корень LR15-16 (рядом src.zip, spec.md, prompts/)")
    p.add_argument("--out",type=Path,help="Отдельный каталог прогона; по умолчанию LAB/artifacts/run")
    p.add_argument("--style",type=Path,help="Путь к закреплённой копии style_kandinsky.jpg из LR14")
    p.add_argument("--pair-only",action="store_true",help="generate/style: только первая пара A1,B1; затем снять флаг")
    p.add_argument("--confirm-protocol",action="store_true",help="Для нового прогона: до генерации утверждены протокол, веса и авторство/смысл A/B")
    p.add_argument("--rater1",type=Path); p.add_argument("--rater2",type=Path)
    p.add_argument("--rights-reviewed",action="store_true",help="Только после фактической проверки реестра прав")
    return p

def source(lab):
    z=lab/"src.zip"
    if not z.is_file(): raise ValueError(f"Не найден архив методички: {z}")
    if file_sha(z)!=ARCHIVE_SHA: raise ValueError("src.zip не совпадает с проверенным архивом методички")
    # zipimport: читаем неизменённые учебные модули непосредственно из оригинального архива.
    sys.path.insert(0,str(z.resolve())+"/src")
    import lab09_llm as Q
    return Q

def preflight(opts):
    lab=opts.lab; q=source(lab)
    sp=lab/"spec.md"; ap=lab/"prompts/assistant.json"; bp=lab/"prompts/student.json"
    for p in (sp,ap,bp):
        if not p.is_file(): raise ValueError(f"Не заполнен вход: {p}")
    if not sp.read_text(encoding="utf-8").strip(): raise ValueError("spec.md пуст")
    aa,bb=read(ap),read(bp); verify_six(aa,bb,q.check_object)
    sty=(opts.style or lab.parent/"LR14/artifacts/inputs/style_kandinsky.jpg").resolve()
    if not sty.is_file(): raise ValueError("Нет картины из ЛР14: укажите --style")
    if file_sha(sty)!="afb43a421affc3827731210fd986f882c13959139bf1507d92f4e8f281d20773":
        raise ValueError("Картина не совпадает с файлом, указанным в паспорте ЛР14")
    return aa,bb,sty,{"spec":file_sha(sp),"assistant":file_sha(ap),"student":file_sha(bp),
                       "style_file":file_sha(sty),"source_zip":ARCHIVE_SHA,
                       "launcher":file_sha(Path(__file__)),"protocol_code":file_sha(Path(__file__).with_name("protocol1516.py"))}

def environment():
    ver={}
    for name in PKGS:
        try: ver[name]=metadata.version(name)
        except metadata.PackageNotFoundError: ver[name]=None
    return {"python":platform.python_version(),"machine":platform.machine(),"platform":platform.platform(),"packages":ver}

def compute_libs():
    # lab14_lib reads STYLE_SCALE at import; ambient user configuration must not change the preregistered protocol.
    os.environ["STYLE_SCALE"] = "1e4"
    import torch
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(INTEROP)
    import lab1516_lib as L
    import lab14_lib as S
    return L,S

def pixel_sha(im):
    import hashlib
    return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()

def image_read(root,label,stage):
    from PIL import Image
    path=root/"images"/f"{label}_{stage}.png"
    meta=root/"records"/f"{label}_{'raw' if stage=='raw' else 'final'}.json"
    if not meta.is_file() or not path.is_file(): raise ValueError(f"Сначала завершите этап {label}_{stage}")
    with Image.open(path) as img: im=img.convert("RGB")
    if read(meta)["sha_"+stage]!=pixel_sha(im): raise ValueError(f"Несовпадение SHA пикселей: {path}")
    return im

def image_save(root,label,stage,im):
    p=root/"images"/f"{label}_{stage}.png"; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp"); im.save(tmp,format="PNG"); os.replace(tmp,p)

def student_and_assistant(aa,bb,L):
    return {"A":[L.json_to_prompt(o) for o in aa],"B":bb}

def uspec(L,S,prompts,inputs):
    cl=L.CLIENTS[2]
    return {"variant":7,"client":2,"study":"origin of prompt (A: assistant, B: student)",
        "brief":cl["brief"],"themes":cl["themes"],"seeds":list(SEEDS),"prompts":prompts,
        "models":{"diffusion":L.MODEL_ID,"revision":L.REVISION,"clip":L.CLIP_ID,"clip_rev":L.CLIP_REV,
                  "style_features":"TorchVision VGG19 IMAGENET1K_V1"},
        "generation":{"steps":1,"guidance":0,"size":512,"device":"cpu","dtype":"float32","threads":THREADS,"interop":INTEROP},
        "stylization":{**dict(S.BASE),"style_layers":list(S.BASE["style_layers"]),"style_scale":S.STYLE_SCALE,
                       "threads":THREADS,"interop":INTEROP},
        "post":{"name":"unsharp","amount":1.0,"sigma":1.0,"order":"after style"},
        "hashes":inputs,"software":environment(),"mark":"Создано с применением ИИ"}

def commit_config(out,cfg,phase,confirmed=False):
    dest=out/"passport.json"
    if dest.exists():
        saved=read(dest)
        if saved.get("config")!=cfg: raise ValueError("Входы, окружение или код изменились. Нужен новый --out, прежние результаты не смешиваем.")
    elif phase!="generate":
        raise ValueError("Сначала generate в новом каталоге результатов")
    else:
        if not confirmed: raise ValueError("До первого запуска утвердите spec.md, смысл и авторство промптов, затем передайте --confirm-protocol")
        if out.exists() and any(out.iterdir()): raise ValueError("Каталог не пуст, но паспорта нет; выберите новый --out")
        out.mkdir(parents=True,exist_ok=True)
        (out/"caption.txt").write_text("«Городская среда»: серия обложек подкаста. Создано с применением ИИ. Стиль-референс: В. Кандинский, «Композиция VII» (1913).\n",encoding="utf-8")
        write(dest,{"started_utc":utc(),"protocol_confirmed_before_generation":True,"config":cfg,"records":"records/","metrics":"metrics.json",
                    "repeat":"repeat.json","ratings":"ratings/ (сначала без раскрытия ключа)"})

def make_final(raw,st,L,S):
    y,_=S.stylize(L.to_tensor(raw),st,S.BASE)
    return L.to_pil(y),L.to_pil(L.unsharp(y,amount=1.0,sigma=1.0))

def run_images(opts,lab,out,sty,prompts,L,S):
    phase=opts.phase; labels=("A1","B1") if opts.pair_only else LABELS
    pipe=None; st=None
    for label in labels:
        arm=label[0]; i=int(label[1:])-1
        rec=out/"records"/f"{label}_{'raw' if phase=='generate' else 'final'}.json"
        if rec.is_file():
            if phase=="generate": image_read(out,label,"raw")
            else:
                image_read(out,label,"raw"); image_read(out,label,"styled"); image_read(out,label,"final")
            continue
        if phase=="generate":
            if pipe is None: pipe=L.load_pipe(THREADS)
            t=time.perf_counter()
            raw=L.generate(pipe,prompts[arm][i],SEEDS[i],size=512)
            elapsed=time.perf_counter()-t; image_save(out,label,"raw",raw)
            info={"sha_raw":pixel_sha(raw),"generator_seed":SEEDS[i],"raw_size":raw.size}
        else:
            if st is None: st=S.load(str(sty),S.BASE["size"])
            raw=image_read(out,label,"raw"); t=time.perf_counter()
            styled,final=make_final(raw,st,L,S); elapsed=time.perf_counter()-t
            for stage,im in (("styled",styled),("final",final)): image_save(out,label,stage,im)
            info={"sha_styled":pixel_sha(styled),"sha_final":pixel_sha(final),"sha_source_raw":pixel_sha(raw),"final_size":final.size}
        write(rec,{**info,"label":label,"theme":L.CLIENTS[2]["themes"][i],"seconds":elapsed,"utc":utc()})
        print(f"{label} {phase} OK",flush=True)

def auto_eval(out,sty,L,S):
    cl=L.CLIENTS[2]; st=S.load(str(sty),S.BASE["size"]); rows=[]; series={}
    (out/"sheets").mkdir(exist_ok=True)
    for arm in "AB":
        labs=[arm+str(i) for i in range(1,7)]
        raws=[image_read(out,l,"raw") for l in labs]; finals=[image_read(out,l,"final") for l in labs]
        cr=L.clip_sim(raws,cl["brief"]); cf=L.clip_sim(finals,cl["brief"])
        sr=[]
        for i,(label,raw,final) in enumerate(zip(labs,raws,finals)):
            x=L.to_tensor(final); y=L.to_tensor(raw)
            row={"id":label,"theme":cl["themes"][i],"seed":SEEDS[i],"clip_brief_raw":cr[i],"clip_brief_final":cf[i],
                 "clip_theme_final":L.clip_sim([final],cl["themes"][i])[0],"edge_final":L.edge(x),
                 **S.metrics(x,y,st)}
            sr.append(row)
        rows.extend(sr)
        series[arm]={"means":{k:statistics.mean(z[k] for z in sr) for k in sr[0] if k not in ("id","theme","seed")},
                     "diversity_raw":L.series_diversity(raws),"diversity_final":L.series_diversity(finals)}
        L.sheet(raws+finals,[v+" raw" for v in labs]+[v+" final" for v in labs],str(out/"sheets"/f"{arm}.png"))
    ds=[round(rows[i]["clip_brief_final"]-rows[i+6]["clip_brief_final"],6) for i in range(6)]
    mean=round(statistics.mean(ds),6)
    write(out/"metrics.json",{"by_image":rows,"by_series":series,"paired_clip_brief_final_A_minus_B":ds,
          "mean_delta":mean,"practical_winner":classify_delta(mean,2.0),"threshold_points":2.0})
    with (out/"metrics.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def blind(out,L):
    public=out/"blind_public"; key=out/"private"/"key.json"; sheet=public/"sheet.png"; template=public/"scores_blank.csv"
    if key.exists() or sheet.exists() or template.exists():
        if key.is_file() and sheet.is_file() and template.is_file() and read(key)["sheet_sha256"]==file_sha(sheet):
            print("Слепой лист уже подготовлен; используйте прежние ID."); return
        raise ValueError("Неполная или изменённая пара лист/ключ. Проверьте файлы, не выдавайте новый ключ для старых оценок.")
    imgs=[image_read(out,lab,"final") for lab in LABELS]; public.mkdir(parents=True,exist_ok=True)
    seed=random.SystemRandom().getrandbits(64)
    order=L.blind_sheet(imgs,str(sheet),seed=seed)
    write(key,{"sheet_sha256":file_sha(sheet),"shuffle_seed":seed,"key":{str(i):LABELS[idx] for i,idx in order.items()}})
    with template.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f); w.writerow(["id",*CRITERIA]); w.writerows([[i,"","",""] for i in range(1,13)])
    print("Покажите оценщикам только blind_public/ и инструкцию с критериями. Ключ не раскрывайте.")

def repeat(out,sty,prompts,L,S):
    raw=image_read(out,"A1","raw"); final=image_read(out,"A1","final")
    pipe=L.load_pipe(THREADS)
    new_raw=L.generate(pipe,prompts["A"][0],SEEDS[0],size=512); del pipe
    st=S.load(str(sty),S.BASE["size"]); _,new_final=make_final(new_raw,st,L,S)
    a,b=pixel_sha(raw),pixel_sha(new_raw); c,d=pixel_sha(final),pixel_sha(new_final)
    write(out/"repeat.json",{"label":"A1","sha_raw_saved":a,"sha_raw_repeat":b,"sha_final_saved":c,"sha_final_repeat":d,
                              "raw_equal":a==b,"final_equal":c==d,"equal":a==b and c==d,"utc":utc()})

def human(opts,out):
    if not opts.rater1 or not opts.rater2 or opts.rater1.resolve()==opts.rater2.resolve():
        raise ValueError("Нужны два отдельных независимо заполненных CSV: --rater1 ... --rater2 ...")
    blind_dir=out/"blind_public"
    if not (blind_dir/"sheet.png").is_file(): raise ValueError("Сначала подготовьте и выдайте слепой лист")
    r1,r2=map(load_scores,(opts.rater1,opts.rater2))
    hashes=[file_sha(opts.rater1),file_sha(opts.rater2)]
    a=agreement(r1,r2); report={**a,"rater_files_sha256":hashes,"sheet_sha256":file_sha(blind_dir/"sheet.png"),"utc":utc()}
    report.update(scores_blind={"r1":r1,"r2":r2})
    if not a["valid"]:
        report["action"]="Согласие <0,4 или κ не определена. Не раскрывать ключ. Зафиксируйте уточнение и проведите повтор вслепую."
    else:
        k=read(out/"private/key.json")
        if k["sheet_sha256"]!=report["sheet_sha256"]: raise ValueError("SHA слепого листа не совпадает с ключом")
        rep=read(out/"repeat.json") if (out/"repeat.json").is_file() else {}
        if not (out/"metrics.json").is_file(): raise ValueError("Сначала завершите автоматическую оценку (metrics)")
        marked=(out/"caption.txt").is_file() and "Создано с применением ИИ" in (out/"caption.txt").read_text(encoding="utf-8")
        report.update(score_by_series(k["key"],r1,r2,rep.get("equal") is True,opts.rights_reviewed and marked),caption_marked=marked)
        report.update(repeat_verified=rep.get("equal") is True, rights_reviewed=opts.rights_reviewed)
    name=hashes[0][:12]+"_"+hashes[1][:12]+("_rights" if opts.rights_reviewed else "")
    write(out/"ratings"/(name+".json"),report)
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))

def main(argv=None):
    o=parser().parse_args(argv); o.lab=o.lab.resolve(); out=(o.out or o.lab/"artifacts/run").resolve()
    if o.pair_only and o.phase not in ("generate","style"): raise ValueError("--pair-only только для generate и style")
    if o.phase=="ratings":
        if not (out/"passport.json").is_file(): raise ValueError("Нет паспорта прогона")
        return human(o,out)
    aa,bb,sty,inputs=preflight(o)
    if o.phase=="check":
        print("Входы найдены, схема A и количество пар проверены. Проверьте смысл 6 пар и дату spec.md вручную.")
        return
    if o.phase=="generate" and not (out/"passport.json").exists() and not o.confirm_protocol:
        raise ValueError("Новый прогон требует предварительной фиксации spec.md и --confirm-protocol")
    L,S=compute_libs(); prompts=student_and_assistant(aa,bb,L)
    cfg=uspec(L,S,prompts,inputs); commit_config(out,cfg,o.phase,o.confirm_protocol)
    if o.phase in ("generate","style"): return run_images(o,o.lab,out,sty,prompts,L,S)
    if o.phase=="metrics": return auto_eval(out,sty,L,S)
    if o.phase=="blind": return blind(out,L)
    if o.phase=="repeat": return repeat(out,sty,prompts,L,S)

if __name__=="__main__":
    try: main()
    except (ValueError,OSError,ImportError) as exc:
        print(f"Остановлено: {exc}",file=sys.stderr)
        sys.exit(2)
