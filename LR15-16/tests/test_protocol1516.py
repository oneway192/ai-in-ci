"""Лёгкие тесты протокола. Любые данные здесь синтетические и НЕ являются результатами ЛР."""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

SRC=Path(__file__).resolve().parents[1]/"src"
sys.path.insert(0,str(SRC))
import experiment1516 as E
import protocol1516 as P

class ProtocolTest(unittest.TestCase):
    def test_weighted_threshold_and_veto(self):
        self.assertTrue(P.accept((4,4,4)))
        self.assertTrue(P.accept((5,2,4)))
        self.assertFalse(P.accept((4,3,4)))
        self.assertFalse(P.accept((3,5,5)))
        self.assertFalse(P.accept((5,5,3)))

    def test_kappa(self):
        one={i:((5,5,5) if i<=6 else (1,1,1)) for i in range(1,13)}
        opposite={i:one[13-i] for i in range(1,13)}
        self.assertEqual(P.agreement(one,one)["kappa"],1)
        self.assertEqual(P.agreement(one,opposite)["kappa"],-1)
        uniform={i:(5,5,5) for i in range(1,13)}
        self.assertEqual(P.agreement(uniform,uniform)["kappa"],None)

    def test_decisions(self):
        ratings={i:((5,5,5) if i<=5 or i>=11 else (3,3,3)) for i in range(1,13)}
        key=dict(zip(map(str,range(1,13)),P.LABELS))
        self.assertTrue(P.score_by_series(key,ratings,ratings,True,True)["series"]["A"]["release"])
        self.assertFalse(P.score_by_series(key,ratings,ratings,False,True)["series"]["A"]["release"])
        self.assertFalse(P.score_by_series(key,ratings,ratings,True,False)["series"]["A"]["release"])
        self.assertFalse(P.score_by_series(key,ratings,ratings,True,True)["series"]["B"]["release"])
        self.assertEqual(P.classify_delta(2.,2.),"no_practical_difference")
        self.assertEqual(P.classify_delta(-2.01,2.),"B")

    def test_inclusive_half_point_and_contingency(self):
        # Six A scores of 5 vs six B of 4 for r1; no difference for r2 -> delta exactly +0.5.
        r1={i:((5,5,5) if i<=6 else (4,4,4)) for i in range(1,13)}
        r2={i:(4,4,4) for i in range(1,13)}
        key=dict(zip(map(str,range(1,13)),P.LABELS))
        s=P.score_by_series(key,r1,r2,True,True)
        self.assertEqual((s["delta_K1_A_minus_B"],s["K1_practical_winner"]),(0.5,"A"))
        key={i:("B" if lab[0]=="A" else "A")+lab[1] for i,lab in key.items()}
        self.assertEqual(P.score_by_series(key,r1,r2,True,True)["K1_practical_winner"],"B")
        self.assertEqual(P.agreement(r1,r2)["contingency"],{
            "r1_0_r2_0":0,"r1_0_r2_1":0,"r1_1_r2_0":0,"r1_1_r2_1":12})

    def test_invalid_missing_student(self):
        a=[dict(palette=["teal","orange"],avoid=["text","people"])]*6
        with self.assertRaisesRegex(ValueError,"B:"): P.verify_six(a,[""]*6,lambda o:[])
        with self.assertRaisesRegex(ValueError,"B:"): P.verify_six(a,["DUP"]*6,lambda o:[])

    def test_config_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run"
            with self.assertRaisesRegex(ValueError,"confirm-protocol"): E.commit_config(p,{"variant":7},"generate")
            E.commit_config(p,{"variant":7},"generate",True)
            E.commit_config(p,{"variant":7},"style")
            with self.assertRaisesRegex(ValueError,"изменились"): E.commit_config(p,{"variant":1},"generate",True)

    def test_cli_real_source(self):
        real=Path(os.environ.get("LR1516_TEST_ZIP",str(SRC.parent/"src.zip")))
        art=Path(os.environ.get("LR1516_TEST_STYLE",str(SRC.parent.parent/"LR14/artifacts/inputs/style_kandinsky.jpg")))
        if not real.is_file() or not art.is_file(): self.skipTest("Положите рядом исходный архив и картину ЛР14")
        a_file=Path(os.environ.get("LR1516_TEST_A",str(SRC.parent/"prompts/assistant.json")))
        if not a_file.is_file(): self.skipTest("Отсутствует JSON серии A")
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); (d/"prompts").mkdir()
            shutil.copyfile(real,d/"src.zip"); shutil.copyfile(a_file,d/"prompts/assistant.json")
            (d/"spec.md").write_text("TEST ONLY, not a real specification")
            common=["--lab",str(d),"--style",str(art)]
            base=[sys.executable,"-B",str(SRC/"experiment1516.py")]
            missing=subprocess.run(base+["check",*common],capture_output=True,text=True)
            self.assertEqual(missing.returncode,2)
            self.assertIn("student.json",missing.stderr)
            P.write(d/"prompts/student.json",[f"fixture-only-{i} (not a student submission)" for i in range(6)])
            valid=subprocess.run(base+["check",*common],capture_output=True,text=True)
            self.assertEqual(valid.returncode,0,(valid.stdout,valid.stderr))
            unconfirmed=subprocess.run(base+["generate",*common],capture_output=True,text=True)
            self.assertEqual(unconfirmed.returncode,2)
            self.assertIn("--confirm-protocol",unconfirmed.stderr)
            self.assertFalse((d/"artifacts").exists())

    def test_csv_invalid_and_no_key_lookup_when_unreliable(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); (d/"blind_public").mkdir(); (d/"blind_public/sheet.png").write_bytes(b"TEST SHEET")
            r1=d/"1.csv"; r2=d/"2.csv"
            for p in (r1,r2):
                with p.open("w",newline="") as f:
                    wr=csv.writer(f); wr.writerow(["id","K1","K2","K3"]); wr.writerows([[i,5,5,5] for i in range(1,13)])
            E.human(NS(rater1=r1,rater2=r2,rights_reviewed=False),d)
            result=P.read(next((d/"ratings").glob("*.json")))
            self.assertFalse(result["valid"]); self.assertNotIn("series",result)
            with r2.open("a") as f: f.write("12,5,4,5\n")
            with self.assertRaisesRegex(ValueError,"ID"): P.load_scores(r2)

    def test_pixel_hash_is_for_decoded_rgb(self):
        try: from PIL import Image
        except ImportError: self.skipTest("Pillow отсутствует")
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); img=Image.new("RGB",(4,4),(100,20,30))
            E.image_save(d,"A1","raw",img)
            P.write(d/"records/A1_raw.json",{"sha_raw":E.pixel_sha(img)})
            self.assertEqual(E.image_read(d,"A1","raw").size,(4,4))
            E.image_save(d,"A1","raw",Image.new("RGB",(4,4),(1,2,3)))
            with self.assertRaisesRegex(ValueError,"SHA"): E.image_read(d,"A1","raw")

if __name__=="__main__": unittest.main()
