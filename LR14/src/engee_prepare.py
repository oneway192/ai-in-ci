from pathlib import Path
import hashlib, json, os, urllib.request
from datetime import datetime, timezone
import torch
import diffusers, transformers
from diffusers import AutoPipelineForText2Image
root = Path('inputs'); root.mkdir(exist_ok=True)
style = root / 'style_kandinsky.jpg'
title = 'Vassily_Kandinsky%2C_1913_-_Composition_7.jpg'
base = 'https://upload.wikimedia.org/wikipedia/commons/'
thumb = f'{base}thumb/b/b4/{title}/960px-{title}'
urls = [thumb, thumb.replace('upload.wikimedia.org', 'thumb.wikimedia.org'), f'{base}b/b4/{title}']
if not style.exists():
    for url in urls:
        print(url, flush=True)
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'course-materials-lr14/1.0 (educational use)'})
            data = urllib.request.urlopen(req, timeout=30).read()
        except OSError as e:
            print(e, flush=True)
            continue
        style.write_bytes(data); (root / 'style_url.txt').write_text(url)
        break
    else:
        raise RuntimeError('Style unavailable')
content = root / 'content_c2.png'
if not content.exists():
    torch.set_num_threads(int(os.environ.get('LAB_THREADS','3')))
    torch.set_num_interop_threads(1)
    model = 'stabilityai/sd-turbo'
    revision = 'b261bac6fd2cf515557d5d0707481eafa0485ec2'
    prompt = 'square podcast cover about the city environment, abstract layered skyline of geometric shapes, teal and orange palette, minimal flat style, no text, no people'
    print('Loading', model, revision, flush=True)
    pipe = AutoPipelineForText2Image.from_pretrained(model, revision=revision, torch_dtype=torch.float32, use_safetensors=True).to('cpu')
    print('Generating seed 101', flush=True)
    pipe(prompt=prompt, num_inference_steps=1, guidance_scale=0., height=512, width=512, generator=torch.Generator('cpu').manual_seed(101)).images[0].save(content)
    (root / 'sources.json').write_text(json.dumps(dict(model=model, revision=revision, prompt=prompt, seed=101, steps=1, guidance_scale=0., size=[512,512], dtype='float32', device='cpu', threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(), torch=torch.__version__, diffusers=diffusers.__version__, transformers=transformers.__version__, generated_utc=datetime.now(timezone.utc).isoformat(), style_url=(root / 'style_url.txt').read_text(), hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (content, style)}), indent=2))
