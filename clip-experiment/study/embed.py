"""
embed.py - image and text embeddings for one model, saved so a stopped job resumes.

For a model in config.json this loads the checkpoint at its pinned revision from
the local Hugging Face cache (no downloads), embeds the study photos and every
caption string the candidate sets use, and writes, under <cache>/<model key>/:

- images.npz: photo_id, sha256, emb (L2-normalized image embeddings)
- texts.npz: strings, emb (L2-normalized text embeddings)
- meta.json: repository, revision, logit scale, processor class, embedding size,
  package versions, and timing

Both .npz files are rewritten after every batch, and on a rerun only the photos
(by photo_id and checksum) and strings not yet embedded are processed.
Preprocessing is CLIP's own: the PIL-based image processor resizes the short side
to 224 pixels (bicubic) and crops the center 224 x 224.
"""

import os
import json

import numpy as np

from common import environment, write_json, save_npz, Timer


def _features(out):
    """get_image_features / get_text_features return a tensor or an output with pooler_output."""
    return out.pooler_output if hasattr(out, 'pooler_output') else out


def embed_model(model_cfg, photos, strings, cache_dir, cfg, log=print):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    out_dir = os.path.join(cache_dir, model_cfg['key'])
    os.makedirs(out_dir, exist_ok=True)
    img_path = os.path.join(out_dir, 'images.npz')
    txt_path = os.path.join(out_dir, 'texts.npz')
    meta_path = os.path.join(out_dir, 'meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if meta and meta.get('revision') != model_cfg['revision']:
        raise RuntimeError(f"{out_dir} holds embeddings from revision {meta.get('revision')}; remove it first")

    # what is already done
    img_done = {}
    if os.path.exists(img_path):
        z = np.load(img_path, allow_pickle=False)
        for pid, sha, e in zip(z['photo_id'], z['sha256'], z['emb']):
            img_done[(str(pid), str(sha))] = e
    txt_done = {}
    if os.path.exists(txt_path):
        z = np.load(txt_path, allow_pickle=False)
        for s, e in zip(z['strings'], z['emb']):
            txt_done[str(s)] = e
    todo_img = [p for p in photos if (p['photo_id'], p['sha256']) not in img_done]
    todo_txt = [s for s in dict.fromkeys(strings) if s not in txt_done]
    log(f"{model_cfg['key']}: {len(photos) - len(todo_img)} photos and {len(strings) - len(todo_txt)} strings "
        f"already embedded; {len(todo_img)} photos and {len(todo_txt)} strings to go")

    timer = Timer()
    model = CLIPModel.from_pretrained(model_cfg['repo'], revision=model_cfg['revision'], local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(model_cfg['repo'], revision=model_cfg['revision'],
                                              local_files_only=True, use_fast=False)
    load_s = timer()
    meta.update(dict(key=model_cfg['key'], label=model_cfg['label'], repo=model_cfg['repo'],
                     revision=model_cfg['revision'], logit_scale=float(model.logit_scale.exp().item()),
                     image_processor=type(processor.image_processor).__name__,
                     image_size=processor.image_processor.crop_size,
                     embedding_dim=int(model.config.projection_dim),
                     parameters=int(sum(p.numel() for p in model.parameters())),
                     environment=environment()))
    meta.setdefault('timing', []).append(dict(load_s=load_s))
    timing = meta['timing'][-1]

    def save_images():
        keys = list(img_done)
        save_npz(img_path, photo_id=np.array([k[0] for k in keys]), sha256=np.array([k[1] for k in keys]),
                 emb=np.stack([img_done[k] for k in keys]).astype(np.float32))

    def save_texts():
        keys = list(txt_done)
        save_npz(txt_path, strings=np.array(keys), emb=np.stack([txt_done[k] for k in keys]).astype(np.float32))

    t = Timer()
    bs = cfg['image_batch']
    for start in range(0, len(todo_img), bs):
        batch = todo_img[start:start + bs]
        images = []
        for p in batch:
            with Image.open(p['path']) as im:
                images.append(im.convert('RGB'))
        with torch.no_grad():
            pix = processor(images=images, return_tensors='pt')['pixel_values']
            e = _features(model.get_image_features(pixel_values=pix))
            e = (e / e.norm(dim=-1, keepdim=True)).numpy()
        for p, v in zip(batch, e):
            img_done[(p['photo_id'], p['sha256'])] = v
        save_images()
    timing['images'] = len(todo_img)
    timing['images_s'] = t()

    t = Timer()
    bs = cfg['text_batch']
    for start in range(0, len(todo_txt), bs):
        batch = todo_txt[start:start + bs]
        with torch.no_grad():
            enc = processor.tokenizer(batch, padding=True, return_tensors='pt')
            e = _features(model.get_text_features(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']))
            e = (e / e.norm(dim=-1, keepdim=True)).numpy()
        for s, v in zip(batch, e):
            txt_done[s] = v
        save_texts()
        log(f"  texts {min(start + bs, len(todo_txt))}/{len(todo_txt)}")
    timing['texts'] = len(todo_txt)
    timing['texts_s'] = t()
    timing['total_s'] = timer()
    if not os.path.exists(img_path):
        save_images()
    if not os.path.exists(txt_path):
        save_texts()
    write_json(meta_path, meta)
    log(f"{model_cfg['key']}: done in {timing['total_s']} s (load {load_s} s, "
        f"{timing['images']} photos {timing['images_s']} s, {timing['texts']} strings {timing['texts_s']} s)")
    del model
    return meta


def load(cache_dir, key, photos, strings):
    """Return (image embeddings in photo order, text embeddings in string order, logit scale, meta)."""
    out_dir = os.path.join(cache_dir, key)
    meta = json.load(open(os.path.join(out_dir, 'meta.json')))
    z = np.load(os.path.join(out_dir, 'images.npz'))
    img = {(str(a), str(b)): e for a, b, e in zip(z['photo_id'], z['sha256'], z['emb'])}
    zt = np.load(os.path.join(out_dir, 'texts.npz'))
    txt = {str(s): e for s, e in zip(zt['strings'], zt['emb'])}
    missing_img = [p['photo_id'] for p in photos if (p['photo_id'], p['sha256']) not in img]
    missing_txt = [s for s in strings if s not in txt]
    if missing_img or missing_txt:
        raise RuntimeError(f'{key}: {len(missing_img)} photos and {len(missing_txt)} strings not embedded; run the embed stage')
    I = np.stack([img[(p['photo_id'], p['sha256'])] for p in photos]).astype(np.float64)
    T = np.stack([txt[s] for s in strings]).astype(np.float64)
    return I, T, meta['logit_scale'], meta
