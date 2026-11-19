#!/usr/bin/env python3
"""
run_study.py - does CLIP rank a true caption higher, by a wider margin, as the caption gets more specific?

Given a photo and a set of candidate captions, the study measures whether CLIP
ranks the true caption first, and by how much, as the caption goes from a
superordinate noun (L1, "a photo of an animal.") to the basic-level name (L2,
"a photo of a frog."), a subordinate kind (L3, "a photo of a tree frog."), and
that kind with a visible attribute (L4, "a photo of a red-eyed tree frog on a
branch."), with the number of candidates and the template held fixed (caption
length is held fixed only in the padded sets, which pad every caption to the
L4 caption's length). The primary arm holds the false captions fixed across levels, so a
change in margin comes from the true caption alone. Candidate sets are
described in candidates.py, the metrics in score.py, and the statistics in
stats.py.

Models (config.json): ViT-B/32 and ViT-L/14 trained on LAION-2B, so the size
contrast is B/32 against L/14 on the same training data, and OpenAI's ViT-L/14,
the checkpoint of the original experiment, for the replication arm. Each is
loaded from the local Hugging Face cache at a pinned revision.

Run from the repository root:

    python study/download_photos.py --out HW6_images
    python study/run_study.py --photos HW6_images --cache CACHE_DIR --out OUT_DIR

--photos holds the photo files under <category>_images/ (see study/photos.csv;
the course repository keeps them in HW6_images/, and download_photos.py
fetches them again, though today's files are not byte-identical to these). --cache keeps the embeddings per model, so a stopped embed stage
resumes. --out receives the candidate sets, per-draw and per-photo scores,
tables, and figures; study/results/ holds the run reported with this code.
The models must be in the local Hugging Face cache at the revisions in
config.json.

Options:
    --captions FILE       default study/captions.csv
    --conflicts FILE      default study/conflicts.csv
    --near-misses FILE    default study/near-misses.csv
    --stage check|candidates|embed|replicate|score|stats|figures|all   (default all)
    --models KEY ...      models to embed and score (default: all in config.json)
    --allow-changed-photos
                          use photos whose SHA-256 differs from study/photos.csv
                          (for example, downloaded again after the CDN re-encoded
                          them) instead of stopping; the run log lists them, and
                          the scores will differ slightly from study/results/

Every random step (distractor draws, bootstrap resamples, cross-validation
folds, plot jitter) is seeded from config.json, so a rerun reproduces the
outputs exactly. CPU only; torch and BLAS use `threads` threads.
"""

import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common  # noqa: E402

STAGES = ['check', 'candidates', 'embed', 'replicate', 'score', 'stats', 'figures']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--photos', required=True)
    p.add_argument('--captions', default=os.path.join(HERE, 'captions.csv'))
    p.add_argument('--conflicts', default=os.path.join(HERE, 'conflicts.csv'))
    p.add_argument('--near-misses', default=os.path.join(HERE, 'near-misses.csv'))
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--stage', default='all', choices=STAGES + ['all'])
    p.add_argument('--models', nargs='+', default=None)
    p.add_argument('--allow-changed-photos', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    cfg = common.load_config()
    common.limit_threads(cfg['threads'])
    import pandas as pd
    import candidates
    import embed
    import score
    import stats
    import replicate

    models = args.models or [m['key'] for m in cfg['models']]
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, 'run_log.json')
    run_log = json.load(open(log_path)) if os.path.exists(log_path) else {'stages': []}
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    photos = common.read_captions(args.captions, cfg)
    conflicts = common.read_conflicts(args.conflicts, photos, cfg['levels'])
    named_l3 = [p['photo_id'] for p in photos if p['named_l3']]
    problems, changed = common.check_photos(photos, args.photos, allow_changed=args.allow_changed_photos)
    if problems:
        for msg in problems:
            log('photo check: ' + msg)
        sys.exit('photos do not match the manifest (see --allow-changed-photos)')
    if changed:
        log(f'photo check: {len(changed)} photos differ from the manifest and are used as found: {", ".join(changed)}')
    run_log['photos_changed'] = changed
    stages = STAGES if args.stage == 'all' else [args.stage]
    cand_dir = os.path.join(args.out, 'candidates')
    score_dir = os.path.join(args.out, 'scores')
    table_dir = os.path.join(args.out, 'tables')

    for stage in stages:
        t = common.Timer()
        log(f'== {stage}')
        if stage == 'check':
            near = common.read_near_misses(args.near_misses, photos, conflicts, common.Tokens(cfg), cfg)
            log(f'{len(photos) - len(changed)} photos match the manifest'
                + (f' ({len(changed)} differ and are used as found)' if changed else '')
                + f'; {sum(len(v) for v in conflicts.values())} conflicts '
                f'for {sum(bool(v) for v in conflicts.values())} photos; '
                f"L3 missing for {sum(p['L3'] is None for p in photos)}; named L3 for {len(named_l3)}; "
                f'{sum(len(x) for v in near.values() for x in v.values())} near misses pass the checks')
        elif stage == 'candidates':
            tokens = common.Tokens(cfg)
            near = common.read_near_misses(args.near_misses, photos, conflicts, tokens, cfg)
            summary = candidates.run(photos, conflicts, near, tokens, cfg, cand_dir)
            log(f'candidate sets: {summary}')
        elif stage == 'embed':
            strings, _ = candidates.load(cand_dir)
            for key in models:
                embed.embed_model(cfg['model_by_key'][key], photos, strings, args.cache, cfg, log=log)
        elif stage == 'replicate':
            os.makedirs(table_dir, exist_ok=True)
            rep_model = cfg['model_by_key'][cfg['replication_model']]
            df, summary = replicate.exact(rep_model, args.photos, log=log)
            df.to_csv(os.path.join(table_dir, 'replication_per_photo.csv'), index=False)
            common.write_json(os.path.join(table_dir, 'replication_summary.json'), summary)
            replicate.temperature_table(cfg['temperature_scales']).to_csv(
                os.path.join(table_dir, 'temperature_original_log.csv'), index=False)
        elif stage == 'score':
            strings, sets = candidates.load(cand_dir)
            os.makedirs(score_dir, exist_ok=True)
            pps, pcs, ladders, ladder_sums = [], [], [], [replicate.logged_summary()]
            for key in models:
                I, T, scale, meta = embed.load(args.cache, key, photos, strings)
                pp, pc = score.run(key, photos, cfg, strings, sets, I, T, scale, score_dir)
                lad, lad_sum = replicate.ladder(key, photos, I, T, scale, strings, sets['ladder'])
                pps.append(pp), pcs.append(pc), ladders.append(lad), ladder_sums.append(lad_sum)
                log(f'{key}: scored {len(sets["meta"])} sets (logit scale {scale:.2f})')
            pd.concat(pps).to_csv(os.path.join(score_dir, 'per_photo.csv'), index=False)
            pd.concat(pcs).to_csv(os.path.join(score_dir, 'prior_corrected.csv'), index=False)
            pd.concat(ladders).to_csv(os.path.join(score_dir, 'ladder_per_photo.csv'), index=False)
            pd.concat(ladder_sums).to_csv(os.path.join(score_dir, 'ladder_summary.csv'), index=False)
        elif stage == 'stats':
            os.makedirs(table_dir, exist_ok=True)
            pp = pd.read_csv(os.path.join(score_dir, 'per_photo.csv'))
            pp = pp[pp.model.isin(models)]
            boot = stats.Bootstrap(cfg['bootstrap'], cfg['seed'])
            metrics = ['top1', 'rank', 'p_true', 'top_prob', 'prob_margin', 'logit_margin', 'true_logit',
                       'best_distractor_logit', 'top_gap', 'null_top_prob', 'null_top_gap', 'null_K']
            no_named = pp[~pp.photo_id.isin(named_l3)]
            pd.concat([stats.level_means(pp, boot, metrics),
                       stats.level_means(no_named[no_named.level.isin(['L2', 'L3', 'L4'])], boot, metrics,
                                         subset='without named L3')]).to_csv(
                os.path.join(table_dir, 'level_means.csv'), index=False)
            con = stats.contrasts(pp, cfg, boot, named_l3)
            con.to_csv(os.path.join(table_dir, 'contrasts.csv'), index=False)
            stats.arm_comparison(pp, boot).to_csv(os.path.join(table_dir, 'arm_comparison.csv'), index=False)
            pc = pd.read_csv(os.path.join(score_dir, 'prior_corrected.csv'))
            pc = pc[pc.model.isin(models)].assign(variant='plain', arm='true caption', K=0)
            stats.level_means(pc, boot, ['prior_corrected_cos']).to_csv(
                os.path.join(table_dir, 'prior_corrected_means.csv'), index=False)
            cal_rows, rel_rows = [], []
            for key in models:
                draws = score.load_draws(score_dir, key)
                s, r = stats.calibration(key, draws, photos, cfg['levels'], cfg, boot)
                cal_rows += s
                rel_rows += r
            pd.DataFrame(cal_rows).to_csv(os.path.join(table_dir, 'calibration.csv'), index=False)
            pd.DataFrame(rel_rows).to_csv(os.path.join(table_dir, 'reliability.csv'), index=False)
            cat = (pp[pp.variant == 'plain'].groupby(['model', 'arm', 'level', 'category'])
                   .agg(photos=('photo_id', 'size'), top1=('top1', 'mean'), logit_margin=('logit_margin', 'mean'))
                   .reset_index())
            cat.to_csv(os.path.join(table_dir, 'categories.csv'), index=False)
            ktab = []
            for subset, g_all in [('all', pp), ('without named L3', pp[~pp.photo_id.isin(named_l3)])]:
                for arm, g in g_all[(g_all.model == models[0]) & (g_all.variant == 'plain')].groupby('arm'):
                    for hi, lo in cfg['contrasts']:
                        if subset != 'all' and 'L3' not in (hi, lo):
                            continue
                        ids = set(g[g.level == hi].photo_id) & set(g[g.level == lo].photo_id)
                        K = g[g.photo_id.isin(ids) & (g.level == hi)].K
                        if ids:
                            ktab.append(dict(subset=subset, arm=arm, contrast=f'{hi}-{lo}', n=len(ids), K_min=int(K.min()),
                                             K_max=int(K.max()), chance=round(float((1 / K).mean()), 4)))
            pd.DataFrame(ktab).to_csv(os.path.join(table_dir, 'k_and_n.csv'), index=False)
            fam = con[con.primary]
            log(f'Holm family: {len(fam)} tests ({cfg["primary_arm"]} arm, {", ".join(cfg["primary_metrics"])}); '
                f'{int(fam.holm_significant.sum())} exclude zero after correction')
        elif stage == 'figures':
            import figures
            figures.run(cfg, photos, args.photos, args.out, log=log)
        run_log['stages'].append(dict(stage=stage, seconds=t(), models=models if stage in ('embed', 'score', 'stats') else None))
        log(f'   {stage} took {t()} s')
    run_log['environment'] = common.environment()
    run_log['config'] = {k: v for k, v in cfg.items() if k != 'model_by_key'}
    run_log['inputs'] = {os.path.basename(f): common.sha256_of(f)
                         for f in [args.captions, args.conflicts, args.near_misses]}
    common.write_json(log_path, run_log)


if __name__ == '__main__':
    main()
