"""Export a self-contained, keyboard-operable synthetic masking walkthrough."""

import argparse
from html import escape
from pathlib import Path

import torch

from .masked_prediction_demo import demonstrate


STYLE = """
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #172840; background: #f3f6fa; }
* { box-sizing: border-box; }
main { max-width: 56rem; margin: 0 auto; padding: clamp(1rem, 4vw, 3.3rem); }
h1 { margin: 0 0 .55rem; font-size: clamp(1.8rem, 5vw, 3.2rem); letter-spacing: -.04em; }
p { line-height: 1.55; margin: .5rem 0 1rem; }
fieldset { border: 1px solid #d0d9e7; border-radius: 12px; background: #fff; padding: 1rem; margin: 1.5rem 0 0; }
legend { font-weight: 650; }
input { margin: .45rem .15rem .45rem .7rem; accent-color: #234d83; }
input:focus-visible { outline: 3px solid #2a5eac; outline-offset: 3px; }
label { cursor: pointer; display: inline-block; margin-right: .65rem; }
.panel { display: none; }
#baseline:checked ~ .baseline, #hidden:checked ~ .hidden, #visible:checked ~ .visible { display: block; }
.visual { display: grid; grid-template-columns: minmax(11rem,17rem) minmax(0,1fr); align-items: start; gap: 1.5rem; margin-top: 1rem; }
.grid { display: grid; grid-template-columns: repeat(4,1fr); gap: .35rem; list-style: none; padding: 0; margin: 0; }
.patch { display: grid; place-items: center; aspect-ratio: 1; border-radius: 8px; border: 2px solid transparent; font-weight: 680; }
.context { background: #d8e9fc; color: #173868; }
.target { background: #f9ddbd; color: #672e12; }
.unused { background: #edf0f4; color: #475569; }
.changed { border-color: #912a3f; box-shadow: inset 0 0 0 2px #fff; }
dl { margin: 0; display: grid; gap: .7rem; }
dl div { background: #f0f4f8; border-radius: 8px; padding: .55rem .8rem; }
dt { font-size: .88rem; font-weight: 600; }
dd { margin: .15rem 0 0; font-variant-numeric: tabular-nums; font-size: 1.35rem; }
@media(max-width:35rem) { .visual { grid-template-columns: 1fr; } .grid { max-width: 16rem; } }
"""
PATCHES = {'C': ('context', 'Visible context'), 'T': ('target', 'Prediction target'), '.': ('unused', 'Unused')}


def render_page(report):
    cells = report['mask'].split()
    variants = [
        ('baseline', 'Original patches', set(), dict(predictor_max_change=0, teacher_max_change=0)),
        ('hidden', 'Change hidden targets', {i for i, cell in enumerate(cells) if cell == 'T'},
         report['interventions']['target_patches']),
        ('visible', 'Change one visible patch', {report['modified_context_patch']},
         report['interventions']['visible_patch']),
    ]
    choices, panels = [], []
    for key, label, changed, measures in variants:
        checked = ' checked' if key == 'baseline' else ''
        choices.append(f'<input type="radio" id="{key}" name="intervention"{checked}><label for="{key}">{label}</label>')
        patches = []
        for index, glyph in enumerate(cells):
            kind, name = PATCHES[glyph]
            changed_class, change = (' changed', ', changed') if index in changed else ('', '')
            patches.append(f'<li class="patch {kind}{changed_class}" title="{name}{change}" '
                           f'aria-label="Patch {index + 1}, {name}{change}">{glyph}</li>')
        panels.append(f'''<section class="panel {key}" aria-label="{label} measurements">
<div class="visual"><ul class="grid" aria-label="Patch roles">{''.join(patches)}</ul>
<dl><div><dt>Predictor maximum change</dt><dd>{measures['predictor_max_change']:.6f}</dd></div>
<div><dt>Teacher maximum change</dt><dd>{measures['teacher_max_change']:.6f}</dd></div></dl></div>
</section>''')

    shape = ' × '.join(map(str, report['prediction_shape']))
    seed = escape(str(report['seed']))
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>What can the JEPA predictor see?</title><link rel="icon" href="data:,"><style>{STYLE}</style>
<main><h1>What can the JEPA predictor see?</h1>
<p>Change the synthetic input and compare the predictor and teacher outputs against the original.</p>
<fieldset><legend>Patch intervention</legend>{''.join(choices)}{''.join(panels)}</fieldset>
<p><strong>C</strong> visible context · <strong>T</strong> prediction target · <strong>.</strong> unused · outlined patches changed</p>
<p>Output shape {shape} (image × target patches × embedding width). Seed {seed}, untrained model.</p>
</main></html>
'''


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--seed', type=int, default=29)
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        html = render_page(demonstrate(args.seed))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(html)
    except (ValueError, OSError) as error:
        cli.error(str(error))


if __name__ == '__main__':
    main()
