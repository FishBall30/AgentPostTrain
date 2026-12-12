"""Plot already completed authenticated summaries and actual recorded scalars."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/runs/completion-summary-figures-v1'
inputs = {}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    path = Path(path)
    if not path.is_absolute(): path = ROOT / path
    inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    return json.loads(path.read_text(encoding='utf8'))


summary = read('reports/completion_results.json')
for name, expected in summary['inputs_sha256'].items():
    if sha(ROOT / name) != expected: raise ValueError('assembled evidence changed')
OUT.mkdir(parents=True, exist_ok=False)
shutil.copyfile(Path(__file__), OUT / 'plot_agent_completion.executed.py')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
names = ['base', 'sft', 'dpo', 'grpo']
colors = ['#64748b', '#2563eb', '#16a34a', '#c67b15']
fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), layout='constrained')
for ax, title, key, denominator in zip(axes, ['Primary strict Pass@1', 'General anchors', 'No-tool diagnostic'], ['primary','anchors','no_tool'], [200,24,12]):
    rows = [summary['final_models'][name][key] for name in names]
    metrics = [row['overall']['strict_pass_at_1'] if key == 'primary' else row['accuracy'] if key == 'anchors' else row['strict_success'] for row in rows]
    if any(row['denominator'] != denominator for row in metrics): raise ValueError('incomplete plot denominator')
    bars = ax.bar([n.upper() if n != 'base' else 'Base' for n in names], [r['value'] for r in metrics], color=colors)
    ax.set_ylim(0, 1.12); ax.set_yticks([0,.25,.5,.75,1]); ax.set_title(title); ax.set_ylabel('Fraction of fixed tasks')
    ax.bar_label(bars, labels=[f"{r['numerator']}/{r['denominator']}" for r in metrics], padding=4)
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
fig.suptitle('Same frozen model protocol; separate task denominators', fontsize=13)
fig.savefig(OUT / 'four-model-comparison.png', dpi=180); plt.close(fig)

# Use the preserved TensorBoard scalar JSON, not manually transcribed values.
fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5), layout='constrained')
tags = [('train/loss','eval/loss','Sigmoid DPO loss'),
        ('train/rewards/margins','eval/rewards/margins','Reference-relative reward margin'),
        ('train/rewards/accuracies','eval/rewards/accuracies','Preference reward accuracy')]
for arm, color in zip(summary['dpo']['arms'], ['#2563eb', '#d97706']):
    run_path = ROOT / arm['run']; run = read(run_path)
    scalars_path = run_path.parent / 'tensorboard/scalars.json'
    if sha(scalars_path) != run['tensorboard']['scalars_sha256']: raise ValueError('TensorBoard scalar identity differs')
    scalars = read(scalars_path)
    for event_name, expected in scalars['events_sha256'].items():
        if sha(scalars_path.parent / event_name) != expected: raise ValueError('actual TensorBoard event changed')
        inputs[(scalars_path.parent / event_name).relative_to(ROOT).as_posix()] = expected
    for ax, (train_tag, eval_tag, title) in zip(axes, tags):
        for tag, style, label in [(train_tag, '-', 'train'), (eval_tag, '--', 'validation')]:
            points = [(r['step'],r['value']) for r in scalars['scalars'] if r['tag'] == tag]
            if not points: raise ValueError('missing actual scalar tag: ' + tag)
            if any(not math.isfinite(y) for x,y in points): raise ValueError('nonfinite real plot input')
            ax.plot([p[0] for p in points], [p[1] for p in points], style, marker='o', markersize=3.5,
                    color=color, label=f"beta={arm['beta']} {label}")
        ax.set_title(title); ax.set_xlabel('Actual optimizer update'); ax.grid(alpha=.2)
axes[0].legend(fontsize=7.7); axes[2].set_ylim(-.03,1.03)
fig.suptitle('Recorded DPO scalar points (no smoothing; beta scales rewards)', fontsize=13)
fig.savefig(OUT / 'dpo-curves.png', dpi=180); plt.close(fig)

grpo_dir = ROOT / 'reports/runs/completion-grpo-eight-steps-v1'
run = read(grpo_dir / 'run.json')
rows = [read(grpo_dir / 'rewards' / f'{i:05d}.json') for i in range(run['sampled_actions'])]
if len(rows) != run['group_count'] * 4: raise ValueError('four actual rewards per group required')
if any(not math.isfinite(r['reward']['total']) or not 0 <= r['reward']['total'] <= 1 for r in rows):
    raise ValueError('actual reward lies outside the declared plotted range')
groups = [rows[i:i+4] for i in range(0,len(rows),4)]
means = [sum(r['reward']['total'] for r in group)/4 for group in groups]
mins = [min(r['reward']['total'] for r in group) for group in groups]
maxs = [max(r['reward']['total'] for r in group) for group in groups]
fig, ax = plt.subplots(figsize=(8.4,4.7), layout='constrained')
xs = list(range(1,len(groups)+1))
ax.fill_between(xs,mins,maxs,alpha=.16,color='#7c3aed',label='Actual four-sample min/max')
ax.plot(xs,means,'o-',color='#7c3aed',label='Actual group mean reward')
ax.set_ylim(-.04,1.04); ax.set_xlabel('Actual sampled group (four actions each)');ax.set_ylabel('Weighted episode reward')
ax.set_title(f"GRPO: {run['optimizer_updates']} updates, {run['homogeneous_groups']}/{run['group_count']} homogeneous groups")
ax.grid(alpha=.2);ax.legend();fig.savefig(OUT/'grpo-rewards.png',dpi=180);plt.close(fig)
for name, expected in inputs.items():
    if sha(ROOT/name) != expected: raise ValueError('input changed while plotting')
record = {'schema_version':1,'status':'completed','created_at':datetime.now(timezone.utc).isoformat(),
          'scope':'CPU plotting of recorded completed model results, original TensorBoard event scalars and individual GRPO reward records; no new model experiment; lines join existing points without smoothing',
          'inputs_sha256':inputs, 'figures':{p.name:sha(p) for p in OUT.glob('*.png')},
          'limitations':['Distinct primary/anchor/no-tool denominators. DPO beta scales loss and rewards; do not select beta by comparing loss magnitudes.',
                         'Train and validation logging may average different sample units. GRPO group mean is not primary test Pass@1.']}
(OUT/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
print(json.dumps(record['figures'],indent=2))
