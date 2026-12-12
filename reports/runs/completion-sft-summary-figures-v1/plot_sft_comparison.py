"""Render original scalar observations with compact, uncropped titles."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from agentposttrain.completion_evidence import write_json, now
from agentposttrain.model_assets import sha256

tick = time.perf_counter()
folder = ROOT / 'reports/runs/completion-sft-summary-figures-v1'
folder.mkdir(exist_ok=False)
shutil.copyfile(__file__, folder / 'plot_sft_comparison.py')
selection_path = ROOT / 'reports/runs/completion-sft-selection-v1/run.json'
selection = json.loads(selection_path.read_text(encoding='utf8'))
assert selection['status'] == 'completed' and selection['source_unchanged'] and selection['exit_code'] == 0
bound = []
series = []
for candidate in selection['candidates']:
    run_path = Path(candidate['training_run'])
    assert sha256(run_path) == candidate['run_sha256']
    relative = run_path.relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', '9b3bc20d02ac92d4079de94085e372c448129c0d:' + relative], cwd=ROOT) == run_path.read_bytes()
    run = json.loads(run_path.read_text(encoding='utf8'))
    state_path = run_path.parent / 'trainer_state.json'
    assert sha256(state_path) == run['checkpoint_files_sha256']['trainer_state.json']
    state = json.loads(state_path.read_text(encoding='utf8'))
    assert state['global_step'] == 6
    train = [(row['step'], row['loss']) for row in state['log_history'] if 'loss' in row]
    validation = [(row['step'], row['eval_loss']) for row in state['log_history'] if 'eval_loss' in row]
    assert [x for x, _ in train] == [1, 2, 3, 4, 5, 6]
    assert [x for x, _ in validation] == [3, 6]
    series.append({'name': f"rank {candidate['rank']}, lr {candidate['learning_rate']:g}",
                   'train': train, 'validation': validation})
    bound.append({'run': relative, 'run_sha256': sha256(run_path),
                  'trainer_state_sha256': sha256(state_path)})

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
for item in series:
    for axis, key in zip(axes, ['train', 'validation']):
        values = item[key]
        axis.plot([x for x, _ in values], [y for _, y in values], marker='o', label=item['name'])
axes[0].set(title='SFT training observations', xlabel='Optimizer update', ylabel='Token-normalized training loss')
axes[0].set_xticks([1, 2, 3, 4, 5, 6])
axes[1].set(title='SFT validation observations', xlabel='Optimizer update', ylabel='Mean per-sequence causal CE')
axes[1].set_xticks([3, 6])
for axis in axes:
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
fig.suptitle('Four fixed arms: 24 train rows, 16 validation rows, 2 epochs', fontsize=12)
figure = folder / 'sft-comparison.png'
fig.savefig(figure, dpi=160)
plt.close(fig)
write_json(folder / 'run.json', {
    'status': 'completed', 'exit_code': 0, 'recorded_at': now(),
    'wall_seconds': time.perf_counter() - tick,
    'evidence_commit': '9b3bc20d02ac92d4079de94085e372c448129c0d',
    'selection_sha256': sha256(selection_path), 'inputs': bound,
    'series': series,
    'scope': 'CPU rendering of actual original scalar observations; no model calls or retraining',
    'interpolation_note': 'Straight lines only connect measured points; no smoothing, extra observations or extrapolation.',
    'normalization_note': 'Training and validation losses have different averaging units. Low teacher-forcing CE is not task success.',
    'original_figures_preserved': True,
    'artifacts_sha256': {p.name: sha256(p) for p in folder.iterdir() if p.is_file()},
})
print(folder)
