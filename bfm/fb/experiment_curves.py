"""Standalone plots from recorded metric logs."""
import json

from .spectral_utils import lines

CURVES = {
    'fb_losses': ('fb_loss', 'fb_td_loss', 'fb_diagonal_loss', 'fb_off_diagonal_loss',
                  'backward_orthogonality_loss'),
    'actor_loss': ('actor_loss',),
    'gradient_norms': ('gradient_norm', 'actor_gradient_norm'),
    'validation_actions': ('normalized_action_mse', 'normalized_action_mae'),
    'validation_groups': ('left_arm_mae', 'right_arm_mae', 'left_hand_mae', 'right_hand_mae'),
}


def plot_curves(run, output, best_step):
    output.mkdir(parents=True, exist_ok=True)
    generated = []
    for prefix, filename in (('', 'metrics.jsonl'), ('validation_', 'validation_metrics.jsonl')):
        path = run / filename
        if not path.is_file():
            continue
        records = {}
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                records[row['step']] = row
        for name, metrics in CURVES.items():
            if name.startswith('validation_') != bool(prefix):
                continue
            steps = sorted(step for step, row in records.items() if all(key in row for key in metrics))
            if steps:
                target = output / f'{name}.svg'
                series = [(key, [records[step][key] for step in steps]) for key in metrics]
                lines(target, steps, series, f'{name.replace("_", " ")} · training step',
                      marker=best_step, legend=True)
                generated.append(target)
    return generated
