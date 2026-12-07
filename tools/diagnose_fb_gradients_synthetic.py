"""Reproduce controlled CPU sweeps using the audit checkpoint diagnostic code."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from diagnose_fb_gradients import FBAgent, ModelConfig, TrainConfig, diagnose_batch, parameter_groups, write_results


def synthetic_case(seed, case, value):
    n = int(value) if case == 'batch_size' else 128
    d = int(value) if case == 'latent_dim' else 32
    torch.manual_seed(seed)
    model = ModelConfig(state_dim=64, action_dim=26, latent_dim=d, hidden_dim=64, num_forward_networks=1,
                        observation_profile='vision_proprio_v1', separate_actor_fusion=True,
                        vision=dict(backbone='mock', feature_dim=48, projection_dim=16, embedding_dim=64))
    cfg = TrainConfig(discount=value if case == 'discount' else .993322,
                      orthonormalization_coefficient=value if case == 'ortho_coef' else 1.)
    agent = FBAgent(model, cfg)
    generator = torch.Generator().manual_seed(seed + 700)
    proprio = torch.randn(512, 116, generator=generator)
    features = [torch.randn(512, 48, generator=generator) for _ in range(3)]
    scale = value if case == 'feature_scale' else 1.
    obs = {'proprio': proprio[:n], **{f'features/{c}': scale * x[:n] for c, x in zip(model.vision['cameras'], features)}}
    nxt = {'proprio': proprio[:n] + .05, **{f'features/{c}': scale * (x[:n] + .05)
                                           for c, x in zip(model.vision['cameras'], features)}}
    batch = dict(observation=obs, next_observation=nxt, action=torch.randn(512, 26, generator=generator)[:n].tanh(),
                 duration=torch.full((n,), 1/15), terminated=torch.zeros(n, dtype=torch.bool))
    # Deliberate target lag makes the residual meaningful even with small state differences.
    with torch.no_grad():
        agent.target_fusion.fuse[-1].bias.add_(.15)
        f_scale = value if case == 'forward_scale' else 1.
        b_scale = value if case == 'backward_scale' else 1.
        for layer, mul in ((agent.model.forwards[0][-1], f_scale), (agent.target_F[0][-1], f_scale),
                           (agent.model.backward[-1], b_scale), (agent.target_B[-1], b_scale)):
            layer.weight.mul_(mul)
            layer.bias.mul_(mul)
    compare = case == 'baseline'
    return diagnose_batch(agent, batch, 1/15, parameter_groups(agent),
                          [0., .1, 10.] if compare else [], [.01, 1., 100.] if compare else [], activations=True)


def adam_history():
    """Hold direction and scale fixed across history, then change scale for one step."""
    rows = []
    for past_scale in (.01, 1., 100.):
        p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        opt = torch.optim.Adam([p], lr=1e-3)
        direction = torch.tensor([1., .1], dtype=p.dtype)
        for _ in range(500):
            p.grad = direction * past_scale
            opt.step()
        old = p.detach().clone()
        state = copy.deepcopy(opt.state_dict())
        for scale in (.01, 1., 100.):
            with torch.no_grad():
                p.copy_(old)
            opt.load_state_dict(copy.deepcopy(state))
            p.grad = direction * scale
            opt.step()
            rows.append(dict(history_scale=past_scale, current_scale=scale, delta=float((p.detach()-old).norm())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sweeps = dict(baseline=[1.], batch_size=[32, 64, 128, 256, 512], latent_dim=[8, 16, 32, 64, 128],
                  forward_scale=[.25, 1., 4., 16.], backward_scale=[.25, 1., 4., 16.],
                  discount=[0., .9, .99, .993322, .9999], ortho_coef=[0., .1, 1., 10.],
                  feature_scale=[.01, .1, 1., 10., 100.])
    rows = []
    for case, values in sweeps.items():
        for value in values:
            for seed in range(10, 15):
                rows.append(dict(case=case, value=value, seed=seed, **synthetic_case(seed, case, value)))
    write_results(args.output, dict(torch_version=str(torch.__version__), device='cpu', sweeps=sweeps,
                                    adam_history=adam_history()), rows)
    keys = ['gradient/total/fb', 'gradient/total/fusion', 'gradient/off_diagonal/fb',
            'gradient/orthogonality/fb', 'residual/off/rms']
    print('case,value,' + ','.join(keys))
    for case, values in sweeps.items():
        for value in values:
            entries = [row for row in rows if row['case'] == case and row['value'] == value]
            medians = [np.median([row[key] for row in entries]) for key in keys]
            print(f'{case},{value},' + ','.join(f'{v:.5g}' for v in medians))


if __name__ == '__main__':
    main()
