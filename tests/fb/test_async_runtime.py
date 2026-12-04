"""Exercise clock edges and in-flight ownership with a real thread and synthetic ROS inputs."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from bfm.contracts.vision import CAMERAS, PROPRIO_JOINTS
from bfm.fb.async_runtime import AsyncEvaluation, CLOCK_TIMEOUT_S
from bfm.fb.evaluation import RolloutLogger
from bfm.fb.runtime import validate_ros_config
from bfm.sharpa_runtime import VisualObservationBuffer
from tools import run_policy_ros
from test_decoupled_v4 import decoupled
from test_sharpa import source

ROOT = Path(__file__).resolve().parents[2]
FIRST = 66_666_667
SECOND = 133_333_333


class Runtime:
    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.threads = []
        self.observations = []
        self.action = torch.zeros(26)

    def require_decoupled(self):
        pass

    def act(self, observation):
        self.threads.append(get_ident())
        self.observations.append(observation)
        self.started.set()
        assert self.release.wait(10), 'worker gate timed out'
        if isinstance(self.action, Exception):
            raise self.action
        return self.action


def receive(buffer, now, pixel=0):
    joints = SimpleNamespace(name=list(PROPRIO_JOINTS), position=[0.]*58, velocity=[0.]*58)
    buffer.receive('joints', joints, now)
    image = np.full((2, 3, 3), pixel, dtype=np.uint8)
    for camera in CAMERAS:
        buffer.receive(camera, image, now)
    return joints, image


@pytest.fixture
def setup_run(tmp_path):
    runs = []

    def make(mode='closed-loop', maximum=4, warmup=0, runtime=None, start=True):
        runtime = runtime or Runtime()
        wall = [1.]
        buffer = VisualObservationBuffer(2., CAMERAS, .1)
        if start:
            receive(buffer, wall[0])
        logger = RolloutLogger(tmp_path/str(len(runs)), mode=mode, checkpoint='checkpoint', task_z='z')
        ev = AsyncEvaluation(runtime, buffer, logger, mode=mode, max_policy_steps=maximum,
                             warmup_ticks=warmup, control_contract_version=4,
                             control_architecture='decoupled_teleoperation_v1', clock=lambda: wall[0])
        sent = []
        def advance(ns, check=lambda: None):
            def publish(action):
                sent.append((ns, action.copy(), get_ident()))
            ev.advance(ns, publish, check, lambda physical: physical)
        runs.append((ev, runtime))
        advance(0)
        return ev, runtime, wall, sent, advance

    yield make
    for ev, runtime in runs:
        if isinstance(runtime, Runtime):
            runtime.release.set()
        ev.close('test_complete')


def logs(ev):
    directory = ev.logger.directory
    rows = [json.loads(line) for line in (directory/'ticks.jsonl').read_text().splitlines()]
    summary = json.loads((directory/'summary.json').read_text())
    assert len(rows) == summary['total_policy_steps'] == summary['scheduler_deadlines']
    assert summary['submitted_requests'] == summary['completed_requests']
    assert summary['published_policy_steps'] == sum(row['published'] for row in rows)
    return sorted(rows, key=lambda row: row['policy_step']), summary


@pytest.mark.parametrize('yaml_mode,cli,expected', [
    (None, [], 'synchronous'), ('synchronous', [], 'synchronous'),
    ('asynchronous', [], 'asynchronous'), ('asynchronous', ['--runtime-mode', 'synchronous'], 'synchronous'),
    ('synchronous', ['--runtime-mode', 'asynchronous'], 'asynchronous')])
def test_runtime_mode(tmp_path, monkeypatch, yaml_mode, cli, expected):
    cfg = yaml.safe_load((ROOT/'configs/runtime/isaac_ros2.yaml').read_text())
    if yaml_mode is None:
        del cfg['runtime_mode']
    else:
        cfg['runtime_mode'] = yaml_mode
    path = tmp_path/'cfg.yaml'
    path.write_text(yaml.safe_dump(cfg))
    def inspect(config):
        validate_ros_config(config)
        assert config.get('runtime_mode', 'synchronous') == expected
        raise RuntimeError('inspected configuration')
    monkeypatch.setattr('bfm.fb.runtime.validate_ros_config', inspect)
    monkeypatch.setattr(sys, 'argv', ['run_policy_ros', '--mode', 'shadow', '--config', str(path), *cli])
    with pytest.raises(RuntimeError, match='inspected configuration'):
        run_policy_ros.main()


def test_unsupported_configuration(monkeypatch):
    cfg = yaml.safe_load((ROOT/'configs/runtime/isaac_ros2.yaml').read_text())
    for mode in (None, True, 'threaded'):
        with pytest.raises(ValueError, match='runtime_mode'):
            validate_ros_config(dict(cfg, runtime_mode=mode))
    for version, architecture in [(3, None), (4, 'executor_v1')]:
        with pytest.raises(ValueError, match='decoupled'):
            validate_ros_config(dict(cfg, runtime_mode='asynchronous', control_architecture=architecture,
                                     control_contract_version=version))
    monkeypatch.setattr(sys, 'argv', ['run_policy_ros', '--runtime-mode', 'typo'])
    with pytest.raises(SystemExit) as exc:
        run_policy_ros.main()
    assert exc.value.code == 2


def test_atomic_snapshot_and_short_lock(monkeypatch):
    buffer = VisualObservationBuffer(2., CAMERAS, .1)
    joints, image = receive(buffer, 1., 10)
    image.fill(11)
    joints.position[0] = 12
    from bfm.contracts import vision
    original = vision.proprioception
    in_snapshot, release = Event(), Event()
    def blocked(*args):
        in_snapshot.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(vision, 'proprioception', blocked)
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(buffer.capture, 1., request_id=5, simulation_ns=23, generation=2)
        assert in_snapshot.wait(5)
        try:
            pool.submit(receive, buffer, 1.1, 22).result(5)
        finally:
            release.set()
        snapshot = pending.result(5)
    assert (snapshot.request_id, snapshot.simulation_ns, snapshot.generation) == (5, 23, 2)
    assert set(snapshot.receive_times.values()) == {1.}
    assert np.all(snapshot.observation['proprio'] == 0)
    for c in CAMERAS:
        assert np.all(snapshot.observation[c] == 10)
        with pytest.raises(ValueError):
            snapshot.observation[c][:] = 1
    with pytest.raises(TypeError):
        snapshot.receive_times['head'] = 2
    assert buffer.snapshot(1.1)['head'].max() == 22


def test_blocked_inference_busy_and_clock_jump(setup_run):
    ev, runtime, wall, sent, advance = setup_run(maximum=4)
    advance(FIRST)
    assert runtime.started.wait(5)
    wall[0] += .02
    receive(ev.buffer, wall[0], 23)
    advance(SECOND)
    advance(400_000_000)
    assert len(runtime.threads) == 1
    assert runtime.observations[0]['head'].max() == 0
    runtime.release.set()
    ev.future.result(5)
    advance(410_000_000)
    advance(466_666_667)
    ev.future.result(5)
    advance(483_333_333)
    advance(500_000_000)
    ev.close('other')
    rows, summary = logs(ev)
    assert [r['publication_status'] for r in rows] == ['expired', 'busy', 'busy', 'published']
    assert summary['busy_deadlines'] == 2 and summary['coalesced_clock_periods'] == 3
    assert summary['expired_results'] == 1 and summary['termination_reason'] == 'max_policy_steps'
    assert len(sent) == 1 and runtime.observations[1]['head'].max() == 23
    assert runtime.threads == [runtime.threads[0]]*2 and sent[0][2] == get_ident() != runtime.threads[0]
    assert summary['effective_publication_hz_sim'] == pytest.approx(1e9/483_333_333)


@pytest.mark.parametrize('mode', ['shadow', 'closed-loop'])
def test_warmup_startup_final_drain_and_single_consumption(setup_run, mode):
    ev, runtime, wall, sent, advance = setup_run(start=False, maximum=3, warmup=1, mode=mode)
    advance(FIRST)
    receive(ev.buffer, 1.)
    runtime.release.set()
    advance(SECOND)
    ev.future.result(5)
    advance(SECOND)  # Duplicate clock cannot consume even a completed result.
    assert ev.ready == 0
    def forbidden():
        pytest.fail('warmup or shadow checked authority')
    advance(150_000_000, forbidden)
    advance(200_000_000)
    ev.future.result(5)
    wall[0] += .01
    advance(216_666_667, forbidden if mode == 'shadow' else lambda: None)
    advance(240_000_000)
    assert ev.stopped and len(sent) == int(mode == 'closed-loop')
    ev.close('done')
    rows, summary = logs(ev)
    assert [r['publication_status'] for r in rows] == ['waiting', 'warmup', 'shadow' if mode=='shadow' else 'published']
    assert summary['warmup_steps'] == summary['invalid_stale_observations'] == 1
    assert rows[1]['request_id'] != rows[2]['request_id']
    assert rows[2]['result_delay_sim_s'] == pytest.approx(.016666667)
    if sent:
        assert rows[2]['publication_simulation_ns'] == sent[0][0]
        assert rows[2]['original_ages_at_publication_s']['head'] == pytest.approx(.01)
        assert rows[2]['end_to_end_wall_s'] == pytest.approx(.01)


def test_no_burst_after_late_result(setup_run):
    ev, runtime, _, sent, advance = setup_run(maximum=2)
    runtime.release.set()
    advance(FIRST)
    ev.future.result(5)
    advance(SECOND)  # Late first action, also the second request's deadline.
    ev.future.result(5)
    advance(150_000_000)
    advance(199_999_998)
    assert len(sent) == 1
    advance(200_000_000)
    assert [s[0] for s in sent] == [SECOND, 200_000_000]


@pytest.mark.parametrize('fault', ['stale_original', 'future', 'skew', 'nan', 'bounds', 'shape',
                                   'competing', 'stale_during_authority'])
def test_safety_gates(setup_run, fault):
    ev, runtime, wall, sent, advance = setup_run()
    if fault == 'stale_original':
        # Capture near the freshness limit, then receive newer frames during inference.
        wall[0] = 2.9
    if fault == 'future':
        receive(ev.buffer, 1.1)
    if fault == 'skew':
        ev.buffer.receive('head', np.zeros((2,3,3), np.uint8), 1.2)
        wall[0] = 1.2
    runtime.release.set()
    runtime.action = {'nan': torch.full((26,), torch.nan), 'shape': torch.zeros(1,26),
                      'bounds': torch.full((26,), 1.1)}.get(fault, torch.zeros(26))
    def check():
        if fault == 'competing':
            raise RuntimeError('competing publisher')
        if fault == 'stale_during_authority':
            wall[0] += .15
    if fault == 'stale_during_authority':
        wall[0] = 2.9
    with pytest.raises((ValueError, RuntimeError)):
        advance(FIRST)
        ev.future.result(5)
        if fault == 'stale_original':
            wall[0] = 3.01
            receive(ev.buffer, wall[0])
        advance(83_333_333, check)
    ev.close('done')
    rows, summary = logs(ev)
    assert not sent and rows[0]['publication_status'] == 'failed'
    if fault == 'stale_original':
        assert rows[0]['original_ages_at_decision_s']['head'] > 2
        assert rows[0]['current_stream_ages_s']['head'] == 0
    assert summary['invalid_stale_observations'] == int(fault in ['future','skew','stale_original','stale_during_authority'])


@pytest.mark.parametrize('reason', ['simulation_reset', 'clock_progress_timeout', 'keyboard_interrupt', 'shutdown'])
def test_shutdown_joins_and_discards(setup_run, reason):
    ev, runtime, wall, sent, advance = setup_run()
    advance(FIRST)
    assert runtime.started.wait(5)
    if reason == 'simulation_reset':
        advance(0)
    elif reason == 'clock_progress_timeout':
        wall[0] += CLOCK_TIMEOUT_S
        advance(83_333_333)  # Resuming before the next timer callback also detects the gap.
    else:
        ev.stop(reason)
    advance(150_000_000)
    runtime.release.set()
    ev.close(reason)
    ev.close('again')
    assert ev.generation == 2 and not sent
    rows, summary = logs(ev)
    assert rows[0]['publication_status'] == 'discarded' and rows[0]['discard_reason'] == reason
    assert summary['termination_reason'] == reason and summary['discarded_results'] == 1
    assert all(not thread.is_alive() for thread in ev.executor._threads)


def test_no_clock_and_worker_failure_while_paused(setup_run):
    ev, _, wall, _, _ = setup_run()
    wall[0] += CLOCK_TIMEOUT_S
    ev.watchdog()
    assert ev.stopped and ev.reason == 'clock_progress_timeout'
    ev, runtime, _, sent, advance = setup_run()
    runtime.action = ValueError('invalid backbone features')
    runtime.release.set()
    advance(FIRST)
    ev.future.result(5)
    with pytest.raises(RuntimeError, match='worker failed') as exc:
        ev.watchdog()  # No advancing clock.
    assert isinstance(exc.value.__cause__, ValueError)
    ev.close('done')
    rows, summary = logs(ev)
    assert not sent and summary['worker_exceptions'] == 1
    assert 'invalid backbone features' in rows[0]['error']


def test_last_deadline_slow_request_expires_without_extra_steps(setup_run):
    ev, runtime, _, sent, advance = setup_run(maximum=1)
    advance(FIRST)
    assert runtime.started.wait(5)
    advance(SECOND+1)
    assert ev.stopped and not sent
    runtime.release.set()
    ev.close('end')
    rows, summary = logs(ev)
    assert len(rows) == 1 and rows[0]['publication_status'] == 'expired'
    assert summary['expired_results'] == 1 and summary['termination_reason'] == 'max_policy_steps'


def test_previous_generation_rejected_even_if_result_is_ready(setup_run):
    ev, runtime, _, sent, advance = setup_run()
    runtime.release.set()
    advance(FIRST)
    ev.future.result(5)
    ev.generation += 1
    advance(83_333_333)
    ev.close('test')
    rows, summary = logs(ev)
    assert rows[0]['publication_status'] == 'discarded' and not sent
    assert summary['discarded_results'] == 1


def test_cpu_checkpoint_bound_policy_on_worker(setup_run, tmp_path, decoupled):
    from test_decoupled_v4 import dataset
    from test_vision import mock_config
    from bfm.fb.trainer import train
    from bfm.fb.latents import episode_embeddings, save_task
    from bfm.fb.runtime import VisualRuntime

    _, manifest = dataset(tmp_path/'converted', decoupled)
    checkpoint = train(dict(dataset_schema='sharpa_decoupled_v4', allow_sampled_control_approximation=True,
                            observation_profile='vision_proprio_v1', dataset_manifest=str(manifest),
                            output_dir=str(tmp_path/'checkpoint'), batch_size=2, training_steps=1,
                            checkpoint_interval=1, reference_count=2, vision=mock_config(),
                            model=dict(hidden_dim=16, latent_dim=4), train=dict(discount=.993322)))
    runtime = VisualRuntime(checkpoint, device='cpu', profile=True)
    task = tmp_path/'task.pt'
    save_task(runtime, episode_embeddings(runtime, manifest, 3), task)
    runtime.load_task(task, require_bound=True)
    ev, _, _, sent, advance = setup_run(runtime=runtime, maximum=1)
    expected = ev.safety.normalizer.physical(runtime.act(ev.buffer.snapshot(1.))).numpy()
    advance(FIRST)
    ev.future.result(10)
    advance(83_333_333)
    ev.close('test')
    rows, summary = logs(ev)
    np.testing.assert_allclose(sent[0][1], expected, rtol=0, atol=1e-6)
    assert summary['published_policy_steps'] == 1
    assert rows[0]['vision_backbone_latency_s'] >= 0


@pytest.mark.parametrize('interrupt', [False, True])
def test_ros_entrypoint_with_mock_executor(tmp_path, monkeypatch, interrupt):
    """Drive the actual subscriptions, direct bridge message and try/finally without DDS."""
    from types import ModuleType
    import bfm.fb.runtime
    from bfm.contracts.sharpa import JOINTS

    def module(name, **items):
        mod = ModuleType(name)
        mod.__dict__.update(items)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class Action:
        def __init__(self):
            self.header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0))
            self.producer_session_id, self.action_id = '', 0

    runtime = Runtime()
    monkeypatch.setattr(bfm.fb.runtime, 'VisualRuntime', lambda *args, **kwargs: runtime)
    runtime.require_decoupled = lambda hz=60: None
    runtime.load_task = lambda task, require_bound: require_bound or pytest.fail('unbound task')
    cfg = yaml.safe_load((ROOT/'configs/runtime/isaac_ros2.yaml').read_text())
    cfg['logging']['output_root'] = str(tmp_path/'logs')
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    sent, cleanup, callbacks = [], [], {}

    class Node:
        def __init__(self, *args, **kwargs):
            pass

        def create_publisher(self, msg, topic, depth):
            assert topic == '/bfm/action'
            return SimpleNamespace(publish=sent.append)

        def create_subscription(self, msg, topic, callback, qos):
            callbacks[topic] = callback

        def create_timer(self, period, callback, clock):
            assert period == .05 and clock.clock_type == 'steady'

        def get_publishers_info_by_topic(self, topic):
            return [SimpleNamespace(node_name=self.get_name(), node_namespace=self.get_namespace())]

        def get_name(self):
            return 'bfm_visual_runtime'

        def get_namespace(self):
            return '/'

        def destroy_node(self):
            assert self.evaluation.logger.closed
            assert all(not t.is_alive() for t in self.evaluation.executor._threads)
            cleanup.append('destroy')

    def spin(node):
        def clock(ns):
            callbacks['/clock'](SimpleNamespace(clock=SimpleNamespace(sec=0, nanosec=ns)))
        joint = SimpleNamespace(name=list(PROPRIO_JOINTS), position=[0.]*58, velocity=[0.]*58)
        callbacks[cfg['joint_topic']](joint)
        img = SimpleNamespace(encoding='rgb8', height=2, width=2, step=6, is_bigendian=0, data=bytes(12))
        for topic in cfg['camera_topics'].values():
            callbacks[topic](img)
        clock(0)
        clock(FIRST)
        assert runtime.started.wait(5)
        try:
            callbacks[cfg['camera_topics']['head']](img)
            clock(FIRST)
            assert not sent
            if interrupt:
                raise KeyboardInterrupt()
        finally:
            runtime.release.set()
        node.evaluation.future.result(5)
        clock(83_333_333)

    module('rclpy', init=lambda: None, ok=lambda: True, spin_once=spin, shutdown=lambda: cleanup.append('shutdown'))
    module('rclpy.executors', ExternalShutdownException=type('ExternalShutdown', (Exception,), {}))
    module('rclpy.node', Node=Node)
    module('rclpy.parameter', Parameter=lambda *args, **kwargs: None)
    module('rclpy.qos', QoSProfile=SimpleNamespace, ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=0))
    module('rclpy.clock', Clock=SimpleNamespace)
    module('rclpy.clock_type', ClockType=SimpleNamespace(STEADY_TIME='steady'))
    module('sensor_msgs.msg', Image=object, JointState=object)
    module('dynamic_biped.msg', BfmAction=Action, RobotHandPosition=object)
    module('rosgraph_msgs.msg', Clock=object)
    monkeypatch.setattr(sys, 'argv', ['run_policy_ros', '--config', str(path), '--runtime-mode', 'asynchronous',
                                     '--mode', 'closed-loop', '--max-policy-steps', '1', '--warmup-ticks', '0',
                                     '--checkpoint', 'model.pt', '--task-z', 'z.pt'])
    run_policy_ros.main()
    summary = json.loads(next((tmp_path/'logs').glob('*/summary.json')).read_text())
    assert cleanup == ['destroy', 'shutdown']
    assert summary['published_policy_steps'] == len(sent) == int(not interrupt)
    if interrupt:
        assert summary['termination_reason'] == 'keyboard_interrupt' and summary['discarded_results'] == 1
    else:
        assert sent[0].header.stamp.nanosec == 83_333_333
        assert sent[0].producer_session_id == summary['producer_session_id'] and sent[0].action_id == 1
        assert sent[0].left_arm_joint_names == list(JOINTS['left'])


def test_expiration_uses_nominal_deadline_despite_late_clock_sample(setup_run):
    ev, runtime, _, sent, advance = setup_run(maximum=1)
    runtime.release.set()
    advance(90_000_000)
    ev.future.result(5)
    advance(140_000_000)
    ev.close('done')
    rows, summary = logs(ev)
    assert not sent and rows[0]['result_delay_sim_s'] == pytest.approx(.05)
    assert summary['expired_results'] == 1


def test_failure_on_next_deadline_accounts_for_both_steps(setup_run):
    ev, runtime, _, sent, advance = setup_run()
    runtime.action = torch.full((26,), 1.0000005)
    runtime.release.set()
    advance(FIRST)
    ev.future.result(5)
    with pytest.raises(ValueError, match='normalized'):
        advance(SECOND)
    ev.close('done')
    rows, summary = logs(ev)
    assert not sent and [r['publication_status'] for r in rows] == ['failed', 'stopped_before_submission']
    assert summary['scheduler_deadlines'] == 2 and summary['invalid_stale_observations'] == 0


def test_worker_error_during_shutdown_is_logged_and_propagated(setup_run):
    ev, runtime, _, sent, advance = setup_run()
    runtime.action = ValueError('bad input')
    advance(FIRST)
    assert runtime.started.wait(5)
    ev.stop('shutdown')
    runtime.release.set()
    with pytest.raises(RuntimeError, match='during shutdown') as caught:
        ev.close('shutdown')
    assert isinstance(caught.value.__cause__, ValueError) and not sent
    rows, summary = logs(ev)
    assert rows[0]['publication_status'] == 'discarded'
    assert 'bad input' in rows[0]['error'] and summary['worker_exceptions'] == 1
