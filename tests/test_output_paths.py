"""A fresh clone has no models/ or rewards/ folder (both are git-ignored), so training has to create them."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(os.path.join(ROOT, 'rl_files'))

import env_config


def test_output_path_creates_the_missing_folder(tmp_path):
    path = env_config.output_path(tmp_path, 'models', 'run.pt')
    with open(path, 'wb') as f:          # what torch.save and np.savez do
        f.write(b'x')
    assert os.path.exists(tmp_path / 'models' / 'run.pt')


def test_output_path_keeps_existing_files(tmp_path):
    first = env_config.output_path(tmp_path, 'rewards', 'a.npz')
    open(first, 'w').close()
    env_config.output_path(tmp_path, 'rewards', 'b.npz')
    assert os.path.exists(first)


def test_training_script_saves_only_through_output_path():
    source = open(os.path.join(ROOT, 'rl_files', 'actor_critic.py'), encoding='utf-8').read()
    code = [line for line in source.splitlines() if not line.lstrip().startswith('#')]
    assert not [line for line in code if '/models/' in line or '/rewards/' in line]
