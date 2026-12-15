from pathlib import Path
import importlib.util


def test_comparison_runner_has_four_policies():
    module_path=Path(__file__).resolve().parents[1]/'scripts/full_rl_run.py'
    content=module_path.read_text()
    assert "'wait'" in content
    assert "'random_legal'" in content
    assert "'q_learning'" in content
    assert "'masked_ppo'" in content


def test_train_runner_compiles():
    file=Path(__file__).resolve().parents[1]/'scripts/full_rl_run.py'
    compile(file.read_text(),str(file),'exec')
