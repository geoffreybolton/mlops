from train.train import train_and_evaluate


def test_training_runs_and_gives_reasonable_accuracy(tmp_path):
    """
    End-to-end training sanity check.

    Trains a candidate model in a temporary directory and asserts that its
    accuracy falls in a reasonable range: better than random guessing and no
    higher than 1.0. This is intended as a smoke test, not a strict performance
    guarantee.
    """
    metrics = train_and_evaluate(output_dir=str(tmp_path))
    assert "accuracy" in metrics
    assert 0.5 < metrics["accuracy"] <= 1.0
