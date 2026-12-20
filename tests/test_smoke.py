import jax


def test_jax_runs() -> None:
    assert len(jax.devices()) >= 1
