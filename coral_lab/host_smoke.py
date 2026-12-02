"""Run a small FP32 Flax model and write a host timing report and StableHLO."""

import argparse
import hashlib
import json
import os
import platform
import socket
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"),
                        help="Require this JAX backend. Defaults to the active JAX backend.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/host"))
    parser.add_argument("--train-step", action="store_true",
                        help="Apply one SGD update on a synthetic example before export.")
    parser.add_argument("--runs", type=int, default=30, help="Number of timed inferences.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    return args


def write_atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    args = parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import qwix  # noqa: F401 -- validate that the quantization package imports.

    class TinyCNN(nn.Module):
        @nn.compact
        def __call__(self, image):
            features = nn.Conv(features=8, kernel_size=(3, 3))(image)
            features = nn.relu(features).mean(axis=(1, 2))
            return nn.Dense(features=4)(features)

    device = jax.devices(args.backend)[0]
    shape = (1, 32, 32, 3)
    with jax.default_device(device):
        image = jnp.linspace(-1, 1, np.prod(shape), dtype=jnp.float32).reshape(shape)
        model = TinyCNN()
        params = model.init(jax.random.key(0), image)["params"]

        def predict(weights, example):
            return model.apply({"params": weights}, example)

        training = None
        if args.train_step:
            optimizer = optax.sgd(0.01)

            def loss(weights):
                logits = predict(weights, image)
                return optax.softmax_cross_entropy_with_integer_labels(
                    logits, jnp.array([1], dtype=jnp.int32)
                ).mean()

            @jax.jit
            def update(weights, state):
                current_loss, grads = jax.value_and_grad(loss)(weights)
                updates, _ = optimizer.update(grads, state, weights)
                return optax.apply_updates(weights, updates), current_loss

            params, loss_before = update(params, optimizer.init(params))
            before, after = float(loss_before), float(loss(params))
            if not (np.isfinite(before) and np.isfinite(after) and after < before):
                raise RuntimeError(f"Unexpected training loss: {before} -> {after}")
            training = {"steps": 1, "loss_before": before, "loss_after": after}

        reference = np.asarray(predict(params, image))
        lowered = jax.jit(lambda example: predict(params, example)).lower(image)
        stablehlo = str(lowered.compiler_ir(dialect="stablehlo")).encode("utf-8")
        if b"stablehlo.convolution" not in stablehlo:
            raise RuntimeError("Expected a convolution in the exported StableHLO")
        inference = lowered.compile()
        image.block_until_ready()
        for _ in range(5):
            prediction = inference(image).block_until_ready()
        if prediction.shape != (1, 4) or not np.isfinite(np.asarray(prediction)).all():
            raise RuntimeError("Unexpected inference output")
        np.testing.assert_allclose(np.asarray(prediction), reference, rtol=1e-4, atol=1e-5)
        durations_ms = []
        for _ in range(args.runs):
            start = time.perf_counter_ns()
            inference(image).block_until_ready()
            durations_ms.append((time.perf_counter_ns() - start) / 1_000_000)

    digest = hashlib.sha256(stablehlo).hexdigest()
    model_file = f"tiny-cnn-{digest[:16]}.mlir"
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("jax", "jaxlib", "flax", "optax", "qwix")},
        "backend": device.platform,
        "device_kind": device.device_kind,
        "device": str(device),
        "model": "TinyCNN",
        "input": {"layout": "NHWC", "shape": list(shape), "dtype": "float32", "source": "linspace"},
        "parameter_seed": 0,
        "training": training,
        "stablehlo": {"file": model_file, "sha256": digest},
        "latency_ms": {
            "measurement": "warm batch-1 host dispatch through device synchronization",
            "warmup_runs": 5,
            "runs": args.runs,
            "median": float(np.median(durations_ms)),
            "p95": float(np.percentile(durations_ms, 95)),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(args.output_dir / model_file, stablehlo)
    report_path = args.output_dir / "baseline.json"
    write_atomic(report_path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"{device.platform} | {device.device_kind} | "
          f"median {report['latency_ms']['median']:.3f} ms | {report_path}")


if __name__ == "__main__":
    main()
