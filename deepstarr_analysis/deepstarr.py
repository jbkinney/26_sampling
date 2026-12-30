"""Compute WT-specific ISMs or evaluate saved draws with DeepSTARR."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from study import (
    LENGTH,
    DISTANCES,
    checked_input,
    digest,
    metadata,
    require,
    save_npz,
    tasks,
    write_json,
)


def load_model(assets, device):
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.config.set_soft_device_placement(False)
    if device == "GPU":
        devices = tf.config.list_physical_devices("GPU")
        require(devices, "No GPU available. Choose --device CPU to use a CPU.")
        tf.config.set_visible_devices(devices[:1], "GPU")
        tf.config.experimental.set_memory_growth(devices[0], True)
    else:
        tf.config.set_visible_devices([], "GPU")
    config = checked_input(assets / "deepstarr.model.json")
    weights = checked_input(assets / "deepstarr.model.h5")
    with tf.device(f"/{device}:0"):
        model = tf.keras.models.model_from_json(
            config.read_text(), custom_objects={"Functional": tf.keras.Model}
        )
        model.load_weights(weights)
    require(
        model.input_shape == (None, LENGTH, 4)
        and list(model.output_names) == ["Dense_Dev", "Dense_Hk"],
        "Unexpected DeepSTARR model",
    )
    return model


def singles(ref):
    positions, alts = np.where(ref[:, None] != np.arange(4))
    x = np.tile(ref, (1 + len(alts), 1))
    x[np.arange(1, len(x)), positions] = alts
    return x


def predict(model, x, device):
    result = []
    for start in range(0, len(x), 512):
        encoded = np.eye(4, dtype=np.float32)[x[start : start + 512]]
        with tf.device(f"/{device}:0"):
            dev = model(tf.convert_to_tensor(encoded), training=False)[0]
        require(f"{device}:0" in dev.device, "Unexpected inference device")
        result.append(dev.numpy().ravel())
    values = np.concatenate(result)
    require(np.isfinite(values).all() and len(values) == len(x), "Invalid Dev scores")
    return values


def fit_ism(model, ref, device):
    x = singles(ref)
    y = predict(model, x, device).astype(float)
    effects = np.zeros((LENGTH, 4))
    effects[ref[:, None] != np.arange(4)] = y[1:] - y[0]
    centered = effects - effects.mean(axis=1, keepdims=True)
    sigma = np.sqrt(np.square(centered).sum() / 4)
    require(sigma > 0, "Constant single-mutant response")
    theta = centered / sigma
    mu = y[0] + effects.mean(axis=1).sum()
    np.testing.assert_allclose(
        mu + sigma * theta[np.arange(LENGTH), x].sum(axis=1), y, atol=1e-9, rtol=0
    )
    with tf.device(f"/{device}:0"):
        wt = tf.convert_to_tensor(np.eye(4, dtype=np.float32)[ref[None, :]])
        with tf.GradientTape() as tape:
            tape.watch(wt)
            dev = model(wt, training=False)[0]
        grad = tape.gradient(dev, wt).numpy()[0].astype(float)
    gradient_effects = grad - grad[np.arange(LENGTH), ref, None]
    return dict(
        ref=ref,
        wt_dev=y[0],
        theta=theta,
        mu=mu,
        sigma=sigma,
        effects=effects,
        gradient_effects=gradient_effects,
        single_dev=y[1:],
    )


def score(model, ref, folder, device):
    with np.load(folder / "ism.npz") as ism:
        np.testing.assert_array_equal(ism["ref"], ref)
        expected = np.r_[ism["wt_dev"], ism["single_dev"]]
    validation = predict(model, singles(ref), device)
    np.testing.assert_allclose(validation, expected, atol=1e-5, rtol=0)
    scores = {}
    n_unique = 0
    infer_seconds = 0
    for d in DISTANCES:
        with np.load(folder / f"d{d}.npz") as lib:
            x = lib["dna"]
            if d == 1:
                order = lib["benchmark"]
            require(str(lib["ism_hash"]) == digest(folder / "ism.npz"), "Mismatched ISM")
            require(
                x.shape[1] == LENGTH and x.max() < 4 and ((x != ref).sum(1) == d).all(),
                "Wrong distance",
            )
        tick = perf_counter()
        if d == 1:
            # Every possible single was already scored when constructing the ISM.
            np.testing.assert_array_equal(x[order], singles(ref)[1:])
            y = np.empty(len(x), np.float32)
            y[order] = expected[1:]
        else:
            y = predict(model, x, device)
            n_unique += len(x)
        infer_seconds += perf_counter() - tick
        scores[f"d{d}"] = y
    return scores, dict(
        new_library_evaluations=n_unique,
        validation_evaluations=len(validation),
        max_validation_error=float(abs(validation - expected).max()),
        inference_s=infer_seconds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["ism", "score"])
    parser.add_argument("run", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--device", choices=["GPU", "CPU"], default="CPU")
    parser.add_argument("--wt", type=int, nargs="+")
    args = parser.parse_args()
    model = load_model(args.assets, args.device)
    info = metadata()
    for wt, ref, folder in tasks(args.run, args.wt):
        start = perf_counter()
        inputs = {"design.json": digest(args.run / "design.json")}
        if args.stage == "ism":
            result = fit_ism(model, ref, args.device)
            stats = dict(evaluations=1 + 3 * LENGTH, gradient_evaluations=1)
        else:
            sample = json.loads((folder / "sample.json").read_text())
            inputs["ism.npz"] = digest(folder / "ism.npz")
            require(sample["ism_hash"] == inputs["ism.npz"], "Changed ISM")
            require([r["distance"] for r in sample["rows"]] == list(DISTANCES), "Incomplete sample")
            for row in sample["rows"]:
                file = f"d{row['distance']}.npz"
                inputs[file] = digest(folder / file)
                require(row["wt"] == wt and row["sha256"] == inputs[file], f"Changed {file}")
            result, stats = score(model, ref, folder, args.device)
        path = folder / f"{args.stage}.npz"
        save_npz(path, **result)
        write_json(
            path.with_suffix(".json"),
            dict(
                **info,
                wt=wt,
                device=args.device,
                tensorflow=tf.__version__,
                keras=tf.keras.__version__,
                tf32=False,
                inputs=inputs,
                sha256=digest(path),
                seconds=perf_counter() - start,
                **stats,
            ),
        )
        print(f"{wt} {args.stage} completed in {perf_counter()-start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
