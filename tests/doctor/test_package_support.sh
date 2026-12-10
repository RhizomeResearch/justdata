#!/bin/sh
set -eu

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/xylax-package-support.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT

dist_dir="$work_dir/dist"
uv build --out-dir "$dist_dir"
wheel="$(find "$dist_dir" -maxdepth 1 -name '*.whl' -print -quit)"
sdist="$(find "$dist_dir" -maxdepth 1 -name '*.tar.gz' -print -quit)"

python - "$wheel" "$sdist" <<'PY'
import email
import sys
import tarfile
import zipfile

wheel = sys.argv[1]
sdist = sys.argv[2]
with zipfile.ZipFile(wheel) as archive:
    wheel_names = archive.namelist()
    metadata_path = next(
        name for name in wheel_names if name.endswith(".dist-info/METADATA")
    )
    metadata = email.message_from_bytes(archive.read(metadata_path))

actual = metadata["Requires-Python"]
expected = ">=3.11,<3.14"
if actual.replace(" ", "") != expected:
    raise SystemExit(f"Requires-Python is {actual!r}, expected {expected!r}")

if metadata["License-Expression"] != "MIT":
    raise SystemExit(
        f"License-Expression is {metadata['License-Expression']!r}, expected 'MIT'"
    )
if "LICENSE" not in metadata.get_all("License-File", []):
    raise SystemExit("Wheel metadata does not declare LICENSE")
if not any(name.endswith("/licenses/LICENSE") for name in wheel_names):
    raise SystemExit("Wheel does not contain LICENSE")

with tarfile.open(sdist) as archive:
    if not any(name.endswith("/LICENSE") for name in archive.getnames()):
        raise SystemExit("Source distribution does not contain LICENSE")
PY

for extra in base vision acoustic text hf tfds; do
    venv="$work_dir/$extra"
    uv venv --python "$(command -v python)" "$venv"

    if [ "$extra" = base ]; then
        requirement="$wheel"
    else
        requirement="$wheel[$extra]"
    fi

    uv pip install --python "$venv/bin/python" "$requirement"

    "$venv/bin/python" - "$extra" <<'PY'
import importlib.util
import sys

extra = sys.argv[1]

for banned_pkg in ("tensorflow", "torch", "torchcodec"):
    spec = importlib.util.find_spec(banned_pkg)
    if spec is not None:
        raise SystemExit(
            f"Unexpected package {banned_pkg!r} installed in [{extra}] venv: {spec}"
        )

if extra == "base":
    if importlib.util.find_spec("tokenizers") is not None:
        raise SystemExit("Unexpected package 'tokenizers' installed in [base] venv")
    import xylax
    import xylax.core
    import xylax.sources
    import xylax.text

    pre_spec = xylax.text.TextSpec(
        tokenizer=xylax.text.TokenizerConfig.pretokenized(),
        max_length=8,
        labeled=False,
    )
    assert pre_spec.resolve_artifacts().provenance == {}
elif extra == "vision":
    import xylax.vision
    import xylax.vision.host
elif extra == "acoustic":
    import xylax.acoustic
    import xylax.acoustic.host
elif extra == "text":
    for banned_mod in ("PIL", "cv2", "soundfile", "soxr", "transformers"):
        if importlib.util.find_spec(banned_mod) is not None:
            raise SystemExit(f"Unexpected package {banned_mod!r} installed in [text] venv")
    import xylax.text
    import xylax.text.host

    eager_leak = [m for m in ("tokenizers", "huggingface_hub") if m in sys.modules]
    if eager_leak:
        raise SystemExit(f"xylax.text imported runtime tokenizer backends eagerly: {eager_leak}")
elif extra == "hf":
    import datasets
    import xylax.sources.hf
elif extra == "tfds":
    import xylax.sources
    import xylax.sources.tfds

    if "tensorflow_datasets" in sys.modules:
        raise SystemExit("xylax.sources.tfds imported tensorflow_datasets eagerly")
else:
    raise SystemExit(f"Unknown extra: {extra!r}")

leaked = [m for m in ("jax", "jaxlib", "scipy", "grain") if m in sys.modules]
if leaked:
    raise SystemExit(
        f"Unexpected modules imported in [{extra}] host probe: {leaked}"
    )

if extra == "base":
    import xylax
    from xylax.core.specs import LoaderOptions, TopologySpec
    from xylax.sources import from_records
    import xylax.text

    src = from_records(
        [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}],
        dataset_name="pretok_probe",
        split="eval",
    )
    pre_spec = xylax.text.TextSpec(
        tokenizer=xylax.text.TokenizerConfig.pretokenized(),
        max_length=8,
        labeled=False,
    )
    bundle = xylax.load(
        src,
        pre_spec,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
        topology=TopologySpec(data_shards=1),
    )
    with bundle.iter_host() as it:
        batch = next(iter(it))
    assert batch["input_ids"].shape == (2, 8)
elif extra == "text":
    import huggingface_hub
    import tokenizers

    assert callable(tokenizers.Tokenizer.from_buffer)
    assert callable(huggingface_hub.hf_hub_download)
elif extra == "tfds":
    # from_tfds relies on these entrypoints working without TensorFlow installed.
    from array_record.python.array_record_data_source import ArrayRecordDataSource
    import numpy as np
    import tensorflow_datasets as tfds
    from tensorflow_datasets.core import read_only_builder

    assert callable(read_only_builder.builder_from_files)
    assert callable(ArrayRecordDataSource)
    tfds.decode.SkipDecoding()
    tfds.core.FileFormat.ARRAY_RECORD
    tfds.features.FeatureConnector.from_json(tfds.features.Tensor(shape=(), dtype=np.int64).to_json())

    # Prepare a tiny ArrayRecord dataset and read it back through both from_tfds entry
    # points (directory and catalog name), all without TensorFlow.
    import tempfile

    from xylax.sources import from_tfds

    class ProbeRoundtrip(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version("1.0.0")
        url_infos = None

        def _info(self):
            return tfds.core.DatasetInfo(
                builder=self,
                features=tfds.features.FeaturesDict(
                    {
                        "label": tfds.features.ClassLabel(names=["a", "b"]),
                        "vec": tfds.features.Tensor(shape=(2,), dtype=np.float32),
                    }
                ),
            )

        def _split_generators(self, dl_manager):
            return {"train": self._generate_examples()}

        def _generate_examples(self):
            for i in range(2):
                yield i, {"label": i, "vec": np.full(2, i, np.float32)}

    with tempfile.TemporaryDirectory() as tmp:
        builder = ProbeRoundtrip(data_dir=tmp, file_format="array_record")
        builder.download_and_prepare()
        record = from_tfds(builder.data_dir, split="train")[1]
        assert int(record["label"]) == 1, record
        assert np.array_equal(record["vec"], np.full(2, 1, np.float32)), record
        assert len(from_tfds("probe_roundtrip", split="train", data_dir=tmp)) == 2
    if "tensorflow" in sys.modules:
        raise SystemExit("tensorflow_datasets imported tensorflow in [tfds] probe")
PY
done
