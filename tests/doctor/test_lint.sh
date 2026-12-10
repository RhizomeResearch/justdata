#!/bin/sh
set -eu

uv run --locked --only-group lint ruff check .

ruff_firewall_probe() {
    uv run --locked --only-group lint ruff check --quiet --select TID251 --stdin-filename "$1" -
}

# The source scan checks actual imports; these probes check where TID251 applies.
for path in \
    src/xylax/core/_firewall_probe.py \
    src/xylax/vision/host/_firewall_probe.py \
    src/xylax/acoustic/host/_firewall_probe.py \
    src/xylax/text/host/_firewall_probe.py \
    src/xylax/multimodal/host/_firewall_probe.py \
    src/xylax/sources/_firewall_probe.py \
    src/xylax/vision/specs.py \
    src/xylax/acoustic/configs.py \
    src/xylax/text/specs.py \
    src/xylax/multimodal/specs.py
do
    status=0
    output=$(printf 'import jax\nimport jaxlib\nimport scipy\n' | ruff_firewall_probe "$path" 2>&1) || status=$?
    if [ "$status" -ne 1 ] || ! printf '%s\n' "$output" | grep -q TID251; then
        printf 'Expected TID251 rejection for %s:\n%s\n' "$path" "$output" >&2
        exit 1
    fi
done

for path in \
    src/xylax/jax/_firewall_probe.py \
    src/xylax/vision/device/_firewall_probe.py \
    src/xylax/acoustic/device/_firewall_probe.py
do
    printf 'import jax\n' | ruff_firewall_probe "$path"
done

uv run --locked --only-group lint ruff format --check .
uv run --locked --only-group lint mdformat --check --wrap 120 \
    ./*.md benchmarks docs examples src tests
# Type checking resolves imports against the locked development environment.
uv run --locked ty check src/
