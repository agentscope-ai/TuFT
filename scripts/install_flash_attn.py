"""Fetch the FlashAttention-2 kernel used by attn_implementation: flash_attention_2.

When the flash_attn package is not installed, TuFT loads FlashAttention-2 from
the Hugging Face kernel hub (kernels-community/flash-attn2, pinned to a
validated commit) through the `kernels` package. This script picks the build
matching the installed torch/CUDA/ABI with the `kernels` resolver (a cu129
torch uses the cu128 build), downloads only that build, verifies its sigstore
signature (huggingface/kernels-community build workflow) and file digests,
loads it, and runs a forward/backward smoke test with grouped-query attention,
so a missing or broken kernel shows up at install time rather than on the
first training request.

Sources:
  huggingface (default)  Download the build into the Hugging Face cache.
  modelscope             Download the build from the ModelScope mirror into
                         --kernels-dir (needs the modelscope package).

Either way the downloaded copy is recorded as a LOCAL_KERNELS override in
$TUFT_HOME/local-kernels, so the server loads it without contacting the Hub
(the `kernels` package otherwise needs the Hub at every model load, even with
a cached kernel). The `tuft` wrapper exports it; other launchers must export
LOCAL_KERNELS themselves, or they resolve the pinned revision on the Hub.

Exit codes: 0 kernel ready, 1 kernel unavailable for this environment.
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

import torch

from tuft.backends.attention import (
    FLASH_ATTN2_KERNEL,
    FLASH_ATTN2_KERNEL_REVISION,
    flash_attn_installed,
)


SOURCES = ("huggingface", "modelscope")
# The ModelScope mirror's v3 branch, holding the same builds as FLASH_ATTN2_KERNEL_REVISION.
MODELSCOPE_REVISION = "cef1e731da738af0c4f28f6c5e53964e572fc107"


def environment() -> str:
    return (
        f"torch {torch.__version__}, CUDA {torch.version.cuda or 'none'}, "  # type: ignore[attr-defined]
        f"cp{sys.version_info.major}{sys.version_info.minor}, "
        f"cxx11abi={torch.compiled_with_cxx11_abi()}"
    )


def kernels_module(name: str):
    """A kernels module by name: kernels 0.19 moved them under kernels._internals."""

    try:
        return importlib.import_module(f"kernels._internals.{name}")
    except ModuleNotFoundError as exc:
        # Fall back only when the module itself is missing (kernels 0.18), not
        # when one of its imports is, such as sigstore.
        if exc.name not in ("kernels._internals", f"kernels._internals.{name}"):
            raise
    return importlib.import_module(f"kernels.{name}")


def select_variant(names) -> str:
    """The build variant the kernels resolver picks for this environment."""

    variants_module = kernels_module("variants")

    variants = []
    for name in names:
        try:
            variants.append(variants_module.parse_variant(name))
        except ValueError:
            continue
    variant, _ = variants_module.resolve_variant(variants)
    if variant is None:
        raise RuntimeError(f"No {FLASH_ATTN2_KERNEL} build matches this environment")
    print(f"Selected build variant: {variant.variant_str}")
    return variant.variant_str


def fetch_huggingface() -> Path:
    """Download the matching pinned build into the Hugging Face cache; return its directory."""

    # Plain huggingface_hub rather than kernels.get_kernel: kernels sends an
    # invalid User-Agent when HF_HUB_DISABLE_TELEMETRY is set, which makes
    # every one of its Hub requests fail.
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.hf_api import RepoFolder

    revision = FLASH_ATTN2_KERNEL_REVISION
    print(f"Fetching {FLASH_ATTN2_KERNEL}@{revision} from the Hugging Face Hub...")
    tree = HfApi().list_repo_tree(
        FLASH_ATTN2_KERNEL, path_in_repo="build", repo_type="kernel", revision=revision
    )
    variant = select_variant(
        item.path.rsplit("/", 1)[-1] for item in tree if isinstance(item, RepoFolder)
    )
    snapshot = snapshot_download(
        FLASH_ATTN2_KERNEL,
        repo_type="kernel",
        revision=revision,
        allow_patterns=[f"build/{variant}/*"],
    )
    return Path(snapshot) / "build" / variant


def fetch_modelscope(kernels_dir: Path) -> Path:
    """Download the matching build from ModelScope; return its directory."""

    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise RuntimeError("--source modelscope needs the modelscope package") from exc

    repo_dir = kernels_dir / FLASH_ATTN2_KERNEL
    print(f"Fetching {FLASH_ATTN2_KERNEL}@{MODELSCOPE_REVISION} from ModelScope...")

    def download(pattern: str) -> None:
        snapshot_download(
            FLASH_ATTN2_KERNEL,
            revision=MODELSCOPE_REVISION,
            local_dir=str(repo_dir),
            allow_patterns=[pattern],
        )

    # Every loadable build has a metadata.json, so these small files list the builds.
    download("build/*/metadata.json")
    variant = select_variant(path.parent.name for path in repo_dir.glob("build/*/metadata.json"))
    download(f"build/{variant}/*")
    return repo_dir / "build" / variant


def verify(variant_dir: Path) -> None:
    """Require the Hub build's sigstore signature and file digests, whatever the transport."""

    from kernels import Metadata
    from kernels._rust import KernelLocation, Oid

    digest_module = kernels_module("digest")
    verify_module = kernels_module("verify")
    location = KernelLocation.remote(
        FLASH_ATTN2_KERNEL, Oid.from_str(FLASH_ATTN2_KERNEL_REVISION), variant_dir.name
    )
    signature = verify_module.verify_signature(variant_dir, location=location, cache=False)
    if not isinstance(signature, verify_module.SignatureVerificationResult.Success):
        raise RuntimeError(f"Signature verification of {variant_dir} failed: {signature}")
    metadata = Metadata.read_from_file(variant_dir / "metadata.json")
    digest = digest_module.verify_digest(
        variant_dir, metadata=metadata, location=location, cache=False
    )
    if not isinstance(digest, digest_module.DigestVerificationResult.Success):
        raise RuntimeError(f"Digest verification of {variant_dir} failed: {digest}")
    print("Verified the sigstore signature and file digests of the downloaded build")


def smoke_test(kernel) -> None:
    """Forward and backward with grouped-query attention against SDPA."""

    if not torch.cuda.is_available():
        print("No CUDA device visible; skipping the FlashAttention smoke test.")
        return
    torch.manual_seed(0)
    shapes = ((1, 128, 8, 64), (1, 128, 2, 64), (1, 128, 2, 64))  # q, k, v (GQA 4:1)
    q, k, v = (torch.randn(s, device="cuda", dtype=torch.bfloat16) for s in shapes)

    def run(attention):
        inputs = [t.clone().requires_grad_() for t in (q, k, v)]
        out = attention(*inputs)
        out.float().square().sum().backward()
        return [out, *(t.grad for t in inputs)]

    def flash(q, k, v):
        out = kernel.flash_attn_func(q, k, v, causal=True)
        return out[0] if isinstance(out, tuple) else out

    def sdpa(q, k, v):
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True
        )
        return out.transpose(1, 2)

    for name, got, ref in zip(("out", "dq", "dk", "dv"), run(flash), run(sdpa), strict=True):
        rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
        if rel > 2e-2:
            raise RuntimeError(f"FlashAttention {name} differs from SDPA (rel. error {rel:.3g})")
    device = torch.cuda.get_device_name()
    print(f"FlashAttention forward/backward smoke test (GQA) passed on {device}")


def main() -> int:
    tuft_home = Path(os.environ.get("TUFT_HOME", Path.home() / ".tuft"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        choices=SOURCES,
        default=os.environ.get("TUFT_KERNEL_SOURCE", "huggingface"),
        help="Where to download the kernel from (default: $TUFT_KERNEL_SOURCE or huggingface)",
    )
    parser.add_argument(
        "--kernels-dir",
        type=Path,
        default=tuft_home / "kernels",
        help="Download directory for --source modelscope (default: $TUFT_HOME/kernels)",
    )
    args = parser.parse_args()

    print(f"Environment: {environment()}")
    if flash_attn_installed(2):
        import flash_attn

        print(f"flash_attn {flash_attn.__version__} is installed; transformers will use it.")
        return 0

    # Fetch afresh rather than through the override recorded by an earlier
    # run, which the `tuft` wrapper exports before `tuft upgrade`.
    record = tuft_home / "local-kernels"
    if record.exists() and os.environ.get("LOCAL_KERNELS") == record.read_text().strip():
        del os.environ["LOCAL_KERNELS"]

    try:
        from kernels import get_local_kernel

        if args.source == "modelscope":
            variant_dir = fetch_modelscope(args.kernels_dir)
        else:
            variant_dir = fetch_huggingface()
        verify(variant_dir)
        # LOCAL_KERNELS points at the repository root, which holds build/<variant>.
        repo_dir = variant_dir.parents[1]
        kernel = get_local_kernel(repo_dir)
        print(f"Loaded {FLASH_ATTN2_KERNEL} from {Path(kernel.__file__ or '.').parent}")
        smoke_test(kernel)
        override = f"{FLASH_ATTN2_KERNEL}={repo_dir}"
        tuft_home.mkdir(parents=True, exist_ok=True)
        record.write_text(override + "\n")
        print(f"Recorded LOCAL_KERNELS={override} in {record}")
    except Exception as exc:
        other = "huggingface" if args.source == "modelscope" else "modelscope"
        print(
            f"FlashAttention-2 is unavailable for this environment ({environment()}): {exc}\n"
            "Models that set attn_implementation: flash_attention_2 cannot use it. "
            f"Retry with --source {other}, use the cu130 torch backend, "
            "or set attn_implementation: sdpa.",
            file=sys.stderr,
        )
        return 1
    print("FlashAttention-2 ready for attn_implementation: flash_attention_2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
