#!/usr/bin/env python3
"""The checks. Every expected value comes from expectations.toml; nothing is
hardcoded here except the shapes of the assertions themselves."""
import json
import os
import re
import subprocess
import sys
import time

from probes import (ProbeError, TENSOR_ENV_VARS, TENSOR_MARKER,
                    binary_marker_count, gpu_toolchain,
                    container_logs, grep_binary_marker, lib_ollama_llama_server,
                    launched_runner_paths, local_listener_exe, native_mlx_build,
                    root_runnable,
                    metal_tensor_discovery, mlx_build_payload, server_env,
                    ladder_image_b64, llama_cpp_build, mlx_build,
                    mlx_describe_carry, mlx_describe_commit, nax_probe,
                    parse_load_segments,
                    parse_pixel_lines, poison_image_b64)

PASS, FAIL, SKIP, NEEDS_BASELINE, ERROR, CONTENTION = (
    "PASS", "FAIL", "SKIP", "NEEDS_BASELINE", "ERROR", "CONTENTION")

SUITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def result(name, status, summary, arch=None, expected=None, actual=None,
           diagnosis=None, **extra):
    r = {"check": name, "arch": arch, "status": status, "summary": summary}
    if expected is not None:
        r["expected"] = expected
    if actual is not None:
        r["actual"] = actual
    if diagnosis:
        r["diagnosis"] = diagnosis
    r.update(extra)
    return r


def text_baseline(baseline, text_only, detail, arch):
    """The in-image text prefix calibration (probes.Ollama.image_prefix) as a record.

    The prefix is count(A) + count(B) - count(A, B): every image count below is read
    against it, so a wrong prefix moves every row of the ladder and the pinned budget by
    the same amount, and those checks then fail for a reason that is not theirs. A
    negative prefix cannot be real (the prompt has text in it), so it is an ERROR here,
    and the caller stops the arch. Seen 2026-10-14 on CUDA production: a client's model
    shared the GPU, some launches got -b 1024 and llama-server capped image_max_tokens
    1120 -> 1024, the three calibration requests mixed caps, and the prefix read -554;
    the ladder and pinned budget then failed by a constant +573. The three counts are
    kept on the record so a bad calibration can be read back from the run file.
    """
    counts = {k: detail.get(k) for k in ("one_a", "one_b", "both")}
    note = (f"in-image text prefix = {baseline} "
            f"(calibrated on {detail['size_a']}+{detail['size_b']}); "
            f"text-only = {text_only}")
    if baseline < 0:
        return result(
            "text_baseline", ERROR, note + "; a negative prefix is impossible", arch=arch,
            expected=">= 0", actual=baseline, calibration=counts,
            diagnosis="count(A) + count(B) - count(A, B) came out below zero, so the "
                      "three calibration requests were not served alike (a different "
                      "image cap or batch between them, or a cached prefix). Every image "
                      "count read against it would be off by the same amount; the arch "
                      "is not measured. Re-run on an idle server.")
    skew = text_only - baseline
    if skew:
        # Not noise. A constant, reproducible offset -- subtracting the
        # text-only count here would move every image token count by `skew`.
        note += f"; text-only is {skew:+d} and MUST NOT be used (B8)"
    return result("text_baseline", PASS, note, arch=arch, actual=baseline, calibration=counts)


# --------------------------------------------------------------------------
# 1. Version string — the gate. Nothing downstream is trustworthy without it.
# --------------------------------------------------------------------------

def check_version(client, profile, profile_id):
    """11434/11435/11436 are all occupied on 10.8.0.6; a canary on 11436 once
    answered from the wrong server and only a mismatched version string caught
    it. This check gates the whole run: on FAIL, nothing else executes."""
    try:
        actual = client.version()
    except ProbeError as exc:
        return result("version", ERROR, f"cannot reach {client.host}: {exc}")
    pattern = profile["version_pattern"]
    if not re.match(pattern, actual):
        return result(
            "version", FAIL,
            f"server at {client.host} is not the build this profile describes",
            expected=f"match {pattern}  (profile {profile_id})", actual=actual,
            diagnosis="Wrong server on this port, or the image was built from a "
                      "different commit. Every measurement below would be "
                      "attributed to the wrong build — run aborted.")
    return result("version", PASS, f"{actual} matches profile {profile_id}",
                  expected=pattern, actual=actual)


def check_image_tag(client, profile, image_tag, container):
    """The operator names an image tag; confirm the running container is it."""
    expected = profile.get("reference_image")
    if not container:
        return result("image_tag", SKIP, "no container resolved (remote host?)",
                      expected=image_tag)
    try:
        actual = subprocess.run(
            ["docker", "inspect", container, "--format", "{{.Config.Image}}"],
            capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:
        return result("image_tag", SKIP, f"docker inspect unavailable: {exc}")
    if not actual:
        return result("image_tag", SKIP, f"could not inspect {container}")
    if image_tag and actual != image_tag:
        return result("image_tag", FAIL,
                      f"container {container} is not running the named image",
                      expected=image_tag, actual=actual,
                      diagnosis="The tag under test and the tag actually serving "
                                "this port differ.")
    return result("image_tag", PASS, f"{container} runs {actual}",
                  expected=image_tag or expected, actual=actual)


# --------------------------------------------------------------------------
# 1b. Payload identity (llama.cpp build)
# --------------------------------------------------------------------------

def sha_prefix_match(expected, actual, min_len=7):
    """A short sha matches a pin when one prefixes the other.

    Written twice before (payload_pin and the MLX pin), which mattered because
    the naive symmetric form accepts a pin SHORTER than the reported sha: a
    3-character mlx_build passed against a commit it does not name. Comparing
    only min(len) characters, and refusing fewer than min_len of them, closes
    that in both callers at once.
    """
    n = min(len(expected or ""), len(actual or ""))
    if n < min_len:
        return False
    return expected[:n] == actual[:n]


def check_toolchain_pin(profile, container, exec_cmd=None):
    """Assert the GPU toolchain matches the one this profile was measured on.

    The third identity, beside llama_cpp_build (payload source) and mlx_build
    (MLX library). A rebuild of an unchanged payload against a different ROCm or
    CUDA moves the math libraries underneath every number in the profile:
    rocBLAS and hipBLASLt pick Tensile kernels per shape, so a point release
    reshuffles which kernel serves which GEMM. Nothing else in the harness would
    notice -- the ollama version string is unchanged and the llama.cpp SHA is
    unchanged -- so the profile resolves and passes on merit it has not earned.

    Found 2026-09-20 while scoping a ROCm 7.2 -> 7.14 upgrade: a toolchain-only
    rebuild would have matched rocm-0-34-1-dynres and gone green. Measured the
    same day, the 7.2.1 -> 7.2.4 move did not shift a single scored cell -- so
    this check is about PROVENANCE, not an expectation that the toolchain
    changes results. A number whose toolchain is unknown is not comparable with
    one whose toolchain is known, whether or not they happen to agree.
    """
    name = "toolchain_pin"
    expected = profile.get("toolchain_build")
    if not expected:
        return result(name, SKIP,
                      "profile records no toolchain_build to assert against",
                      diagnosis="Add toolchain_build (e.g. \"rocm-7.2.4\" or "
                                "\"cuda-13.0\") so a ROCm/CUDA bump under an "
                                "unchanged payload fails loudly instead of "
                                "inheriting these expectations. Platforms with "
                                "no such toolchain (metal, cpu) leave it unset "
                                "and keep this skip; the MLX library is pinned "
                                "separately by mlx_build.")
    if not container:
        return result(name, SKIP,
                      "no container resolved; cannot read the shipped SONAMEs",
                      expected=expected)
    actual = gpu_toolchain(container, exec_cmd=exec_cmd)
    if not actual:
        return result(name, ERROR,
                      "no rocBLAS or cudart SONAME found beside the payload",
                      expected=expected,
                      diagnosis="Either the payload ships no GPU math library "
                                "(then this profile should not set "
                                "toolchain_build), or the library layout moved "
                                "and probes.gpu_toolchain needs updating. Do "
                                "not clear the field to silence this.")
    if actual != expected:
        return result(
            name, FAIL, "GPU toolchain is not the one this profile was measured on",
            expected=expected, actual=actual,
            diagnosis="The math libraries changed under an unchanged payload. "
                      "rocBLAS/hipBLASLt kernel selection is shape-dependent, so "
                      "every ladder and scored cell here was measured against "
                      "different kernels. Re-measure and update the profile with "
                      "provenance -- do NOT edit values or clear the pin.")
    return result(name, PASS, f"GPU toolchain is {actual}",
                  expected=expected, actual=actual)


def check_payload_pin(profile, container, exec_cmd=None, host=None):
    """Assert the running payload's llama.cpp SHA matches what this profile was
    measured against.

    Without this, a llama.cpp bump inherits the previous payload's expectations
    silently: b10091 and b10353 both matched `^0\\.32\\.5-dynres-` and resolved to
    cuda-dynres-005, so the second was validated against numbers measured on the
    first. It passed — but only by luck, and a bump that *did* move sizing would
    have surfaced as an unexplained ladder failure instead of a payload change.

    TWO ROUTES TO THE PAYLOAD, because until 2026-09-20 there was only one and
    it did not reach the native hosts. `docker exec` when there is a container;
    otherwise the payload the LISTENING EXECUTABLE resolves to, by ollama's own
    exeDir rule -- the same two steps check_metal_tensor_payload already uses.
    Without the second route this check skipped on every native platform, which
    is why not one of the seven metal/mlx-metal profiles carries a
    llama_cpp_build: the field would have asserted nothing. 0.34.2 moved Metal's
    payload b10864 -> b10969 (a new default-on fusion subsystem, and a
    restructured tensor-path matmul in kernel_mul_mm_id) under expectations
    inherited untouched, and nothing here said so."""
    expected = profile.get("llama_cpp_build")
    if not expected:
        return result("payload_pin", SKIP,
                      "profile records no llama_cpp_build to assert against",
                      diagnosis="Add llama_cpp_build to this profile so a "
                                "llama.cpp bump fails loudly instead of "
                                "inheriting stale expectations. See README.md.")
    path, route = None, "docker exec"
    if not container:
        # `llama-server --version` runs on the HARNESS host here, so a remote
        # server's path either does not exist locally or belongs to something
        # else. Same restriction, and the same reason, as the tensor payload
        # check: naming the WRONG binary is worse than declining to answer.
        port, exe, why = native_ollama_exe(host)
        if not port:
            return result("payload_pin", SKIP,
                          "no container resolved and the server is not local; "
                          "cannot read llama-server --version",
                          expected=expected)
        if not exe:
            return result("payload_pin", SKIP, why, expected=expected,
                          diagnosis="The payload half of this pin did not run.")
        path = lib_ollama_llama_server(exe)
        if not path or not os.path.exists(path):
            return result("payload_pin", SKIP,
                          "no llama-server resolved beside the executable "
                          f"listening on :{port}", expected=expected,
                          diagnosis="ollama takes the first lib/ollama DIRECTORY "
                                    "that exists beside its executable and looks "
                                    "no further, so there may be nothing to read. "
                                    "The payload half of this pin did not run.")
        run, refusal = root_runnable(path)
        if refusal:
            return result("payload_pin", SKIP,
                          f"not running {path} as root: {refusal}",
                          expected=expected,
                          diagnosis="Run the harness as the server's own user, "
                                    "or install the payload the way a system "
                                    "install is: root-owned, with every "
                                    "directory above it, and closed to group "
                                    "and other writes. The payload half of this "
                                    "pin did not run.")
        path = run   # what root_runnable checked; as root, the resolved file
        route = f"resolved from the executable listening on :{port}"
    try:
        actual = (llama_cpp_build(container, exec_cmd=exec_cmd) if container
                  else llama_cpp_build(None, path=path))
    except Exception as exc:
        return result("payload_pin", ERROR, f"could not read build sha: {exc}",
                      expected=expected)
    if not sha_prefix_match(expected, actual):
        return result(
            "payload_pin", FAIL, "llama.cpp payload is not the one measured",
            expected=expected, actual=actual,
            diagnosis="The compiled payload changed. Every ladder, payload proof "
                      "and pinned budget below was measured on a different "
                      "llama.cpp. Re-measure deliberately and update this "
                      "profile with provenance — do NOT edit values to go green.")
    return result("payload_pin", PASS,
                  f"llama.cpp build {actual} matches the measured payload "
                  f"({route})", expected=expected, actual=actual)


# --------------------------------------------------------------------------
# 2. Go-side patch marker
# --------------------------------------------------------------------------

def check_patch_marker(profile, container, exec_cmd=None):
    expected = profile.get("expect_patch_marker", 1)
    if not container:
        return result("go_patch_marker", SKIP,
                      "no container resolved; cannot grep the binary",
                      expected=expected)
    try:
        actual = grep_binary_marker(container, exec_cmd=exec_cmd)
    except Exception as exc:
        return result("go_patch_marker", ERROR, f"grep failed: {exc}",
                      expected=expected)
    if actual != expected:
        return result(
            "go_patch_marker", FAIL, "--image-max-tokens marker count is wrong",
            expected=expected, actual=actual,
            diagnosis="0 means a stock ollama/ollama binary — visionServerArgs "
                      "has no gemma4/nemotron_h_omni branch, so the budget flags "
                      "are never passed.")
    return result("go_patch_marker", PASS,
                  f"--image-max-tokens present in binary ({actual})",
                  expected=expected, actual=actual)


# --------------------------------------------------------------------------
# 2c. The Metal tensor API — the M5 Neural Accelerators
# --------------------------------------------------------------------------
# Three checks and not one, because there are three independent ways to lose a
# 2.14x prefill (docs/maxusai/m5-neural-accelerators.md, 275.2 vs 128.6 tok/s on
# an M5 Max) and each is silent on its own:
#
#   host     ggml compiles a dummy mpp::tensor_ops::matmul2d at runtime and
#            disables the path if it fails. A toolchain or OS regression is
#            invisible; nax_probe.m asks the same four questions in ~100 ms.
#   payload  a llama.cpp older than b10864, or one built without the Metal 4
#            source, ships no tensor kernels at all.
#   runtime  this fork turns the path off for every runner of a server process
#            when GPU discovery hits a Metal init error (discover/runner.go
#            recordPersistentRunnerEnv). One WARN at startup, then half the
#            prefill for the life of the process.
#
# All three are gated on `expect_metal_tensor_api` and skip loudly when it is
# absent — a profile that has not declared what it was measured with is not
# silently passed. They read one other field, `platform`, and only to tell the
# two silences apart: a cuda profile has no Metal tensor API to lose, and
# telling its operator to add the field would be wrong advice.

LOCAL_HOSTNAMES = {"127.0.0.1", "localhost", "::1", "[::1]", "0.0.0.0"}
TENSOR_UNDECLARED = (
    "Add expect_metal_tensor_api to this profile so a host or payload that "
    "loses the M5 Neural Accelerators fails loudly instead of quietly serving "
    "at half the prefill. See docs/maxusai/m5-neural-accelerators.md.")


def local_port(host):
    """The port, when `host` names THIS machine; None otherwise.

    Deliberately not preflight.py's `rsplit(":", 1)[-1].split("/")[0]`, which
    only wants a port and does not care whose: this also has to reject a host
    that is not us, so it keeps the hostname. The two disagree on a URL carrying
    a path — preflight reads 11437 from http://127.0.0.1:11437/api, this reads
    nothing — and a skip is the right answer to a --host the rest of the harness
    would also mis-parse."""
    hostname, sep, port = (host or "").rstrip("/").rsplit("/", 1)[-1].rpartition(":")
    if not sep or not port.isdigit():
        return None
    return port if hostname in LOCAL_HOSTNAMES else None


def native_ollama_exe(host):
    """(port, exe, why): the executable of the native ollama serving `host` on
    this machine, or why there is none to use.

    The payload checks read files beside it, so a listener that is not ollama
    (an ssh -L forward, a proxy) must not stand in for the server: the
    lib/ollama next to it would describe something else. _tensor_local_ollama
    applies the same test."""
    port = local_port(host)
    if not port:
        return None, None, f"{host} is not a server on this machine"
    exe = local_listener_exe(port)
    if not exe:
        return port, None, (
            f"the executable listening on :{port} could not be resolved: lsof "
            "must show exactly one listener, and on Linux reading its "
            "/proc/<pid>/exe needs root or the server's own user, and a path "
            "that still names the running binary")
    if "ollama" not in os.path.basename(exe):
        return port, None, (f"the process listening on :{port} is {exe}, "
                            "not ollama")
    return port, exe, None


# The platforms that can have a Metal tensor API at all. Everywhere else the
# three checks are not a coverage gap to be closed but a question that does not
# arise, and the phrase is load-bearing: release_matrix.effective() reads "does
# not apply" as N/A, which is neutral in a column instead of dragging it down.
# The profile's own `platform` field, not a --platform argument: preflight.py's
# PLATFORM_ALIASES rewrites the deprecated apple-silicon* spellings before any
# profile resolves, so a profile dict can only ever carry these two.
METAL_PLATFORMS = {"metal", "mlx-metal"}


def _tensor_local_ollama(name, host, container, expected):
    """(port, exe, skip). The three checks that touch this machine share one
    precondition: the thing listening on `host` is a NATIVE, LOCAL ollama.

    The ssh case is why the executable is checked and not just the address:
    `ssh -L 11437:localhost:11437 remote` makes a remote server answer on
    127.0.0.1, and both routes would then describe this laptop — nax_probe its
    GPU, lib_ollama_llama_server ssh's own directory."""
    port = local_port(host)
    if container or not port:
        return None, None, result(
            name, SKIP, f"{host} is not a native server on this machine",
            expected=expected,
            diagnosis="nax_probe measures the machine the harness runs on, and "
                      "the payload and environment are read from the process "
                      "listening on that port. For a remote or containerised "
                      "server all three would describe something else.")
    exe = local_listener_exe(port)
    if exe and "ollama" not in os.path.basename(exe):
        return port, exe, result(
            name, SKIP, f"the process listening on :{port} is {exe}, not ollama",
            expected=expected,
            diagnosis="A forwarded port (ssh -L) answers on 127.0.0.1 while the "
                      "server is elsewhere. Measuring this machine would answer "
                      "about the wrong one.")
    return port, exe, None


def _tensor_undeclared(name, profile):
    """SKIP for a profile with no expectation — but the two reasons are not the
    same, and telling a cuda operator to add a Metal field would be wrong."""
    if profile.get("expect_metal_tensor_api") is not None:
        return None
    platform = profile.get("platform")
    if platform not in METAL_PLATFORMS:
        return result(name, SKIP, f"does not apply on {platform or 'this platform'}")
    return result(name, SKIP, "profile records no expect_metal_tensor_api",
                  diagnosis=TENSOR_UNDECLARED)


def check_metal_tensor_host(profile, host, container=None):
    """Will THIS SERVER use the accelerators?

    Two things decide it and they live in different places, so both are read
    here: the machine's own answer, which nax_probe measures, and the two
    GGML_METAL_TENSOR_* variables, which are read off the SERVING PROCESS and
    handed to the probe — a server started with DISABLE=1 is not accelerated
    however capable the machine is, and says so nowhere else.

    nax_probe runs where the HARNESS runs, so this is only answerable for a
    native server on this machine; against a remote or containerised one it
    would be a confident statement about the wrong GPU. A probe that cannot be
    BUILT is a gap in the harness and skips — failing there teaches the operator
    to ignore the check.
    """
    expected = profile.get("expect_metal_tensor_api")
    undeclared = _tensor_undeclared("metal_tensor_host", profile)
    if undeclared:
        return undeclared
    port, _exe, skip = _tensor_local_ollama("metal_tensor_host", host, container,
                                            expected)
    if skip:
        return skip
    if sys.platform != "darwin":
        return result("metal_tensor_host", SKIP,
                      f"{sys.platform} has no Metal tensor API", expected=expected)
    # nax_probe reads GGML_METAL_TENSOR_* from its own environment, and the
    # question is what the SERVER will do — so it is run under the server's two
    # variables, not the operator's. A variable the server does not have is
    # deleted rather than inherited, or an export in the operator's shell would
    # report every server on the box as degraded.
    # An unreadable environment is NOT a reason to fall back on the operator's:
    # the m5 doc's own A/B has them export GGML_METAL_TENSOR_DISABLE=1, and
    # inheriting it would fail a healthy host from that shell. Both variables
    # are cleared instead, so the answer is about the machine and says so.
    env = server_env(port)
    overlay = {v: (env or {}).get(v) for v in TENSOR_ENV_VARS}
    whose = ("the server's environment" if env is not None
             else "no tensor variables (the server's environment could not be read)")
    try:
        probe = nax_probe(env=overlay)
    except ProbeError as exc:
        return result("metal_tensor_host", SKIP, f"probe not runnable: {exc}",
                      expected=expected,
                      diagnosis="This is a harness gap, not a verdict about the "
                                "host: nothing was measured. Install the command "
                                "line tools and re-run.")
    actual = bool(probe.get("has_tensor"))
    steps = ", ".join(f"{k}={str(probe.get(k)).lower()}" for k in
                      ("supports_metal4_family", "name_allowlisted",
                       "dummy_kernel_compiles"))
    if actual != expected:
        why = probe.get("error", "")
        return result(
            "metal_tensor_host", FAIL,
            f"host tensor-API state is not the one this profile was measured "
            f"on ({probe.get('device')}, under {whose})",
            expected=expected, actual=actual, probe=probe,
            diagnosis=(f"{steps}. {why}\n"
                       "       The four steps are ggml's own, in order: Metal4 "
                       "family, GGML_METAL_TENSOR_DISABLE, the M5/M6/A19/A20 name "
                       "allowlist, then a runtime compile of its dummy matmul2d. "
                       "The first one that reads false is the cause.\n"
                       "       Losing the path costs 2.14x prefill on the GGUF "
                       "arm and nothing else turns red. Gaining it is equally a "
                       "mismatch: re-measure and update the profile deliberately."))
    return result("metal_tensor_host", PASS,
                  f"{probe.get('device')} has_tensor={str(actual).lower()} "
                  f"({steps}), under {whose}",
                  expected=expected, actual=actual, probe=probe)


def check_metal_tensor_payload(profile, host, container, since, log_cmd=None):
    """Does the llama-server this server runs carry the tensor kernels?

    Two routes to the binary, in this order, because naming the WRONG binary is
    the failure that matters: a PASS about a llama-server nothing is running is
    worse than no answer. First the path the server itself printed when it
    spawned a runner during this run — that one cannot be wrong. Failing that
    (mlx-metal-0-34-0's four models are all nvfp4 or mlx-bf16, so a run can
    finish without ever spawning llama-server) the payload the listening
    executable resolves to, by ollama's own rule.
    """
    expected = profile.get("expect_metal_tensor_api")
    undeclared = _tensor_undeclared("metal_tensor_payload", profile)
    if undeclared:
        return undeclared
    # `strings` runs on the HARNESS host, so a path the server printed from
    # inside a container either does not exist here or, worse, exists and
    # belongs to something else. README.md's "the payload proof never inspects
    # the binary" is about exactly this, and the images carry no `strings`.
    port, exe, skip = _tensor_local_ollama("metal_tensor_payload", host, container,
                                           expected)
    if skip:
        return skip
    launched = launched_runner_paths(container, since, log_cmd) if log_cmd else []
    if launched:
        path, route = launched[-1], "launched by this run"
    else:
        path = lib_ollama_llama_server(exe)
        route = f"resolved from the executable listening on :{port}"
    if not path:
        return result("metal_tensor_payload", SKIP,
                      "no llama-server to inspect", expected=expected,
                      diagnosis="This run spawned no runner and the server's own "
                                "payload could not be resolved (remote host, or "
                                "no lib/ollama beside the executable). The build "
                                "half of the tensor gate did not run.")
    try:
        count = binary_marker_count(path, TENSOR_MARKER)
    except ProbeError as exc:
        return result("metal_tensor_payload", ERROR, str(exc), expected=expected)
    actual = count > 0
    if actual != expected:
        return result(
            "metal_tensor_payload", FAIL,
            f"{path} carries {count} {TENSOR_MARKER} strings ({route})",
            expected=expected, actual=count,
            diagnosis=("0 means this payload has no Metal tensor kernels to "
                       "enable: a llama.cpp older than b10864, or one built "
                       "without the Metal 4 source."
                       if expected else
                       "This profile was measured on a payload with no tensor "
                       "kernels and this one has them — a llama.cpp move. "
                       "Re-measure and update the profile deliberately.")
                      + " The host probe cannot see this either way: it asks "
                        "whether the MACHINE would use them.")
    return result("metal_tensor_payload", PASS,
                  f"{count} {TENSOR_MARKER} strings in {path} ({route})",
                  expected=expected, actual=count, path=path)


def check_metal_tensor_runtime(profile, host, container, log_cmd=None):
    """Did THIS server process give up on the accelerators at startup?

    The one of the three that varies per boot, and the only one caused by our
    own code: a Metal init error during GPU discovery makes discover/runner.go
    retry with GGML_METAL_TENSOR_DISABLE=1 and then pin that on every runner the
    process spawns. It is one WARN line, on a path that otherwise succeeds.

    Bounded by the last "Listening on" line rather than by preflight's window:
    discovery runs immediately after it, so a `since` from the harness would
    open after the decision was already made.
    """
    expected = profile.get("expect_metal_tensor_api")
    undeclared = _tensor_undeclared("metal_tensor_runtime", profile)
    if undeclared:
        return undeclared
    if not container and not log_cmd:
        return result("metal_tensor_runtime", SKIP,
                      "no container and no --log-cmd; cannot read the startup "
                      "log", expected=expected,
                      diagnosis="Pass --log-cmd 'cat <serve log>' on a native "
                                "run. Same requirement as mlx_payload_pin.")
    port = (host or "").rstrip("/").rsplit("/", 1)[-1].rpartition(":")[2]
    try:
        seen = metal_tensor_discovery(container, port, log_cmd)
    except Exception as exc:
        return result("metal_tensor_runtime", ERROR, f"could not read logs: {exc}",
                      expected=expected)
    if not seen["anchored"]:
        found = ", ".join(seen.get("ports") or []) or "none"
        return result("metal_tensor_runtime", SKIP,
                      f"no server-start line for :{port} in this log "
                      f"(ports found: {found})", expected=expected,
                      diagnosis="Without an anchor for the server under test, a "
                                "fallback line could belong to any restart of "
                                "any of the servers sharing this host. Point "
                                "--log-cmd at this server's own log.")
    if seen["fallback"]:
        return result(
            "metal_tensor_runtime", FAIL,
            "this server disabled the Metal tensor API for every runner it spawns",
            expected="no discovery fallback", actual=seen["fallback"],
            diagnosis="discover/runner.go retried GPU discovery with "
                      "GGML_METAL_TENSOR_DISABLE=1 and recordPersistentRunnerEnv "
                      "made that stick for the process. Every GGUF load until "
                      "this server restarts runs at roughly half the prefill. "
                      "The `detail=` above is the Metal error that triggered it.")
    return result("metal_tensor_runtime", PASS,
                  "no tensor-API fallback since this server started",
                  expected="no discovery fallback", actual="clean discovery")


# --------------------------------------------------------------------------
# 2b. Poison probe — the qwen2.5vl fp16-accumulate overflow canary (#214)
# --------------------------------------------------------------------------

def is_degenerate_decode(response, done_reason):
    """The #214 poison fingerprint: done_reason null, or one glyph repeated
    ('?'x31 on the clip path, '!'x31 on the 0.7.1 Go engine). A short or
    empty response is NOT this signature — the num_predict trap and
    think-budget exhaustion produce those and mean something else."""
    if done_reason is None:
        return True
    text = (response or "").strip()
    return len(text) > 5 and len(set(text)) == 1


def check_poison_probe(client, expect, profile_id,
                       container=None, log_cmd=None):
    """Send the synthetic 1.06x-fp16-ceiling checkerboard to the recorded
    model on a fresh slot and require a healthy decode, then a text-only
    follow-up on the same slot to require no poisoning residue.

    This is a defect-class canary, not an arch baseline: qwen2.5vl's vision
    tower carries final-block massive activations that overflow fp16 GEMM
    accumulation on CUDA/HIP (#214, measured). The launcher closes the class
    by injecting GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 into qwen2vl/qwen25vl runners
    (docs/maxusai/qwen25vl-cublas-f32-env.md); a build without that gate — or
    a container overriding it to f16 — fails this check deterministically."""
    if not expect:
        return result("poison_probe", SKIP,
                      "no poison-probe expectation recorded for this profile")
    model = expect["model"]
    if model not in client.tags():
        return result("poison_probe", FAIL, f"{model} is not on this server",
                      expected=model)
    client.unload(model)
    since = time.time() - 5
    try:
        trig = client.generate(model, "Describe this image in one sentence.",
                               images=[poison_image_b64()], num_predict=48,
                               num_ctx=8192, label="poison_probe")
        after = client.generate(model, "Reply with the single word OK.",
                                num_predict=8, num_ctx=8192,
                                label="poison_probe_after")
    except ProbeError as exc:
        return result("poison_probe", ERROR, str(exc))
    finally:
        client.unload(model)
    bad_trig = is_degenerate_decode(trig.get("response"), trig.get("done_reason"))
    bad_after = is_degenerate_decode(after.get("response"), after.get("done_reason"))
    if bad_trig or bad_after:
        where = "trigger request" if bad_trig else "follow-up (slot residue)"
        r = trig if bad_trig else after
        return result(
            "poison_probe", FAIL, f"degenerate decode on the {where}",
            expected="healthy decode of the synthetic checkerboard trigger",
            actual=f"done_reason={r.get('done_reason')!r} "
                   f"head={(r.get('response') or '')[:40]!r}",
            diagnosis="The fp16-accumulate cuBLAS path is live for this model: "
                      "the qwen25vl runner gate is missing from this binary or "
                      "overridden to f16 in the container environment. See "
                      "docs/maxusai/qwen25vl-cublas-f32-env.md and "
                      "docs/maxusai/qwen25vl-3b-poison-image-garbage-decode.md.")
    # Node-level corroboration, when the operator has enabled the meter
    # (llama/compat/801) and the harness can read this container's logs. The
    # decode verdict is downstream of the fault by the whole language model;
    # n_inf at ffn_down is the fault itself. Overflow that happens not to
    # produce a degenerate decode is invisible to the text check and caught
    # here, so this can only ever turn a PASS into a FAIL.
    node = _poison_node_evidence(container, since, log_cmd)
    if node.get("bad"):
        return result(
            "poison_probe", FAIL,
            f"decode looked healthy but {node['bad']} non-finite element(s) "
            f"reached {node['name']}",
            expected="no non-finite values at the vision tower's f16 matmuls",
            actual=node["line"],
            diagnosis="fp16 accumulation overflowed even though the text came "
                      "back readable — the gate is absent or partial. The "
                      "decode check alone would have passed this build. See "
                      "docs/maxusai/qwen25vl-cublas-f32-env.md.")
    return result(
        "poison_probe", PASS,
        f"1.06x-ceiling trigger decodes healthily "
        f"({len((trig.get('response') or '').strip())} chars, "
        f"done_reason={trig.get('done_reason')!r}); slot clean after"
        + node.get("note", ""),
        actual=(trig.get("response") or "")[:60])


def _poison_node_evidence(container, since, log_cmd=None):
    """Read CLIP_NODE_STATS lines this probe emitted, if the meter is on.

    Returns {} shaped as {"bad": int, "name": str, "line": str} on overflow,
    or {"note": str} describing why there is no node-level evidence. Absence
    of the meter is NOT a failure: it is off by default and most builds under
    test will not have OLLAMA_CLIP_NODE_STATS set.
    """
    if not container:
        return {"note": "; no node-level check (no container resolved)"}
    try:
        lines = [l for l in container_logs(container, since, log_cmd).splitlines()
                 if "CLIP_NODE_STATS" in l]
    except Exception as exc:                                  # noqa: BLE001
        return {"note": f"; no node-level check (log read failed: {exc})"}
    if not lines:
        return {"note": "; no node-level check (meter off — set "
                        "OLLAMA_CLIP_NODE_STATS=ffn_down to enable)"}
    worst = None
    for line in lines:
        kv = dict(p.split("=", 1) for p in line.split() if "=" in p)
        try:
            bad = int(kv.get("n_inf", 0)) + int(kv.get("n_nan", 0))
        except ValueError:
            continue
        if bad and (worst is None or bad > worst["bad"]):
            worst = {"bad": bad, "name": kv.get("name", "?"), "line": line.strip()[:160]}
    if worst:
        return worst
    return {"note": f"; node meter clean over {len(lines)} node(s)"}


# --------------------------------------------------------------------------

def check_mlx_payload_pin(profile, container, since, log_cmd=None, host=None):
    """Assert the running MLX payload is the one this profile was measured on.

    payload_pin does this for llama.cpp, but on mlx-metal that is the WRONG
    payload: those profiles set `patchset = []` because the compat patches do
    not apply, and each one names an MLX pin. Without this, a second MLX bump
    under an unchanged base version would match `version_pattern`, resolve the
    profile, and silently inherit ladders and budgets measured on different MLX
    — the b10091/b10353 accident payload_pin was written for.

    It also catches BINARY/PAYLOAD SKEW, which no version string can express:
    the MLX library is dlopen'd from libOllamaRoots(), which falls back to the
    repo's build/lib/ollama, so an ollama binary does not carry its MLX with it.
    Measured 2026-08-30: the archived 0.33.0 binary, run after the repo was
    rebuilt at MLX c793734, reported 0.32.1-37-gc793734 and this check failed it
    against 27fec909 — old Go, new MLX, a pairing nothing was measured on.

    Reading the value needs log access: a container, or a --log-cmd, which is
    how the native macOS path supplies it. probes.mlx_build enforces the time
    window PER LINE rather than trusting the fetch command to have honoured
    {since} — a `cat` template drops the window entirely; see the note there.
    """
    name = "mlx_payload_pin"
    expected = profile.get("mlx_build")
    if not expected:
        return result(name, SKIP,
                      "profile records no mlx_build to assert against",
                      diagnosis="Add mlx_build (the MLX_VERSION commit this "
                                "profile was measured on) so an MLX bump fails "
                                "loudly instead of inheriting stale "
                                "expectations. Platforms with no MLX payload "
                                "leave it unset and keep this skip.")
    if not container and not log_cmd:
        return result(name, SKIP,
                      "no container and no --log-cmd; cannot read the engine "
                      "init line",
                      expected=expected,
                      diagnosis="Pass --log-cmd 'cat <serve log>' on a native "
                                "host so the MLX pin is asserted rather than "
                                "assumed.")
    try:
        actual, seen = mlx_build(container, since, log_cmd)
    except Exception as exc:
        return result(name, ERROR, f"could not read logs: {exc}",
                      expected=expected)

    # A CUDA profile pins the MLX payload too — these images ship mlx_cuda_v13
    # beside llama.cpp's — but its preflight loads llama.cpp models, so no MLX
    # runner starts and no engine-init line appears. Measured 2026-09-12: that
    # turned the pin into "no MLX engine-init line" and failed a correct
    # payload. Fall back to the shipped library's own version string, the way
    # llama_cpp_build reads llama-server. It cannot see binary/payload skew,
    # only a live load can, so the summary says which source answered.
    source = "the runner's engine-init line"
    native_why = None  # why the native fallback, when tried, read nothing
    if actual is None and not seen and container and not log_cmd:
        actual = mlx_build_payload(container)
        if actual:
            source = ("the shipped libmlx.so — no MLX request ran in this "
                      "window, so binary/payload skew is not covered")
    elif (actual is None and not container
          and not str(profile.get("platform", "")).startswith("mlx-")):
        # The same fallback on a native host, which has no container to exec
        # into: the MLX library the LISTENING EXECUTABLE loads, found the way
        # mlx/dynamic.go finds it. Only where the run loads no MLX model: on
        # an mlx-* platform the engine-init line belongs in the window, and a
        # missing one is the log problem the FAILs below describe. A native
        # --log-cmd reads the whole journal or serve log, so engine-init lines
        # from earlier loads are normal here; they say nothing about this run
        # and do not stop the read.
        port, exe, native_why = native_ollama_exe(host)
        payload, lib = native_mlx_build(exe) if exe else (None, None)
        if payload:
            actual = payload
            source = (f"the shipped {lib}, loaded by the executable listening "
                      f"on :{port} — no MLX request ran in this window, so "
                      f"binary/payload skew is not covered")
            if seen:
                source += (f"; the log's {seen} engine-init line(s) fall "
                           f"outside this run's window")
        elif exe:
            native_why = f"{exe} loads no MLX library that could be read"

    # FAIL, not SKIP, for the reason check_payload_proof already FAILs here:
    # this check only runs where a pin is declared, so the payload is one the
    # profile claims to have been measured on. SKIP is not counted against the
    # exit code, so a deploy gated on it goes green with the pin unasserted.
    if actual is None:
        if seen:
            return result(
                name, FAIL,
                f"{seen} MLX engine-init line(s) found, none inside this run's "
                f"window", expected=expected,
                diagnosis="Those lines predate this run, so they describe a "
                          "PREVIOUS server process and not the payload under "
                          "test — the stale-log read that a --log-cmd catting "
                          "an accumulating file produces. Truncate or rotate "
                          "the serve log before the run."
                          + (f" The library fallback read nothing: {native_why}."
                             if native_why else ""))
        return result(
            name, FAIL, "no MLX engine-init line in the log window, and no MLX "
                        "payload to read",
            expected=expected,
            diagnosis='The runner logs "MLX engine initialized" when the MLX '
                      "runner starts. None appeared, and libmlx.so could not be "
                      "read from the container or from beside the listening "
                      "executable either: either nothing loaded on the MLX path "
                      "and the build ships no MLX payload, or --log-cmd points "
                      "at the wrong file. Nothing was verified — this is not a "
                      "pass."
                      + (f" Natively: {native_why}." if native_why else ""))

    short, dirty = mlx_describe_commit(actual)
    if dirty:
        return result(
            name, FAIL, f"MLX was built from a dirty tree ({actual})",
            expected=expected, actual=actual,
            diagnosis="`git describe --dirty` means the MLX source carried "
                      "uncommitted changes at build time, so the payload is not "
                      "the pinned commit whatever sha it reports — exactly the "
                      "modified-payload case this check exists to catch.")
    if not short:
        return result(
            name, FAIL,
            f"MLX reports {actual}, which carries no commit to check against "
            f"the pin", expected=expected, actual=actual,
            diagnosis="The build passes --long, which guarantees a -g<sha> "
                      "suffix even at an exact tag, so a missing suffix means "
                      "--always fired with no reachable tag. The payload cannot "
                      "be identified.")
    if not sha_prefix_match(expected, short):
        return result(
            name, FAIL, "MLX payload is not the one measured",
            expected=expected, actual=actual,
            diagnosis="The MLX payload changed. Every ladder and budget in this "
                      "profile was measured on a different MLX. Re-measure "
                      "deliberately and add a new profile with provenance (ADR "
                      "0011) — do NOT edit values to go green.")
    # The commit alone does not name the payload once the fork carries MLX
    # patches (ADR 0051): the stamp's -carry.<id> does, and the profile records
    # the id it was measured with as mlx_carry. Both directions fail — patches
    # the profile never saw, and a profile measured with patches the build lacks.
    carry, expected_carry = mlx_describe_carry(actual), profile.get("mlx_carry")
    if carry != expected_carry:
        have = (f"carries MLX patch set {carry}" if carry
                else "carries no MLX patches")
        want = (f"patch set {expected_carry}" if expected_carry
                else "the unpatched pin")
        return result(
            name, FAIL, f"MLX payload {have}; the profile was measured on {want}",
            expected=(f"{expected} carry.{expected_carry}" if expected_carry
                      else expected),
            actual=actual,
            diagnosis="A carried patch (mlx/compat/mlx*/) changes the MLX "
                      "payload under an unchanged MLX_VERSION, and the stamp's "
                      "-carry.<id> names the set. Measure the build that carries "
                      "it and record the id as mlx_carry in a profile with "
                      "provenance (ADR 0011, ADR 0051) — do NOT copy an id in "
                      "to go green.")
    carried = f", carrying MLX patch set {carry}" if carry else ""
    return result(name, PASS,
                  f"MLX build {short} matches the measured payload ({actual}"
                  f"{carried}), from {source}",
                  expected=expected, actual=actual)


# --------------------------------------------------------------------------
# 3. Payload patch proof — from the MODEL-LOAD LOG, never the binary
# --------------------------------------------------------------------------

def check_aspect_ladder(client, expect, arch):
    """Token counts across ASPECT RATIOS, the axis ladder_sizes does not vary.

    ladder_sizes is five 16:9 geometries, so it moves image SIZE only. A
    budget-fill arch scales any input to the same grid, which makes all five
    rungs mathematically identical for gemma4 — "5/5 geometries within +/-2"
    reporting one degree of freedom as five. Measured on 0.33.2-maxusai-2b95b4a5,
    gemma4:12b moves 1058-1102 once the ratio changes, so the coverage is real
    and the ladder simply never reached it.

    Deliberately a SEPARATE expectation rather than more rungs in ladder_sizes:
    that list is global, and every measured ladder in this file was taken at
    those five geometries. Widening it would invalidate every profile the matrix
    spans, including hosts that cannot be re-measured from here. Profiles
    without an aspect_ladder skip, so this is additive.
    """
    name = "aspect_ladder"
    cfg = expect.get("aspect_ladder")
    if not cfg:
        return result(name, SKIP, "no aspect-ladder expectation recorded",
                      arch=arch)
    tol = expect.get("ladder_tolerance", 2)
    try:
        prefix, _, _ = client.image_prefix(expect["model"])
    except Exception:
        # StubClient and older probes have no image_prefix; the ladder check
        # passes a baseline through the same argument, so fall back to 0 rather
        # than failing a run over a helper that is not needed for the delta.
        prefix = 0
    failures, seen = [], {}
    for size, want in sorted(cfg.items()):
        try:
            got, _ = client.visual_tokens(expect["model"], size, prefix)
        except ProbeError as exc:
            return result(name, ERROR, f"{size}: {exc}", arch=arch)
        seen[size] = got
        if abs(got - want) > tol:
            failures.append(f"{size}: expected {want}, got {got}")
    if failures:
        return result(
            name, FAIL, "; ".join(failures), arch=arch,
            expected=cfg, actual=seen,
            diagnosis="Image sizing moved on an aspect ratio the 16:9 ladder "
                      "cannot see. Re-measure deliberately and update this "
                      "profile with provenance (ADR 0011) — do NOT edit values "
                      "to go green.")
    return result(name, PASS,
                  f"{len(seen)}/{len(cfg)} aspect ratios within +/-{tol}",
                  arch=arch, expected=cfg, actual=seen)


def check_payload_proof(expect, arch, container, since, log_cmd=None):
    """N == max_tokens * S^2 where S = patch_size * n_merge.

    Static inspection of libmtmd.so is explicitly NOT used: `strings` is absent
    from the ollama images so in-container greps return misleading zeros, and
    <img>/</img> literals appear in stock too (InternVL uses them). An RTTI
    occurrence-count delta was suggestive but never proof.
    """
    name = "payload_proof"
    # Two different skips wore the same message. "No container resolved" is a
    # fact about THIS run — bring one and the check runs. On a platform whose
    # runner emits no load_hparams line at all, no run will ever read these
    # budgets, and reporting that as a missing container invites the next
    # operator to go looking for one. The block says which it is.
    #
    # The second is decided first, container or not. The MLX runner writes no
    # load_hparams line on either backend, so on mlx-cuda, whose profile has a
    # container image, reading the log could only FAIL on a line nothing emits.
    # Measured 2026-09-30 on an H100: all 72 pixel lines in the journal followed
    # a llama-server launch, and none followed any of the 20 MLX runner launches.
    if expect.get("budgets_observed") is False:
        return result(
            name, SKIP,
            "budget/pixel values are not observable on this platform",
            arch=arch,
            diagnosis="This block's budgets were established without a load "
                      "log (the MLX runner emits none, on either backend) and "
                      "are recorded as budgets_observed = false. Nothing here is "
                      "waiting on a container; the block says how the values "
                      "were established.")
    if not container:
        return result(name, SKIP, "no container resolved; cannot read the load log",
                      arch=arch)

    expect_absent = expect.get("expect_no_pixel_log_line", False)
    try:
        logs = container_logs(container, since, log_cmd)
    except Exception as exc:
        return result(name, ERROR, f"could not read logs: {exc}", arch=arch)

    lines = parse_pixel_lines(logs)

    if expect_absent:
        # An unpatched projector never calls set_limit_image_tokens(), leaving the
        # values at the -1 sentinel, and the log lines are gated on value > 0.
        # Absence is the proof.
        if lines:
            return result(name, FAIL,
                          "pixel budget logged, but this payload should have none",
                          arch=arch, expected="no image_*_pixels line",
                          actual=[f"{d['kind']}={d['value']}" for d in lines],
                          diagnosis="This profile describes a pre-002 payload where "
                                    "the flags are inert. A budget line means the "
                                    "wrong payload is deployed.")
        return result(name, PASS, "no pixel budget logged, as expected for this payload",
                      arch=arch, expected="no image_*_pixels line", actual="absent")

    want = {"min": expect["image_min_pixels"], "max": expect["image_max_pixels"]}
    stride, bmin, bmax = (expect["patch_stride"], expect["budget_min_tokens"],
                          expect["budget_max_tokens"])
    derivation = (f"min {bmin}*{stride}^2={want['min']}, "
                  f"max {bmax}*{stride}^2={want['max']}")

    if not lines:
        return result(name, FAIL, "no load_hparams pixel budget in the fresh log",
                      arch=arch, expected=derivation, actual="no matching log line",
                      diagnosis="Either the model never loaded during this run (so "
                                "no fresh load_hparams block was emitted), or the "
                                "payload lacks the budget patch entirely.")

    # Which bounds this arch's flags actually set. Both, for the arches whose
    # visionServerArgs case passes --image-min-tokens AND --image-max-tokens
    # (gemma4, nemotron_h_omni, and the qwen VL family since the v0.40.25 fold).
    # Before that fold the qwen VL family passed only the min, and its max was
    # llama.cpp's own set_limit_image_tokens(8, 4096); its older profiles say
    # custom_bounds = ["min"]. Demanding "(custom value)" on a bound no flag
    # sets makes a correct build fail, so the arch declares what to expect.
    #
    # Checked in BOTH directions. A bound declared uncustomised that starts
    # logging as custom means a flag began being passed, which is as much a
    # change as one going missing — and silently tolerating it would hide the
    # arch gate being edited.
    custom_bounds = set(expect.get("custom_bounds", ["min", "max"]))

    # ---- attribute blocks to the load that emitted them ---------------------
    # Two models resident on one server interleave their loads in one window,
    # and "the last block in log order" then belongs to whichever model loaded
    # last — the 2026-09-02 deploy smoke failed a healthy gemma4 against
    # qwen3.8's (correct) 1048576/4194304 exactly this way, on a serving
    # container that (rightly) does not run with OLLAMA_MAX_LOADED_MODELS=1.
    #
    # A block is this arch's iff its runner-launch line carries the very flags
    # this check verifies (--image-*-tokens equal to the declared budgets, on
    # exactly the bounds custom_bounds says the arch passes) AND the block's
    # patch_size*n_merge equals the declared patch_stride — the flags alone
    # collide (qwen35 and qwen2.5vl both pass only --image-min-tokens 1024;
    # strides 32 vs 28 split them). A pinned probe launches with min == max
    # flags and so never matches an arch's default budget, which preserves the
    # pinned belt-and-braces below by construction.
    #
    # A window with NO launch line keeps the old whole-window grading: the
    # forced fresh load always brings its launch line, so that fallback only
    # serves stale-tail windows, where nothing better is knowable.
    segments = parse_load_segments(logs)
    launches = [seg for seg in segments if seg["launch"]]
    if launches:
        want_min = bmin if "min" in custom_bounds else None
        want_max = bmax if "max" in custom_bounds else None

        def ours(seg):
            return (seg["min_tokens"] == want_min
                    and seg["max_tokens"] == want_max
                    and seg["patch_size"] is not None
                    and seg["n_merge"] is not None
                    and seg["patch_size"] * seg["n_merge"] == stride)

        mine = [seg for seg in launches if ours(seg)]
        scoped = [d for seg in mine for d in seg["pixels"]]
        if not scoped:
            foreign = sum(1 for seg in launches if not ours(seg))
            return result(
                name, FAIL,
                f"no load of this arch's model in the fresh log window",
                arch=arch, expected=derivation,
                actual=f"{foreign} unrelated load(s), 0 matching",
                diagnosis=f"{foreign} load(s) of other models seen in the "
                          "window; their pixel blocks must not be graded "
                          "against this arch. Either this arch's model never "
                          "loaded during this run, or its launch flags / "
                          "patch stride no longer match the expectations "
                          "block — which is a finding, not noise.")
        lines = scoped

    # Pair the lines into (min, max) blocks in log order — one per model load —
    # and read the last DEFAULT-budget block. A pinned probe legitimately logs
    # min == max, which is not what this check is about. payload_proof already
    # runs before any pinned probe, so this is belt-and-braces against a future
    # reordering silently turning a pinned block into the "proof".
    blocks, cur = [], {}
    for d in lines:
        if d["kind"] in cur:
            blocks.append(cur)
            cur = {}
        cur[d["kind"]] = d
    if cur:
        blocks.append(cur)

    def is_pinned(b):
        return ("min" in b and "max" in b
                and b["min"]["value"] == b["max"]["value"])

    usable = blocks
    if want["min"] != want["max"]:
        usable = [b for b in blocks if not is_pinned(b)] or blocks
    got = usable[-1] if usable else {}

    bad = []
    for kind, value in want.items():
        if kind not in got:
            bad.append(f"{kind}: missing")
        elif got[kind]["value"] != value:
            bad.append(f"{kind}: expected {value}, got {got[kind]['value']}")
        elif kind in custom_bounds and not got[kind]["custom"]:
            bad.append(f"{kind}: value right but not marked '(custom value)' — "
                       f"the flags were not applied")
        elif kind not in custom_bounds and got[kind]["custom"]:
            bad.append(f"{kind}: marked '(custom value)' but this arch passes no "
                       f"flag for it — the arch gate changed")
    actual = {k: f"{v['value']}{' (custom value)' if v['custom'] else ''}"
              for k, v in got.items()}
    if bad:
        return result(name, FAIL, "; ".join(bad), arch=arch,
                      expected=derivation, actual=actual,
                      diagnosis="The Go binary passes the flags but the llama.cpp "
                                "payload is not honouring them, or the budget "
                                "defaults changed without this file being updated.")
    marked = "/".join(sorted(custom_bounds)) if custom_bounds else "neither bound"
    return result(name, PASS,
                  f"budget logged as custom on {marked} ({derivation})",
                  arch=arch, expected=derivation, actual=actual)


# --------------------------------------------------------------------------
# 4. Token ladder — PER-ARCH verdict logic
# --------------------------------------------------------------------------

def check_ladder(client, expect, arch, sizes, baseline, tol_default=2):
    """Same image at five 16:9 geometries, delta against the text-only baseline.

    The verdict is per-arch and MUST NOT be shared. A flat ladder means an
    unpatched payload for nemotron (dynamic resolution never engaged) but is the
    CORRECT result for gemma4 under 004, which budget-fills every image to the
    ceiling. A shared heuristic gets this exactly backwards.
    """
    model = expect["model"]
    want = expect["ladder"]
    tol = expect.get("ladder_tolerance", tol_default)
    scaling = expect["scaling"]

    got, rows = [], []
    for size, exp in zip(sizes, want):
        try:
            delta, resp = client.visual_tokens(model, size, baseline)
        except ProbeError as exc:
            return result("token_ladder", ERROR, f"{size}: {exc}", arch=arch)
        got.append(delta)
        rows.append({"size": size, "expected": exp, "actual": delta,
                     "delta": delta - exp, "ok": abs(delta - exp) <= tol,
                     "queue_wait_s": resp["_queue_wait_s"]})

    is_flat = len(set(got)) == 1
    mismatches = [r for r in rows if not r["ok"]]

    diagnosis = None
    if mismatches:
        if scaling == "dynamic" and is_flat:
            diagnosis = (f"Ladder is FLAT at {got[0]} on an arch whose payload "
                         f"should scale with resolution — the dynamic-resolution "
                         f"patch is not in this payload (the Go flags are parsed "
                         f"but inert). This is the unpatched-payload signature.")
        elif scaling == "flat" and not is_flat:
            diagnosis = ("Ladder VARIES on an arch that should budget-fill to a "
                         "constant — the 004 budget-fill behaviour is missing, or "
                         "the ceiling changed.")
        else:
            diagnosis = ("Values moved but the shape is right: most likely a "
                         "budget or preprocessing change. Re-measure and update "
                         "expectations.toml if the new numbers are intended.")

    status = PASS if not mismatches else FAIL
    summary = (f"{len(rows) - len(mismatches)}/{len(rows)} geometries within +/-{tol}"
               + (f" (shape: {'flat' if is_flat else 'scaling'}, expected {scaling})"
                  if mismatches else ""))
    return result("token_ladder", status, summary, arch=arch,
                  expected=dict(zip(sizes, want)), actual=dict(zip(sizes, got)),
                  diagnosis=diagnosis, rows=rows, shape="flat" if is_flat else "scaling",
                  expected_shape=scaling)


# --------------------------------------------------------------------------
# 5. Pinned-budget probe — the 005 defect class
# --------------------------------------------------------------------------

def check_pinned_image_token_budget(client, expect, arch, baseline, marker_allowance=2):
    """image_min_tokens == image_max_tokens. Pre-005, nemotron pinned to 3328
    delivered 3390 — 60 grid tokens over its own ceiling.

    Two independent assertions:
      1. the exact measured regression value, and
      2. the class invariant `delivered - markers <= ceiling`, which catches a
         NEW overshoot at a number nobody has measured yet.
    """
    pin = expect.get("pinned")
    name = "pinned_image_token_budget"
    # An arch can be structurally unable to pin, which is not the same as nobody
    # having measured it yet. visionServerArgs is arch-gated: gemma4 and
    # nemotron_h_omni build their flags from the request options, while the qwen
    # VL family returns a fixed --image-min-tokens and never reads opts, so
    # image_min_tokens/image_max_tokens are inert there. Saying "not yet
    # measured" would send someone to measure something that cannot move.
    na = expect.get("pinned_not_applicable")
    if na and not pin:
        return result(name, SKIP, f"pinned budget does not apply to this arch: {na}",
                      arch=arch)
    if not pin:
        return result(name, SKIP,
                      "no pinned-budget expectation recorded for this arch",
                      arch=arch,
                      diagnosis="Omitted deliberately: the 005 defect was found on "
                                "nemotron and this arch's probe has not been "
                                "measured. See README.md to add one.")

    model, size, pinv = expect["model"], pin["size"], pin["pin_tokens"]
    tol = pin.get("tolerance", 4)
    ceiling = expect["budget_max_tokens"]
    sub = []

    # --- pinned arm (forces a runner reload; grouped by the caller) ---
    try:
        delta, _ = client.visual_tokens(model, size, baseline,
                                        image_min_tokens=pinv, image_max_tokens=pinv)
    except ProbeError as exc:
        return result(name, ERROR, f"pinned probe failed: {exc}", arch=arch)

    want = pin["expect_tokens"]
    exact_ok = abs(delta - want) <= tol
    sub.append({"arm": "pinned", "pin": pinv, "expected": want, "actual": delta,
                "ok": exact_ok})

    grid = delta - marker_allowance
    ceiling_ok = True
    if pin.get("enforce_ceiling_invariant", True):
        ceiling_ok = grid <= ceiling
        sub.append({"arm": "ceiling_invariant",
                    "expected": f"grid <= {ceiling}", "actual": grid,
                    "ok": ceiling_ok})

    # --- unpinned control, same image, same run ---
    control_ok = True
    if "control_expect_tokens" in pin:
        ctol = pin.get("control_tolerance", 4)
        try:
            cdelta, _ = client.visual_tokens(model, size, baseline)
        except ProbeError as exc:
            return result(name, ERROR, f"control probe failed: {exc}", arch=arch)
        cwant = pin["control_expect_tokens"]
        control_ok = abs(cdelta - cwant) <= ctol
        sub.append({"arm": "unpinned_control", "expected": cwant, "actual": cdelta,
                    "ok": control_ok})

    diagnosis = None
    if not ceiling_ok:
        diagnosis = (f"OVERSHOOT: pinned to {pinv} but delivered {grid} grid tokens "
                     f"({delta} incl. markers) — {grid - ceiling} over the ceiling. "
                     f"This is the 005 defect class; the pinned dyn_size path is "
                     f"not clamping. Check llama/compat/005-*.patch is applied.")
    elif not exact_ok:
        diagnosis = (f"Pinned cost moved ({want} -> {delta}) but stays under the "
                     f"ceiling, so this is a behaviour change, not the 005 defect. "
                     f"Re-measure and update expectations.toml if intended.")
    elif not control_ok:
        diagnosis = ("The unpinned control moved while the pinned arm held — a "
                     "pinned probe leaked into the default budget, or the default "
                     "changed.")

    status = PASS if (exact_ok and ceiling_ok and control_ok) else FAIL
    return result(name, status,
                  f"pinned {pinv} -> {delta} (ceiling {ceiling}, +{marker_allowance} markers)",
                  arch=arch, expected=want, actual=delta, diagnosis=diagnosis, arms=sub)


# --------------------------------------------------------------------------
# 6. think + format non-empty
# --------------------------------------------------------------------------

def schema_violations(obj, schema, path="$"):
    """Violations of a DELIBERATE SUBSET of JSON Schema: type (object/array/
    string/integer/number/boolean), properties, required, items.

    Hand-written because the harness takes no third-party dependency, and
    because the subset is the point: these probes assert that constrained
    decoding produced the requested SHAPE, not that a general validator agrees.
    Anything outside the subset is ignored rather than guessed at — an unknown
    keyword must not manufacture a failure.

    bool is checked before int on purpose: in Python True is an int, so a
    boolean would otherwise satisfy {"type": "integer"}.
    """
    out = []
    t = schema.get("type")
    if t == "object" and not isinstance(obj, dict):
        return [f"{path}: expected object, got {type(obj).__name__}"]
    if t == "array" and not isinstance(obj, list):
        return [f"{path}: expected array, got {type(obj).__name__}"]
    if t == "string" and not isinstance(obj, str):
        return [f"{path}: expected string, got {type(obj).__name__}"]
    if t == "boolean" and not isinstance(obj, bool):
        return [f"{path}: expected boolean, got {type(obj).__name__}"]
    if t == "integer" and (isinstance(obj, bool) or not isinstance(obj, int)):
        return [f"{path}: expected integer, got {type(obj).__name__}"]
    if t == "number" and (isinstance(obj, bool)
                          or not isinstance(obj, (int, float))):
        return [f"{path}: expected number, got {type(obj).__name__}"]

    if isinstance(obj, dict):
        for key in schema.get("required", []):
            if key not in obj:
                out.append(f"{path}: missing required key {key!r}")
        for key, sub in (schema.get("properties") or {}).items():
            if key in obj:
                out.extend(schema_violations(obj[key], sub, f"{path}.{key}"))
    if isinstance(obj, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(obj):
            out.extend(schema_violations(item, schema["items"], f"{path}[{i}]"))
    return out


def check_think_format(client, expect, arch, min_num_predict):
    """Stock returns an empty `response` for nemotron3/qwen3.6 when think:true is
    combined with format:"json". The fork emits valid JSON after thinking.

    num_predict is floored: at 120 three probes returned response:"" with
    eval_count exactly 120 — the whole allowance spent inside an unclosed
    thinking block. That reads as a vision failure and is not one, so `thinking`
    is judged alongside `response`.
    """
    cfg = expect.get("think_format")
    name = "think_format"
    if not cfg:
        return result(name, SKIP, "no think+format expectation recorded", arch=arch)

    np_ = cfg.get("num_predict", min_num_predict)
    if np_ < min_num_predict:
        return result(name, ERROR,
                      f"num_predict {np_} is below the enforced floor {min_num_predict}",
                      arch=arch,
                      diagnosis="Refusing to run: a low num_predict manufactures a "
                                "false vision failure. Raise it in expectations.toml.")
    # The schema describes the shape this prompt ALREADY asks for, deliberately.
    # A schema is only meaningful if the prompt requests the same object — but
    # the prompt must also stay the one the recorded token counts were measured
    # on. Asking for a different shape (measured 2026-08-30: "count the coloured
    # shapes and name each colour") sent gemma4:12b into runaway thinking, 4000
    # tokens and an empty response, so the probe failed a healthy build. Keep
    # the task fixed; constrain its shape.
    try:
        resp = client.generate(
            expect["model"],
            "List three visual facts about this image as JSON: "
            '{"facts": ["...", "...", "..."]}',
            images=[ladder_image_b64("1024x576")], num_predict=np_,
            think=True, fmt=(cfg.get("schema") or "json"), label="think_format")
    except ProbeError as exc:
        return result(name, ERROR, str(exc), arch=arch)

    body = (resp.get("response") or "").strip()
    thinking = (resp.get("thinking") or "").strip()
    eval_count = resp.get("eval_count", 0)

    failures, diagnosis = [], None
    if cfg.get("require_nonempty_response", True) and not body:
        failures.append("response is empty")
        if eval_count >= np_:
            diagnosis = (f"eval_count ({eval_count}) hit num_predict ({np_}) with an "
                         f"empty response and {len(thinking)} chars of thinking — "
                         f"NOT a vision failure. This gate samples at temperature 0, "
                         f"which is off-policy for thinking mode and can stop "
                         f"reasoning from ever terminating; raising num_predict does "
                         f"NOT fix that (measured: five num_ctx rungs to 128K, never "
                         f"converged). Re-run the probe with the model card's "
                         f"sampling before touching the budget — see "
                         f"docs/maxusai/runaway-reasoning-under-think.md. Only if it "
                         f"still caps on-policy is the budget genuinely too low.")
        else:
            diagnosis = (f"Generated {eval_count} tokens then emitted no JSON body, "
                         f"well under the {np_} budget. That is the stock "
                         f"think+format signature — the fork's fix is missing.")
    if cfg.get("require_nonempty_thinking", False) and not thinking:
        failures.append("thinking is empty")
    if cfg.get("require_valid_json", True) and body:
        try:
            parsed = json.loads(body)
        except Exception as exc:
            failures.append(f"response is not valid JSON: {exc}")
        else:
            # A schema turns this from "did it parse" into "is it the shape we
            # asked for". Without it, ADR 0033's grammar engine was gated by
            # json.loads() alone, and a regression emitting well-formed JSON of
            # the wrong shape — the exact failure constrained decoding prevents
            # — passed clean.
            if cfg.get("schema"):
                failures.extend(schema_violations(parsed, cfg["schema"]))

    status = PASS if not failures else FAIL
    return result(name, status,
                  "; ".join(failures) if failures
                  else f"valid JSON after thinking ({eval_count} tokens)",
                  arch=arch,
                  expected="non-empty JSON response with think:true + format:json",
                  actual={"response_chars": len(body), "thinking_chars": len(thinking),
                          "eval_count": eval_count},
                  diagnosis=diagnosis)


# --------------------------------------------------------------------------
# 7. Extraction quality — delegates scoring to the existing vision_suite.py
# --------------------------------------------------------------------------

def quality_eligible(scores, tests=None):
    """Split suite scores into (eligible-for-quality, capped-arm-names).

    A capped arm scores json_valid: False as a side effect of truncation, so
    counting it in the quality denominator misattributes a harness setting to
    the model (ADR 0012 conv 9). `tests` scopes the split to THIS run's
    requested arms: the scores file is shared per (platform, arch) tag and
    vision_suite resumes into it, so without the scope a capped arm left by
    another profile's test list fails a run that never asked for it.
    Delegates to the suite's own was_capped — the ONE definition (SPEC H5);
    this file was the third consumer reading raw score fields around it. The
    import lives here rather than at module top because release lineages
    carry preflight/ without the suite — and on those lineages check_quality
    has already SKIPped before scoring.

    A block ended on a loop verdict (LOOP_DETECT=1, ADR 0049) is neither: it
    was scored on output cut at the loop. quality_looped names it.
    """
    if SUITE_DIR not in sys.path:
        sys.path.insert(0, SUITE_DIR)
    from summarize_engine_compare import loop_verdict, was_capped
    eligible, capped = {}, []
    for name, blk in scores.items():
        if tests is not None and name not in tests:
            continue
        if not isinstance(blk, dict) or "error" in blk:
            continue
        if loop_verdict(blk):
            continue
        if was_capped(blk):
            capped.append(name)
        else:
            eligible[name] = blk
    return eligible, capped


def quality_looped(scores, tests=None):
    """This run's arms that ended on a loop verdict, as "<arm> (loop:<kind>)".

    LOOP_DETECT reaches vision_suite through the inherited environment, so a
    preflight can record one. It is a finding about the model, not a score:
    reported as a failure by name, outside every quality ratio."""
    if SUITE_DIR not in sys.path:
        sys.path.insert(0, SUITE_DIR)
    from summarize_engine_compare import loop_verdict
    return [f"{name} ({loop_verdict(blk)})" for name, blk in scores.items()
            if (tests is None or name in tests) and isinstance(blk, dict)
            and "error" not in blk and loop_verdict(blk)]


def check_quality(host, quality, expect, arch, tag, timeout=5400):
    """Runs vision_suite.py and applies thresholds to the scores it already
    computes. The suite reports; this turns the report into a verdict."""
    name = "extraction_quality"
    if not quality or quality.get("status") != "measured":
        return result(name, SKIP, "no quality thresholds recorded for this arch",
                      arch=arch)

    tests = quality.get("tests", ["scene_single", "document_single"])
    model = expect["model"]

    # The harness is cherry-picked to lineages that do not carry the whole vision
    # suite (release/0.32.1-dynres has preflight/ but no vision_suite.py). Skip
    # with a reason rather than erroring — a missing scorer is not a build defect,
    # and reporting it as one is the false-failure class this harness exists to
    # remove. Token and payload checks are unaffected.
    if not os.path.exists(os.path.join(SUITE_DIR, "vision_suite.py")):
        return result(name, SKIP, "vision_suite.py is not present in this tree",
                      arch=arch,
                      diagnosis="Extraction scoring is delegated to the vision "
                                "suite, which is not on every lineage. Run the "
                                "quality arm from a tree that carries it.")

    # visimgs/ is gitignored, so on a fresh clone vision_suite.py fails at import
    # (it loads ground_truth.json at module level). Generate the scenes first.
    ground_truth = os.path.join(SUITE_DIR, "visimgs", "ground_truth.json")
    if not os.path.exists(ground_truth):
        gen = subprocess.run(["python3", "gen_scenes.py"], cwd=SUITE_DIR,
                             capture_output=True, text=True, timeout=600)
        if not os.path.exists(ground_truth):
            return result(name, ERROR, "could not generate scenes for the quality run",
                          arch=arch,
                          actual=(gen.stdout + gen.stderr)[-400:],
                          diagnosis="gen_scenes.py needs Pillow and the DejaVu fonts "
                                    "(/usr/share/fonts/truetype/dejavu/). Install them "
                                    "or run without --quality.")

    env = dict(os.environ, THINK="false", NUM_PREDICT="2200",
               ONLY_TESTS=",".join(tests), HTTP_TIMEOUT=str(timeout))
    scores_path = os.path.join(SUITE_DIR, f"scores_{tag}.json")
    try:
        proc = subprocess.run(
            ["python3", "vision_suite.py", host, tag, model],
            cwd=SUITE_DIR, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return result(name, ERROR, f"vision_suite.py exceeded {timeout}s", arch=arch,
                      diagnosis="A whole-suite timeout with a healthy server is the "
                                "queue-starvation signature — check for another "
                                "client on this endpoint.")
    if not os.path.exists(scores_path):
        return result(name, ERROR, "vision_suite.py wrote no scores file", arch=arch,
                      actual=(proc.stdout or proc.stderr)[-600:])

    with open(scores_path) as fh:
        scores = json.load(fh)

    metrics, failures = {}, []
    eligible, capped_arms_ = quality_eligible(scores, tests=tests)
    valid = [bool(s.get("json_valid")) for s in eligible.values()]
    errored = [t for t, s in scores.items()
               if (t in tests) and isinstance(s, dict) and "error" in s]
    if errored:
        failures.append(f"tests errored: {', '.join(errored)}")
    if capped_arms_:
        # Capped is not a quality verdict — it is an unfinished measurement.
        # Surfaced so a run with capped arms cannot read as fully assessed.
        failures.append(f"arms capped, not scored: {', '.join(capped_arms_)} "
                        f"(raise NUM_PREDICT / the ladder)")
    looped = quality_looped(scores, tests=tests)
    if looped:
        failures.append(f"arms ended on a loop verdict, not scored: {', '.join(looped)}")
    if valid:
        metrics["json_valid"] = sum(valid) / len(valid)
        if metrics["json_valid"] < quality.get("min_json_valid", 1.0):
            failures.append(f"json_valid {metrics['json_valid']:.2f} "
                            f"< {quality['min_json_valid']}")
    scene = eligible.get("scene_single", {})
    if scene.get("labels_total"):
        metrics["label_recall"] = scene["labels_found"] / scene["labels_total"]
        floor = quality.get("min_label_recall")
        if floor is not None and metrics["label_recall"] < floor:
            failures.append(f"label_recall {metrics['label_recall']:.2f} < {floor}")
    doc = eligible.get("document_single", {})
    if doc.get("items_total"):
        metrics["qty_price_exact"] = doc["qty_price_right"] / doc["items_total"]
        floor = quality.get("min_qty_price_exact")
        if floor is not None and metrics["qty_price_exact"] < floor:
            failures.append(f"qty_price_exact {metrics['qty_price_exact']:.2f} < {floor}")

    status = PASS if not failures else FAIL
    return result(name, status,
                  "; ".join(failures) if failures else
                  " ".join(f"{k}={v:.2f}" for k, v in metrics.items()),
                  arch=arch,
                  expected={k: v for k, v in quality.items()
                            if k.startswith("min_")},
                  actual={k: round(v, 3) for k, v in metrics.items()},
                  scores_file=os.path.relpath(scores_path, SUITE_DIR))


# --------------------------------------------------------------------------
# Endpoint exclusivity — queue starvation is invisible without this
# --------------------------------------------------------------------------

def check_exclusivity(client, threshold_s=10.0):
    """A vision_suite.py run once failed all three tests with "timed out" at
    exactly 3 x 1800s while the server was perfectly healthy — another client was
    saturating the single slot. A saturated endpoint reports a FALSE FAILURE, so
    contention is detected and named rather than measured through.

    Signal: wall-clock minus the server's own total_duration is time spent
    queued behind someone else's request. Every probe in the run already recorded
    one, so this is a verdict over the whole run rather than an extra request.
    """
    waits = client.queue_waits
    worst_label, worst = max(waits, key=lambda kv: kv[1]) if waits else ("", 0.0)
    loaded = []
    try:
        loaded = [m.get("name") for m in client.ps()]
    except ProbeError:
        pass

    if worst > threshold_s:
        return result(
            "endpoint_exclusive", CONTENTION,
            f"requests queued up to {worst:.1f}s behind another client "
            f"(worst: {worst_label})",
            expected=f"queue wait <= {threshold_s}s", actual=f"{worst:.1f}s",
            diagnosis="Another client is using this endpoint. Results from a "
                      "contended run are not trustworthy — a saturated single slot "
                      "produces timeouts that look like model failures. Stop the "
                      "other client (e.g. pilot_teacher_v3_exam.py) and re-run.",
            models_loaded=loaded)
    return result("endpoint_exclusive", PASS,
                  f"no contention detected (worst queue wait {worst:.1f}s)",
                  expected=f"queue wait <= {threshold_s}s", actual=f"{worst:.1f}s",
                  models_loaded=loaded)
