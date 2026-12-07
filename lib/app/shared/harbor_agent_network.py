"""Compose overlays shared by platform and standalone Harbor runs."""

import json

_HARBOR_EGRESS_GOST_READ_TIMEOUT = "3600s"


def _harbor_egress_gost_config_path() -> str:
    """Fixed path of the patched egress gost.yaml on the execution host.

    Written by every DeepSWE run's prepare command (idempotent overwrite,
    same lifecycle as the ownership compose) and bind-mounted read-only over
    the sidecar image's baked-in ``/opt/egress-sidecar/gost.yaml``.
    """
    return "/tmp/jiguang/inference/gost-egress-sidecar-readtimeout.yaml"


def _render_harbor_egress_gost_config() -> str:
    """Render the egress sidecar gost.yaml with an explicit read timeout.

    The sidecar image (harbor-prebuilt:harbor-docker-egress-control-sidecar
    --b1e6760734a9e6f6, gost 3.3.0) ships no ``readTimeout``, so the handler
    falls back to gost's built-in default of 15 seconds awaiting upstream
    response headers. mini-swe-agent issues non-streaming LLM calls whose
    generation routinely exceeds 15s before the first response byte, so the
    sidecar killed ~50% of requests (production 21cdf986: 87/87 trials
    errored with litellm "Connection error", model.patch all 0 bytes;
    reproduced verbatim on the test host — "read response: read tcp ...
    i/o timeout" at exactly 15s). An explicit nonzero ``readTimeout`` lifts
    the ceiling; ``0s`` does NOT work (gost parses zero as unset and keeps
    the 15s default).

    Content mirrors the image's baked-in gost.yaml (see the sync note in its
    header) with only the readTimeout line added; re-verify against the
    image whenever harbor upgrades the sidecar hash.
    """
    return f"""# addr, so_mark, and file.path must stay in sync with the constants in
# bin/network-policy (GOST_PORT, GOST_MARK, ALLOWLIST); the `reload` interval
# must stay below RELOAD_WAIT there.
services:
  - name: transparent-egress
    addr: ":12345"
    bypass: allowlist
    metadata:
      so_mark: 114514
    handler:
      type: red
      metadata:
        sniffing: true
        sniffing.timeout: 5s
        sniffing.fallback: true
        # Non-streaming LLM calls emit nothing until generation completes
        # (>15s is routine); gost's implicit 15s default kills them. Zero
        # would be parsed as unset, so use an explicit large value.
        readTimeout: {_HARBOR_EGRESS_GOST_READ_TIMEOUT}
    listener:
      type: red

bypasses:
  - name: allowlist
    whitelist: true
    reload: 1s
    file:
      path: /opt/egress-sidecar/allowlist.txt
"""


def _render_harbor_ownership_compose(
    benchmark_type: str, *, gost_config_path: str | None = None
) -> str:
    """Render the platform-owned overlay compose for a Harbor agent run.

    ``benchmark_type`` labels nested trial containers so cleanup only removes
    resources the platform owns (terminalbench / deepswe / swebench).

    Networking is scenario-scoped: Terminal-Bench keeps host networking in
    the platform-owned overlay (Harbor's host_network=True option appends
    docker-compose-host-network.yaml; some patched Harbor images already
    contain the same seccomp entry there, making Docker Compose reject the
    merged security_opt list as a duplicate). DeepSWE declares no-network
    egress control and SWE-Bench Harbor tasks are public-bridge, so both must
    leave ``network_mode`` unset — the egress sidecar (or the default bridge)
    then owns container networking.

    DeepSWE additionally mounts the patched gost.yaml over the egress
    sidecar's baked-in config: the sidecar's implicit 15s read timeout kills
    non-streaming LLM calls (see ``_render_harbor_egress_gost_config``).
    Compose merges per field, and Harbor's egress overlay (merged later)
    defines the sidecar's image/entrypoint/caps but no ``volumes``, so this
    mount survives the merge. Only the DeepSWE overlay may define the
    sidecar service: Terminal-Bench (host network) and SWE-Bench (public
    bridge) never inject it, and a sidecar service without the egress
    overlay's ``image`` would make the merged compose invalid.

    Service ordering contract (2026-10-13 production regression fix):
    ``main`` MUST be the last service in this file.  The prepare command
    appends the optional CA-bundle block (environment + volumes, 4-space
    indent) to whatever service comes last — that must be ``main`` (the
    trial container needs the CA trust), never the sidecar.  Yesterday's
    gost patch appended the sidecar block at the end, so on CA-equipped
    hosts the appended ``volumes:`` collided with the sidecar's own
    ``volumes:`` (duplicate mapping key → docker compose rejected the
    file → 113/113 trials exception, run e2e179c1).  Keep the sidecar
    first so text-append semantics stay correct.
    """
    network_mode_block = ""
    if benchmark_type == "terminalbench":
        network_mode_block = (
            "    # Keep host networking in the platform-owned overlay.  Harbor's\n"
            "    # host_network=True option appends docker-compose-host-network.yaml; some\n"
            "    # patched Harbor images already contain the same seccomp entry there,\n"
            "    # making Docker Compose reject the merged security_opt list as a duplicate.\n"
            "    network_mode: host\n"
        )
    egress_sidecar_block = ""
    if benchmark_type == "deepswe":
        gost_source = (
            json.dumps(gost_config_path) if gost_config_path else _harbor_egress_gost_config_path()
        )
        egress_sidecar_block = (
            "  # Patched egress gost.yaml (explicit readTimeout) over the sidecar\n"
            "  # image's baked-in config; image/entrypoint come from Harbor's egress\n"
            "  # overlay, which defines no volumes so this merge survives.\n"
            "  harbor-docker-egress-control-sidecar:\n"
            "    volumes:\n"
            "      - type: bind\n"
            f"        source: {gost_source}\n"
            "        target: /opt/egress-sidecar/gost.yaml\n"
            "        read_only: true\n"
        )
    return f"""services:
{egress_sidecar_block}  main:
{network_mode_block}    labels:
      aiclusterhub.benchmark_type: {benchmark_type}
      aiclusterhub.session_id: "${{AICLUSTERHUB_TERMINAL_SESSION_ID:-}}"
      aiclusterhub.benchmark_run_id: "${{AICLUSTERHUB_TERMINAL_RUN_ID:-}}"
"""
