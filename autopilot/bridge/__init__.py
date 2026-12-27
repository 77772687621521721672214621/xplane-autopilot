"""Мост взаимодействия с внешними авиасимуляторами (X-Plane 11: штатный UDP и плагин XPlaneConnect)."""

from .router import AutopilotRouter
from .xplane import (
    DATAREFS,
    XPC_PORT,
    BridgeConfig,
    XPlaneConnectClient,
    XPlaneUDPClient,
    check_safety_envelope,
    make_udp_client,
    pack_dref,
    pack_rref,
    pack_xpc_dref,
    pack_xpc_getd,
    unpack_rref_packet,
    unpack_xpc_response,
    xplane_raw_to_si,
)

__all__ = [
    "AutopilotRouter",
    "BridgeConfig",
    "DATAREFS",
    "XPC_PORT",
    "XPlaneConnectClient",
    "XPlaneUDPClient",
    "check_safety_envelope",
    "make_udp_client",
    "pack_dref",
    "pack_rref",
    "pack_xpc_dref",
    "pack_xpc_getd",
    "unpack_rref_packet",
    "unpack_xpc_response",
    "xplane_raw_to_si",
]
