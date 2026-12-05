"""MCP server exposing remote TRELLIS.2 (on RunPod) as tools.

All logging goes to stderr because stdout is the MCP transport channel.
Generation runs on the configured RunPod worker.
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from pipeline.config import OUTPUT_DIR, Trellis2Settings  # noqa: E402
from pipeline.trellis2_client import Trellis2RemoteReconstructor  # noqa: E402

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
mcp = FastMCP("trellis2")


@mcp.tool()
def trellis2_health(endpoint_id: str = "") -> str:
    """Check health and readiness of the remote RunPod TRELLIS.2 server."""
    client = Trellis2RemoteReconstructor(Trellis2Settings(endpoint_id=endpoint_id or Trellis2Settings().endpoint_id))
    return json.dumps(client.health(), indent=2)


@mcp.tool()
def trellis2_generate(
    image_paths: list[str],
    output_dir: str = str(OUTPUT_DIR),
    endpoint_id: str = "",
    pipeline_type: str = "1024_cascade",
    seed: int = 42,
    decimation_target: int = 300000,
    texture_size: int = 2048,
    remesh: bool = True,
    enhance_2d: bool = True,
) -> str:
    """Generate textured PBR GLB models from one or more images via RunPod TRELLIS.2.

    Returns a JSON list of {name, glb, input}. Copy any `glb` into unity_export/ or
    pass it to pipeline.unity.open_in_unity() to view and control it in Unity.
    """
    settings = Trellis2Settings(
        endpoint_id=endpoint_id or Trellis2Settings().endpoint_id,
        pipeline_type=pipeline_type,
        seed=seed,
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=remesh,
        enhance_2d=enhance_2d,
    )
    results = Trellis2RemoteReconstructor(settings).reconstruct_many(image_paths, Path(output_dir))
    return json.dumps([r.to_dict() for r in results], indent=2)


if __name__ == "__main__":
    mcp.run()
