"""Create local display-only GLB comparison copies, preserving all geometry bytes.

Usage: python tools/glb_display_check.py path/to/mesh.glb
No GPU, dependencies or network. Source is never overwritten.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct

JSON_CHUNK = 0x4E4F534A


def read_glb(path):
    raw = Path(path).read_bytes()
    if len(raw) < 20:
        raise ValueError("Truncated GLB")
    magic, version, length = struct.unpack_from("<4sII", raw)
    if magic != b"glTF" or version != 2 or length != len(raw):
        raise ValueError("Not a valid GLB 2.0")
    offset = 12
    chunks = []
    while offset < len(raw):
        size, kind = struct.unpack_from("<II", raw, offset)
        end = offset + 8 + size
        if size % 4 or end > len(raw):
            raise ValueError("Malformed GLB chunk")
        chunks.append((kind, raw[offset+8:end]))
        offset = end
    if not chunks or chunks[0][0] != JSON_CHUNK:
        raise ValueError("Missing GLB JSON")
    return json.loads(chunks[0][1]), chunks[1:]


def variants(document):
    # Reject unusual source documents rather than silently changing extension
    # semantics. Spatiala's normal exports have ordinary PBR materials.
    double = copy.deepcopy(document)
    neutral = copy.deepcopy(document)
    if not double.get("materials"):
        double["materials"] = [{}]
    for material in double["materials"]:
        material["doubleSided"] = True
    # Keep meshes, indices, positions, morph targets, nodes and all buffers.
    # Only primitive material indices and the material definitions may differ.
    neutral["materials"] = [{
        "name": "Diagnostic neutral opaque double-sided",
        "doubleSided": True, "alphaMode": "OPAQUE",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.65, 0.65, 0.65, 1.0],
            "metallicFactor": 0.0, "roughnessFactor": 1.0}
    }]
    for mesh in double.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if "material" not in primitive:
                primitive["material"] = len(double["materials"])
                double["materials"].append({"doubleSided": True})
    for mesh in neutral.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            primitive["material"] = 0
    return double, neutral


def write_glb(path, doc, rest):
    data = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    data += b" " * (-len(data) % 4)
    chunks = [(JSON_CHUNK, data)] + rest
    size = 12 + sum(8 + len(buf) for _, buf in chunks)
    with Path(path).open("xb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, size))
        for kind, buf in chunks:
            stream.write(struct.pack("<II", len(buf), kind))
            stream.write(buf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    args = parser.parse_args()
    source = args.glb.resolve()
    doc, rest = read_glb(source)
    outputs = [source.with_name(source.stem + suffix + ".glb")
               for suffix in ("-double-sided", "-neutral-opaque")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Diagnostic outputs already exist; rename or remove only those copies.")
    for path, variant in zip(outputs, variants(doc)):
        write_glb(path, variant, rest)
        print(path)
    print("Non-JSON chunks preserved:", [hashlib.sha256(buf).hexdigest() for _,buf in rest])


if __name__ == "__main__":
    main()
