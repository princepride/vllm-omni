"""Is the checkpoint's body rig the file of the Apache-2.0 MHR release?

Downloads the release archive (199 MB) into a scratch directory unless it is already there, hashes the rig inside it
and the checkpoint's asset, and lists the archive with the start of its license file.
Run from the evidence directory:  SAM3D_BODY_SNAPSHOT=<snapshot directory> python scripts/provenance_mhr_rig.py <scratch directory>
Writes provenance/mhr_rig.txt (standard library only).
"""
import hashlib, os, sys, urllib.request, zipfile

URL = "https://github.com/facebookresearch/MHR/releases/download/v1.2.2/assets.zip"
MEMBER = "assets/mhr_model.pt"


def sha256(stream):
    digest, size = hashlib.sha256(), 0
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
        size += len(block)
    return digest.hexdigest(), size


scratch = sys.argv[1]
os.makedirs(scratch, exist_ok=True)
archive = os.path.join(scratch, "assets.zip")
if not os.path.exists(archive):
    request = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request) as response, open(archive, "wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
asset = os.path.join(os.environ["SAM3D_BODY_SNAPSHOT"], MEMBER)
with open(archive, "rb") as f:
    archive_hash, archive_size = sha256(f)
with zipfile.ZipFile(archive) as z:
    with z.open(MEMBER) as f:
        release_hash, release_size = sha256(f)
    listing = [f"{info.file_size:>12}  {info.filename}" for info in z.infolist()]
    license_head = z.read("assets/LICENSE.txt").decode("utf-8", "replace").splitlines()[:6]
with open(asset, "rb") as f:
    checkpoint_hash, checkpoint_size = sha256(f)
lines = [f"release archive: {URL}", f"sha256 of the archive ({archive_size} bytes): {archive_hash}", "",
         f"sha256 of {MEMBER} in the archive ({release_size} bytes):", f"  {release_hash}",
         f"sha256 of {MEMBER} in the checkpoint snapshot {os.path.basename(os.environ['SAM3D_BODY_SNAPSHOT'])} ({checkpoint_size} bytes):", f"  {checkpoint_hash}",
         f"identical: {release_hash == checkpoint_hash and release_size == checkpoint_size}", "", "archive members (bytes, name):", *listing, "",
         "first lines of assets/LICENSE.txt in the archive:", *license_head]
os.makedirs("provenance", exist_ok=True)
open("provenance/mhr_rig.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
