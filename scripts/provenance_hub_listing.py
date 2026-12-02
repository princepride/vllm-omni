"""Do the ungated copy and the gated official repository hold the same files?

Asks the Hub's public tree API for both repositories, anonymously, and compares path, size and git blob id of every
file. For an LFS file the blob is the LFS pointer, whose text holds the SHA-256 and the size of the real file, so equal
pointer blob ids mean equal contents; the Hub masks the SHA-256 itself for the gated repository. As a check, the
pointer blob id is also recomputed from the copy's SHA-256 and size and compared with both listings. No file is
downloaded.
Run from the evidence directory:  python scripts/provenance_hub_listing.py   (standard library only)
Writes provenance/hub_tree_<repository>.json (the listings as returned) and provenance/hub_tree_comparison.json.
"""
import hashlib, json, os, urllib.error, urllib.request

REPOS = {"official": "facebook/sam-3d-body-dinov3", "copy": "jetjodh/sam-3d-body-dinov3"}
os.makedirs("provenance", exist_ok=True)
listings, status = {}, {}
for name, repo in REPOS.items():
    out = {}
    for what, url in (("tree", f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1"), ("info", f"https://huggingface.co/api/models/{repo}")):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"})) as response:
                out[what] = json.load(response)
                status[f"{name} {what}"] = {"url": url, "http": response.status}
        except urllib.error.HTTPError as error:
            status[f"{name} {what}"] = {"url": url, "http": error.code, "body": error.read().decode("utf-8", "replace")[:300]}
    listings[name] = out
    if "tree" in out:
        json.dump(out["tree"], open(f"provenance/hub_tree_{repo.replace('/', '__')}.json", "w"), indent=1)


def files(tree):
    return {e["path"]: {"size": e["size"], "git_blob": e["oid"], **({"lfs_sha256": e["lfs"]["oid"]} if "lfs" in e else {})} for e in tree if e["type"] == "file"}


def pointer_blob(sha256, size):
    """git blob id of the LFS pointer file for a file with this SHA-256 and size."""
    text = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {size}\n".encode()
    return hashlib.sha1(b"blob %d\0" % len(text) + text).hexdigest()


result = {"requests": status}
for name in REPOS:
    info = listings[name].get("info", {})
    result[f"{name} repository"] = {"id": REPOS[name], "revision": info.get("sha"), "gated": info.get("gated"), "private": info.get("private")}
if all("tree" in listings[name] for name in REPOS):
    official, copy = files(listings["official"]["tree"]), files(listings["copy"]["tree"])
    same = lambda path: path in official and path in copy and (official[path]["size"], official[path]["git_blob"]) == (copy[path]["size"], copy[path]["git_blob"])
    result["files"] = {path: {"official": official.get(path), "copy": copy.get(path), "identical": same(path)} for path in sorted(set(official) | set(copy))}
    for path, entry in result["files"].items():
        if entry["copy"] and "lfs_sha256" in entry["copy"]:
            entry["pointer_blob_recomputed_from_the_copy_sha256_and_size"] = pointer_blob(entry["copy"]["lfs_sha256"], entry["copy"]["size"])
    result["identical files"] = [path for path, v in result["files"].items() if v["identical"]]
    result["files that differ or exist on one side only"] = [path for path, v in result["files"].items() if not v["identical"]]
json.dump(result, open("provenance/hub_tree_comparison.json", "w"), indent=1)
print(json.dumps(result, indent=1))
