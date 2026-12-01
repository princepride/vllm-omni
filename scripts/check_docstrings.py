"""List classes and functions without a docstring in the files this change adds (and the route it adds).

Usage: python check_docstrings.py <repo>
"""
import ast
import sys

FILES = [
    "vllm_omni/diffusion/models/sam3d_body/__init__.py",
    "vllm_omni/diffusion/models/sam3d_body/backbone.py",
    "vllm_omni/diffusion/models/sam3d_body/checkpoints.py",
    "vllm_omni/diffusion/models/sam3d_body/inputs.py",
    "vllm_omni/diffusion/models/sam3d_body/mhr_rig.py",
    "vllm_omni/diffusion/models/sam3d_body/payload.py",
    "vllm_omni/diffusion/models/sam3d_body/pipeline_sam3d_body.py",
    "vllm_omni/diffusion/models/sam3d_body/sam_licensed/__init__.py",
    "vllm_omni/diffusion/models/sam3d_body/sam_licensed/keypoints.py",
    "vllm_omni/diffusion/models/sam3d_body/sam_licensed/mhr_params.py",
    "vllm_omni/diffusion/models/sam3d_body/sam_licensed/sam3d_body_model.py",
    "vllm_omni/diffusion/models/sam3d_body/sam_licensed/transforms.py",
    "vllm_omni/entrypoints/openai/video/bodies/helpers.py",
    "tests/diffusion/models/sam3d_body/test_sam3d_body.py",
    "tests/entrypoints/openai_api/test_video_bodies.py",
]
missing = 0
total = 0
for path in FILES:
    tree = ast.parse(open(f"{sys.argv[1]}/{path}", encoding="utf-8").read())
    if ast.get_docstring(tree) is None:
        missing += 1
        print(f"{path}: module")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            total += 1
            if ast.get_docstring(node) is None:
                missing += 1
                print(f"{path}:{node.lineno}: {node.name}")
print(f"{missing} of {total} classes and functions (plus modules) lack a docstring")
sys.exit(1 if missing else 0)
