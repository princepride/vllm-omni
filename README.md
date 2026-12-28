# DM1-Flash synthetic replay on H200

[Source at f29838e89ffd](https://github.com/princepride/vllm-omni/tree/f29838e89ffd50607fceb09d8e7adb4ab639747e) · [Reproduction recipe](https://github.com/princepride/vllm-omni/blob/f29838e89ffd50607fceb09d8e7adb4ab639747e/recipes/Dexmal/DM1-Flash-H200.md) · [Input](https://huggingface.co/Dexmal/DM1-Flash/tree/2a7f293546d01119acc4af112e8034aa9ce34a82/examples/piperx)

Run metadata is in [run.json](run.json). Both single-request paths use the native SM90 operators. The optimized path enables CUDA graphs and cached timestep modulations. This comparison covers one synthetic observation at seed 42. There was no Dexinf comparison or physical robot run.

| Mode | Latency samples | Paired arrays and token IDs | NumPy archive |
| --- | --- | --- | --- |
| No CoT | [native.json](native.json) | [native-actions.json](native-actions.json) | [native.npz](native.npz) |
| Greedy CoT | [cot.json](cot.json) | [cot-actions.json](cot-actions.json) | [cot.npz](cot.npz) |

Both paths returned identical normalized outputs, absolute tool center point targets and greedy token IDs within each mode. [OpenPI events](openpi.json) include the handshake, request parameters, two matching responses and a clean close. Both responses agree exactly with the no-CoT offline output.

The [GPU test script](final.sh) ran in the unpacked image with the checkpoint mounted read-only, the tests and benchmarks mounted from the recorded source, and an OpenPI client available under /work. It reads the OCI config from /work/image.json. The [trace harness](trace_openpi.py) runs the same test a second time and records responses. The two endpoint overrides bind the server to an ephemeral loopback port. See [console output](live-final.log), [CPU tests](cpu-final.log), [pre-commit](final-hooks.log) and [OCI layer verification](verify36.log). The startup warning reflects the source overlay without a generated version file.
