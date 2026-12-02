S2PA_OSRT10 attack source (beta 1.0, seed 0, 300 steps, L-inf 16/255).
Entry point: h57_osr_worker_v4.py (arm S2PA_OSRT10); fused target in h57_foa_harness_ladder_worker_v1.py; block driver h57_osrt200_driver_v1.py.
FOA files under foa_ladder_src_v1/foa/. Verify with: shasum -a 256 -c SHA256SUMS.txt
Needs kmeans_pytorch @f7f36bd1 (--no-deps), torch 2.11.0+cu130, transformers 5.20.1, CLIP B16/B32/laion g14.
Share only via GeoComply-approved internal channels.
