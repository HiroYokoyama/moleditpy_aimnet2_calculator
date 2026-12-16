# Shared maintenance tools

Do not edit copied scripts independently. Their tests run in the canonical repositories, not in every consumer CI matrix.

Zenodo and release helpers: [moleditpy-common-tools](https://github.com/HiroYokoyama/moleditpy-common-tools), version 1.0.0. `common-tools.lock.json` records the tested commit and LF-normalized SHA-256 for each copied script. Repository-specific JSON configuration (`release-config.json`, `zenodo-config.json`) stays beside these copies. Update from a tested checkout using `python tools/sync_consumers.py --repo moleditpy_aimnet2_calculator --write`.

`zenodo-config.json` has no `deposition_id` until the first Zenodo record exists; the Release workflow skips archiving until then.
