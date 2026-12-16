"""Episode drop-list filter for ManiFlow-TB training (our code; plugged in through the loader's own
`--filter_config <yaml>` hook, `type: ft_episode_filter.DropListedEpisodes`, with this directory on PYTHONPATH).

The drop list (built by ft_droplist.py from the dataset audit) maps each dataset root to
{local episode_index: source_problem} of demos to drop (eval-touched / hold-out source problems, demos that
violate the eval no-knock rule). Every listed episode is checked against the loaded table's source_problem;
any mismatch raises, so a stale list can never silently drop the wrong demos.

`spatial_region` is accepted and ignored: the loader only instantiates a filter_config whose dict has a
non-null `spatial_region` (filter_creation_utils.spatial_dataset_filters_from_cfg).
"""
from __future__ import annotations

import json
from typing import Any

from hvla.dataloader.episode_filtering.dataset_filters import DatasetFilter, column_to_numpy  # noqa: F401


class DropListedEpisodes(DatasetFilter):
    def __init__(self, drop_list: str, spatial_region: Any = None, **kwargs: Any):
        super().__init__(**self.prepare_kwargs_for_super(locals()))
        self.drop_list = drop_list
        self.spatial_region = spatial_region
        d = json.load(open(drop_list))
        self._drop = {root.rstrip("/"): {int(k): v for k, v in eps.items()} for root, eps in d["drop"].items()}
        self._offsets: list[tuple[str, int]] = []

    @property
    def required_cols(self) -> list[str]:
        return ["episode_index", "source_problem"]

    @property
    def binary_parameters(self) -> dict[str, tuple]:
        return {}

    def bind_sources(self, sources):
        offs = []
        for files, offset in sources:
            root = str(files[0]).split("/data/")[0].rstrip("/")
            offs.append((root, int(offset)))
        self._offsets = sorted(offs, key=lambda x: x[1])

    def _root_of(self, ep: int) -> tuple[str, int]:
        cand = [(r, o) for r, o in self._offsets if o <= ep]
        r, o = cand[-1]
        return r, ep - o

    def apply(self, episode_groups: dict):
        inliers, outliers = set(), set()
        unknown_roots = {r for r, _ in self._offsets} - set(self._drop)
        if unknown_roots:
            raise ValueError(f"DropListedEpisodes: roots missing from {self.drop_list}: {sorted(unknown_roots)}")
        n_checked = 0
        for ep, table in episode_groups.items():
            root, local = self._root_of(int(ep))
            sp = str(table["source_problem"][0].as_py()) if "source_problem" in table.column_names else None
            if "episode_index" in table.column_names:
                tab_ep = int(table["episode_index"][0].as_py())
                if tab_ep not in (local, int(ep)):
                    raise ValueError(f"episode key {ep} -> {root}:{local} but table episode_index={tab_ep}")
            want = self._drop[root].get(local)
            if want is not None:
                if sp != want:
                    raise ValueError(f"drop list mismatch at {root}:{local}: listed {want}, table has {sp}")
                outliers.add(ep)
                n_checked += 1
            else:
                inliers.add(ep)
        expected = sum(len(v) for r, v in self._drop.items() if r in {x for x, _ in self._offsets})
        print(f"[DropListedEpisodes] dropped {len(outliers)} (verified source_problem), kept {len(inliers)}; "
              f"list has {expected} for these roots (difference = demos already removed by earlier filters/val split)")
        return inliers, outliers, set()
