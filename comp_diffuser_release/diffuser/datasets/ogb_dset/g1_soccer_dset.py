"""Dataset for the G1 humanoid soccer planner (OmniContact), no OGBench needed.

Reads the .npz written by
OmniContact_sim2sim/deploy_omnicontact/record_kick_dataset.py:
    observations (N, 22) at 50 Hz, actions (N, 29), terminals (N,), ep_* metadata.

The 22D state layout is defined in OmniContact_sim2sim/policy/omnicontact/dfu_state.py.

Config keys (`dataset_config`):
    data_path        str, required. Path to the .npz.
    frame_skip       int, default: value stored in the file (50 Hz -> 10 Hz is 5).
    use_all_offsets  bool, default True. Each episode is decimated at every offset
                     0..frame_skip-1, giving frame_skip sub-sampled copies.
    extra_pad        int, default 16. Frames of the first state padded in front
                     (robot standing still), as in the OGBench 'PadBuf' setup.
    drop_fell        bool, default True. Skip episodes where the robot fell.
    drop_untouched   bool, default False. Skip episodes where the ball was never touched.
    obs_select_dim   tuple, default all 22 dims.
    contact_dims     tuple, default (16, 17). Normalised with the fixed range [0, 1].
"""
from types import SimpleNamespace

import numpy as np
import torch

import diffuser.utils as utils
from diffuser.datasets.buffer import ReplayBuffer
from diffuser.datasets.comp.comp_dataset_v1 import Batch_v1
from diffuser.datasets.normalization import DatasetNormalizer

MIN_RANGE = 1e-2  # widen degenerate normaliser ranges (constant dims) to avoid division by zero


class G1Soccer_SeqDataset_V1(torch.utils.data.Dataset):

    def __init__(self, env='g1soccer-kick-v0', horizon=128,
                 normalizer='LimitsNormalizer', preprocess_fns=[], max_path_length=1000,
                 max_n_episodes=100000, termination_penalty=None, use_padding=True,
                 dset_h5path=None, dataset_config={}):
        assert preprocess_fns == [], 'not supported'
        self.env = SimpleNamespace(name=str(env))
        self.horizon = horizon
        self.dataset_config = dataset_config
        self.dset_type = 'g1soccer'
        self.use_padding = use_padding

        data_path = dset_h5path or dataset_config['data_path']
        raw = np.load(data_path, allow_pickle=False)
        obs_all = raw['observations'].astype(np.float32)
        act_all = raw['actions'].astype(np.float32)
        lengths = raw['ep_length'].astype(np.int64)
        frame_skip = int(dataset_config.get('frame_skip', raw['frame_skip']))
        offsets = range(frame_skip) if dataset_config.get('use_all_offsets', True) else [0]
        extra_pad = int(dataset_config.get('extra_pad', 16))
        sel = list(dataset_config.get('obs_select_dim', range(obs_all.shape[1])))
        self.obs_select_dim = tuple(sel)

        keep = np.ones(len(lengths), dtype=bool)
        if dataset_config.get('drop_fell', True) and 'ep_fell' in raw:
            keep &= ~raw['ep_fell'].astype(bool)
        if dataset_config.get('drop_untouched', False) and 'ep_touched' in raw:
            keep &= raw['ep_touched'].astype(bool)

        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        paths = []
        for ep in np.where(keep)[0]:
            o = obs_all[starts[ep]:starts[ep] + lengths[ep], sel]
            a = act_all[starts[ep]:starts[ep] + lengths[ep]]
            for off in offsets:
                od, ad = o[off::frame_skip], a[off::frame_skip]
                if len(od) < 2:
                    continue
                n_pad = extra_pad + max(0, horizon - len(od))
                od = np.concatenate([np.repeat(od[:1], n_pad, axis=0), od])
                ad = np.concatenate([np.repeat(ad[:1], n_pad, axis=0), ad])
                paths.append(dict(observations=od, actions=ad))
        assert paths, f'no episodes left after filtering ({data_path})'

        longest = max(len(p['observations']) for p in paths)
        self.max_path_length = max(int(max_path_length), longest)
        fields = ReplayBuffer(max(len(paths), 1), self.max_path_length, None,
                              replBuf_config=dict(use_padding=False))
        for p in paths:
            fields.add_path(p)
        fields.finalize()

        self.normalizer = DatasetNormalizer(fields, normalizer, path_lengths=fields['path_lengths'])
        self._fix_normalizer_ranges(dataset_config.get('contact_dims', (16, 17)))

        self.fields = fields
        self.n_episodes = fields.n_episodes
        self.path_lengths = fields.path_lengths
        self.observation_dim = fields.observations.shape[-1]
        self.action_dim = fields.actions.shape[-1]
        self.indices = self.make_indices(fields.path_lengths, horizon)
        self.len_indices = len(self.indices)
        self.normalize()

        utils.print_color(
            f'[G1Soccer] {data_path} | episodes kept {int(keep.sum())}/{len(lengths)} '
            f'| paths {len(paths)} (offsets {len(list(offsets))}) | frame_skip {frame_skip} '
            f'| max_path_length {self.max_path_length} | windows {self.len_indices}', c='y')

    def _fix_normalizer_ranges(self, contact_dims):
        for key, nm in self.normalizer.normalizers.items():
            if not hasattr(nm, 'mins'):
                continue
            mins, maxs = nm.mins.astype(np.float32), nm.maxs.astype(np.float32)
            if key == 'observations':
                for i in contact_dims:
                    if i < len(mins):
                        mins[i], maxs[i] = 0.0, 1.0
            rng = maxs - mins
            small = rng < MIN_RANGE
            mid = 0.5 * (maxs + mins)
            mins[small] = mid[small] - 0.5
            maxs[small] = mid[small] + 0.5
            nm.mins, nm.maxs = mins, maxs

    def normalize(self, keys=('observations', 'actions')):
        for key in keys:
            array = self.fields[key].reshape(self.n_episodes * self.max_path_length, -1)
            normed = self.normalizer(array, key)
            self.fields[f'normed_{key}'] = normed.reshape(self.n_episodes, self.max_path_length, -1)

    def make_indices(self, path_lengths, horizon):
        indices = []
        for i, path_length in enumerate(path_lengths):
            max_start = int(path_length) - horizon
            for start in range(max_start + 1):
                indices.append((i, start, start + horizon))
        return np.array(indices)

    def get_conditions(self, observations):
        return {0: observations[0], self.horizon - 1: observations[-1]}

    def __len__(self):
        return self.len_indices

    def __getitem__(self, idx, eps=1e-4):
        path_ind, start, end = self.indices[idx % self.len_indices]
        obs_trajs = self.fields.normed_observations[path_ind, start:end]
        act_trajs = self.fields.normed_actions[path_ind, start:end]
        return Batch_v1(obs_trajs, act_trajs, self.get_conditions(obs_trajs))
