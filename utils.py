import os
from os.path import exists
from pathlib import Path
import re
from sentence_transformers import SentenceTransformer
import pandas as pd
import random
from collections import defaultdict
import unicodedata
import emoji
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BASE_DIR = Path(__file__).resolve().parent


def in_base_dir(*parts):
    return BASE_DIR.joinpath(*(str(part) for part in parts))



def seed_everything(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



class DatasetLoader:
    def __init__(self, dataset=None):
        self.dataset = dataset

    def get_dataset_name(self):
        return self.dataset

class Event2012(DatasetLoader):
    def __init__(self):
        super().__init__(dataset='Event2012')

    def load_data(self):
        data = np.load(in_base_dir('Event2012', 'Event2012.npy'), allow_pickle=True)
        df_raw = pd.DataFrame(data, columns=[
            'tweet_id', 'text', 'event_id', 'words', 'filtered_words',
            'entities', 'user_id', 'created_at', 'urls', 'hashtags', 'user_mentions'
        ])
        df = df_raw[['tweet_id', 'text', 'event_id', 'user_id', 'created_at']].copy()
        return df


class Event2018(DatasetLoader):
    def __init__(self):
        super().__init__(dataset='Event2018')

    def load_data(self):
        data = np.load(in_base_dir('Event2018', 'Event2018.npy'), allow_pickle=True)
        df_raw = pd.DataFrame(data, columns=[
            'tweet_id', 'text', 'event_id', 'words', 'filtered_words',
            'entities', 'user_id', 'created_at', 'urls', 'hashtags', 'user_mentions'
        ])
        df = df_raw[['tweet_id', 'text', 'event_id', 'user_id', 'created_at']].copy()
        return df


class Preprocessor:
    def __init__(self, dataset):
        self.dataset = dataset.load_data()
        self.dataset_name = dataset.get_dataset_name()

    def preprocess(self):
        df = self.dataset
        root_path = in_base_dir(self.dataset_name)
        self._split(df, root_path)
        return

    def _split(self, df, root_path):

        if not exists(root_path):
            os.makedirs(root_path)

        df = df.sort_values(by='created_at').reset_index()
        df['date'] = [d.date() for d in df['created_at']]

        distinct_dates = df.date.unique()

        if self.dataset_name == 'Event2012':
            end = len(distinct_dates) - 1
        elif self.dataset_name == 'Event2018':
            end = len(distinct_dates)

        for i in range(7, end):
            folder = root_path / str(i - 6)
            if not exists(folder):
                os.mkdir(folder)

            df_np_path = folder / f'{i - 6}.npy'
            if not exists(df_np_path):
                incr_df = df.loc[df['date'] == distinct_dates[i]]
                incr_df_np = incr_df.to_numpy()
                np.save(df_np_path, incr_df_np)
        return
_RE_URL = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_RE_RT = re.compile(r"^\s*RT\b[:\s]+", flags=re.IGNORECASE)
_RE_ESCAPED_U = re.compile(r"\\u[0-9A-Fa-f]{4}")
_RE_ESCAPED_X = re.compile(r"\\x[0-9A-Fa-f]{2}")
_RE_CTRL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_RE_ZW = re.compile(r"[\u200B-\u200D\uFEFF\uFE0E\uFE0F]")
_RE_MULTI_EXCL = re.compile(r"!{2,}")
_RE_MULTI_Q = re.compile(r"\?{2,}")
_RE_MULTI_DOTS = re.compile(r"\.{3,}")
_RE_WS = re.compile(r"\s+")

def preprocess_sentence(s):
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)

    s = unicodedata.normalize("NFKC", s)

    s = _RE_ESCAPED_U.sub("", s)
    s = _RE_ESCAPED_X.sub("", s)

    s = _RE_URL.sub("", s)
    s = _RE_RT.sub("", s)

    s = _RE_CTRL.sub(" ", s)
    s = _RE_ZW.sub("", s)

    s = emoji.replace_emoji(s, replace="")

    s = _RE_MULTI_EXCL.sub("!", s)
    s = _RE_MULTI_Q.sub("?", s)
    s = s.replace("…", "...")
    s = _RE_MULTI_DOTS.sub("...", s)

    s = s.replace("\n", " ").replace("\r", " ")
    s = _RE_WS.sub(" ", s).strip()

    return s




def SBERT_embed(s_list, language):
    if language == 'English':
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2') # for English
    elif language == 'French':
        model = SentenceTransformer('sentence-transformers/distiluse-base-multilingual-cased-v1') # for French
    embeddings = model.encode(s_list, convert_to_tensor = True)
    return embeddings.cpu()




class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            self.parent[rx] = ry
        elif self.rank[rx] > self.rank[ry]:
            self.parent[ry] = rx
        else:
            self.parent[ry] = rx
            self.rank[rx] += 1


def Entity_UnionFind(entity_set):
    unique_entities = list(entity_set)
    n = len(unique_entities)
    uf = UnionFind(n)

    raw_name_map = defaultdict(list)
    for i, (name, etype) in enumerate(unique_entities):
        raw_name_map[name].append(i)
    for idxs in raw_name_map.values():
        if len(idxs) <= 1:
            continue
        for i_pos in range(len(idxs)):
            for j_pos in range(i_pos + 1, len(idxs)):
                i_idx = idxs[i_pos]
                j_idx = idxs[j_pos]
                _, type_i = unique_entities[i_idx]
                _, type_j = unique_entities[j_idx]
                if type_i != type_j:
                    uf.union(i_idx, j_idx)

    groups = defaultdict(list)
    for i in range(n):
        root = uf.find(i)
        groups[root].append(i)
    entity_map = {}
    for idxs in groups.values():

        if len(idxs) > 1:
            group_names = [unique_entities[i][0] for i in idxs]
            representative_name = min(group_names, key=lambda item: (len(item), item))
        else:
            name0, _ = unique_entities[idxs[0]]
            representative_name = name0

        for i in idxs:
            name_i, type_i = unique_entities[i]
            entity_map[(name_i, type_i)] = representative_name
    return entity_map





class MLP(nn.Module):
    """ adapted from https://github.com/CUAI/CorrectAndSmooth/blob/master/gen_models.py """

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout=.5, Normalization='bn', InputNorm=False):
        super(MLP, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

        self.lins = nn.ModuleList()
        self.normalizations = nn.ModuleList()
        self.InputNorm = InputNorm

        assert Normalization in ['bn', 'ln', 'None']
        if Normalization == 'bn':
            if num_layers == 1:
                # just linear layer i.e. logistic regression
                if InputNorm:
                    self.normalizations.append(nn.BatchNorm1d(in_channels))
                else:
                    self.normalizations.append(nn.Identity())
                self.lins.append(nn.Linear(in_channels, out_channels))
            else:
                if InputNorm:
                    self.normalizations.append(nn.BatchNorm1d(in_channels))
                else:
                    self.normalizations.append(nn.Identity())
                self.lins.append(nn.Linear(in_channels, hidden_channels))
                self.normalizations.append(nn.BatchNorm1d(hidden_channels))
                for _ in range(num_layers - 2):
                    self.lins.append(
                        nn.Linear(hidden_channels, hidden_channels))
                    self.normalizations.append(nn.BatchNorm1d(hidden_channels))
                self.lins.append(nn.Linear(hidden_channels, out_channels))
        elif Normalization == 'ln':
            if num_layers == 1:
                # just linear layer i.e. logistic regression
                if InputNorm:
                    self.normalizations.append(nn.LayerNorm(in_channels))
                else:
                    self.normalizations.append(nn.Identity())
                self.lins.append(nn.Linear(in_channels, out_channels))
            else:
                if InputNorm:
                    self.normalizations.append(nn.LayerNorm(in_channels))
                else:
                    self.normalizations.append(nn.Identity())
                self.lins.append(nn.Linear(in_channels, hidden_channels))
                self.normalizations.append(nn.LayerNorm(hidden_channels))
                for _ in range(num_layers - 2):
                    self.lins.append(
                        nn.Linear(hidden_channels, hidden_channels))
                    self.normalizations.append(nn.LayerNorm(hidden_channels))
                self.lins.append(nn.Linear(hidden_channels, out_channels))
        else:
            if num_layers == 1:
                # just linear layer i.e. logistic regression
                self.normalizations.append(nn.Identity())
                self.lins.append(nn.Linear(in_channels, out_channels))
            else:
                self.normalizations.append(nn.Identity())
                self.lins.append(nn.Linear(in_channels, hidden_channels))
                self.normalizations.append(nn.Identity())
                for _ in range(num_layers - 2):
                    self.lins.append(
                        nn.Linear(hidden_channels, hidden_channels))
                    self.normalizations.append(nn.Identity())
                self.lins.append(nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        for normalization in self.normalizations:
            if not (normalization.__class__.__name__ == 'Identity'):
                normalization.reset_parameters()

    def forward(self, x):
        x = self.normalizations[0](x)
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = F.relu(x, inplace=True)
            x = self.normalizations[i+1](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x
