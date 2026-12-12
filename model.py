import os.path
from sklearn import metrics
from sklearn.metrics.pairwise import cosine_similarity
import torch_scatter
from operate import *
from utils import *
import random
from sklearn.cluster import KMeans
from collections import defaultdict
from graph import BlockGraph
import numpy as np
import pandas as pd
import pickle


def scatter_wmean(x, index, w, dim_size):
    num = torch_scatter.scatter(x * w, index, dim=0, reduce="sum", dim_size=dim_size)
    den = torch_scatter.scatter(w, index, dim=0, reduce="sum", dim_size=dim_size).clamp_min(1e-12)
    return num / den


class BGUSED:
    def __init__(self, dataset, blocks, args):
        self.dataset = dataset
        self.blocks = blocks
        self.args = args
        self.extractor = Extractor(args)

    def preprocess(self):
        preprocessor = Preprocessor(self.dataset)
        preprocessor.preprocess()

    async def _extract_ent(self, tweets, df):
        t2ent = await self.extractor(tweets, df)
        return t2ent

    def read_tweet_embeddings(self, df, p):
        if not os.path.exists(p):
            tweet_text_list = [preprocess_sentence(s) for s in df["text"]]
            tweet_embeddings = SBERT_embed(tweet_text_list, language=self.args.language)
            with open(p, "wb") as f:
                pickle.dump(tweet_embeddings, f)
        else:
            with open(p, "rb") as f:
                tweet_embeddings = pickle.load(f)
        return tweet_embeddings

    def read_ent(self, df, p):
        if not os.path.exists(p):
            tweets = [(idx, row["text"]) for idx, row in df.iterrows()]
            t2ent = asyncio.run(self._extract_ent(tweets, df))
            with open(p, "wb") as f:
                pickle.dump(t2ent, f)
        else:
            with open(p, "rb") as f:
                t2ent = pickle.load(f)
        return t2ent

    def read_text_embeddings(self, text_list, p):
        text_list = list(text_list)
        if not text_list:
            return torch.zeros((0, 1), dtype=torch.float32)
        if os.path.exists(p):
            with open(p, "rb") as f:
                cached = pickle.load(f)
            if isinstance(cached, dict) and cached.get("texts") == text_list and cached.get("language") == self.args.language and "embeddings" in cached:
                return cached["embeddings"]
        text_embeddings = SBERT_embed(text_list, language=self.args.language)
        with open(p, "wb") as f:
            pickle.dump({"texts": text_list, "language": self.args.language, "embeddings": text_embeddings}, f)
        return text_embeddings

    def build_attr_embeddings(self, Xv, ent2ts, ent_list, folder):
        mode = getattr(self.args, "attribute_feature", "none")

        if mode == "none":
            return torch.zeros((len(ent_list), 1), dtype=Xv.dtype, device=Xv.device)

        if mode == "tweet_mean":
            return self.build_attribute_tweet_mean_features(Xv, ent2ts, ent_list)

        if mode == "name":
            name_list = [self._attribute_to_text(ent) for ent in ent_list]
            return self.read_text_embeddings(
                name_list, folder + "SBERT_attribute_name_embeddings_llm.pkl"
            ).to(device=Xv.device, dtype=Xv.dtype)

        raise ValueError(f"Unknown attribute_feature: {mode}")

    def build_attribute_tweet_mean_features(self, Xv, ent2ts, ent_list):
        if not ent_list:
            return torch.zeros((0, Xv.shape[1]), dtype=Xv.dtype, device=Xv.device)
        attr_embeddings = []
        for ent in ent_list:
            idx = torch.tensor([item[0] for item in ent2ts[ent]], dtype=torch.long, device=Xv.device)
            attr_embeddings.append(Xv[idx].mean(dim=0))
        return torch.stack(attr_embeddings, dim=0)

    def _attribute_to_text(self, ent):
        if isinstance(ent, tuple) and len(ent) == 2:
            return f"{ent[0]} [{ent[1]}]"
        return str(ent)

    def run(self):
        save_path = in_base_dir(self.args.dataset)
        block_stats = []
        for block in self.blocks:
            folder = str(save_path / str(block)) + os.sep
            block_stats.append(self.run_each_block(block, folder))
        return block_stats

    def run_each_block(self, block, folder):
        device = self.args.device
        print("====================================================")

        df = pd.DataFrame(
            data=np.load(f"{folder}{block}.npy", allow_pickle=True),
            columns=["original_index", "tweet_id", "text", "event_id", "user_id", "created_at", "date"],
        )
        self.ground_truths = np.array(df["event_id"].tolist())
        K = len(df["event_id"].unique())
        print(f"Dataset: {self.args.dataset}, Block: {block}, Tweet Num: {len(df)}, Event Num: {K}")

        t2ent = self.read_ent(df, folder + "t2ent.pkl")
        importance_threshold = float(getattr(self.args, "importance_threshold", 0.0))

        ent_set = {(ent["entity_name"], ent["entity_type"]) for ent_list in t2ent.values() for ent in ent_list}
        standard_map = Entity_UnionFind(ent_set)
        ent2ts = defaultdict(list)
        entity_mentions_total = 0
        entity_mentions_kept = 0
        for idx, ent_list in t2ent.items():
            for ent in ent_list:
                standard_name = standard_map[(ent["entity_name"], ent["entity_type"])]
                importance = float(ent.get("importance_score", 100))
                entity_mentions_total += 1
                if importance < importance_threshold:
                    continue
                ent2ts[standard_name].append([idx, importance])
                entity_mentions_kept += 1

        ent_list = [ent for ent in ent2ts if len(ent2ts[ent]) > 1]
        entity_mentions_filtered = entity_mentions_total - entity_mentions_kept

        Xv = self.read_tweet_embeddings(df, folder + "SBERT_tweet_embeddings.pkl")
        Xv = F.normalize(Xv, p=2, dim=1)
        Xe = self.build_attr_embeddings(Xv, ent2ts, ent_list, folder)
        # Xe = F.normalize(Xe, p=2, dim=1)

        noloop_E, Elist, Hlist = self.create_bipartitegraph(df, Xv, ent2ts, ent_list)
        E = len(Elist)
        data = BlockGraph(len(df), noloop_E, Elist, Hlist, device)
        data.Xv, data.Xe = Xv.to(device=device, dtype=torch.float32), Xe.to(device=device, dtype=torch.float32)

        seed_list = random.sample(range(0, 999999), self.args.num_seed)
        seed_metrics = []
        print(f"-----------TRAIN START-----------:{seed_list}")
        for seed in seed_list:
            print(f"-----------SEED {seed}-----------")
            seed_everything(seed)
            negatives = data.negatives(self.args.pretrain_epochs + self.args.epochs, seed)
            model = NNlayer(
                in_featuresV=Xv.shape[1],
                in_featuresE=Xe.shape[1],
                hid_features=self.args.h,
                out_features=self.args._K,
                nlayer=1,
                norm="ln",
            ).to(device)

            pre_optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
            model.train()
            for epoch in range(self.args.pretrain_epochs):
                pre_optimizer.zero_grad()
                z, _ = model.encode(data)
                he = scatter_wmean(z[..., data.vertex, :], data.edge, data.w, dim_size=E)
                REloss = data.reconstruction(z, he, next(negatives))
                loss = REloss
                loss.backward()
                pre_optimizer.step()
            model.eval()
            with torch.no_grad():
                z, hv0 = model.encode(data)
                decoder_input = model.act(torch.cat([hv0, z], dim=-1))
            z_np = z.detach().cpu().numpy()
            kmeans = KMeans(n_clusters=self.args._K, random_state=seed).fit(z_np)
            kmeans.labels_ = torch.from_numpy(kmeans.labels_).to(device=device, dtype=torch.long)

            model.requires_grad_(False)
            model.decoder.requires_grad_(True)
            pre_optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=0.001, weight_decay=0)
            ce_criterion = nn.CrossEntropyLoss()
            model.eval()
            model.decoder.train()
            for epoch in range(self.args.pretrain_epochs):
                pre_optimizer.zero_grad()
                p = model.decoder(decoder_input)
                loss = ce_criterion(p, kmeans.labels_)
                loss.backward()
                pre_optimizer.step()

            model.requires_grad_(True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
            for epoch in range(self.args.epochs):
                model.train()
                optimizer.zero_grad()
                z, p = model(data)
                he = scatter_wmean(z[..., data.vertex, :], data.edge, data.w, dim_size=E)
                REloss = data.reconstruction(z, he, next(negatives))
                c = F.softmax(p, dim=-1)
                SEloss = data.entropy(c)
                RGloss = -(c * (c + 1e-12).log()).sum(dim=1).mean()
                loss = SEloss + self.args.wreg * RGloss + self.args.wrcs * REloss
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.inference_mode():
                z, p = model(data)
                preds = p.argmax(dim=1).cpu().numpy()
                nmi, ami, ari = self.evaluate(self.ground_truths, preds)
            model_event_num = int(len(np.unique(preds)))
            seed_line = (
                f"[Seed={seed}] Optimized Result: "
                f"NMI={nmi:.4f} AMI={ami:.4f} ARI={ari:.4f} ModelEvents={model_event_num}"
            )
            print(seed_line)

            seed_metrics.append({"seed": seed, "nmi": nmi, "ami": ami, "ari": ari, "model_event_num": model_event_num})
        df_seed = pd.DataFrame(seed_metrics)
        mean_vals = df_seed[["nmi", "ami", "ari"]].mean()
        std_vals = df_seed[["nmi", "ami", "ari"]].std(ddof=1).fillna(0.0)
        model_event_mean = df_seed["model_event_num"].mean()
        model_event_std = df_seed["model_event_num"].std(ddof=1)
        model_event_std = 0.0 if np.isnan(model_event_std) else float(model_event_std)
        summary_line = (
            f"[Seed Summary] "
            f"NMI={mean_vals['nmi']:.4f}+/-{std_vals['nmi']:.4f} | "
            f"AMI={mean_vals['ami']:.4f}+/-{std_vals['ami']:.4f} | "
            f"ARI={mean_vals['ari']:.4f}+/-{std_vals['ari']:.4f} | "
            f"DataEvents={K} | ModelEvents={model_event_mean:.2f}+/-{model_event_std:.2f}"
        )
        print(summary_line)
        return {
            "block": block,
            "label": "Entity-Raw",
            "importance_threshold": float(importance_threshold),
            "entity_mentions_total": int(entity_mentions_total),
            "entity_mentions_kept": int(entity_mentions_kept),
            "entity_mentions_filtered": int(entity_mentions_filtered),
            "graph_attribute_num": int(len(ent_list)),
            "nmi_mean": float(mean_vals["nmi"]),
            "ami_mean": float(mean_vals["ami"]),
            "ari_mean": float(mean_vals["ari"]),
            "nmi_std": float(std_vals["nmi"]),
            "ami_std": float(std_vals["ami"]),
            "ari_std": float(std_vals["ari"]),
            "data_event_num": int(K),
            "model_event_num_mean": float(model_event_mean),
            "model_event_num_std": float(model_event_std),
            "model_event_nums": [int(x) for x in df_seed["model_event_num"].tolist()],
        }

    def create_bipartitegraph(self, df, Xv, ent2ts, ent_list):
        cos_sim = cosine_similarity(Xv.cpu().numpy())
        dists = 1.0 - cos_sim
        triu_idx = np.triu_indices_from(dists, k=1)
        valid_dists = dists[triu_idx]
        positive_dists = valid_dists[valid_dists > 0]
        sigma = np.median(positive_dists) if positive_dists.size else 1.0
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = 1.0

        Elist, Edict, Hlist = [], {}, []
        for idx, ent in enumerate(ent_list):
            e = [item[0] for item in ent2ts[ent]]
            Elist.append(e)
            Edict[ent] = e

            cos_sub = cos_sim[np.ix_(e, e)]
            dist_sub = 1.0 - cos_sub
            K = np.exp(-(dist_sub ** 2) / (sigma ** 2))
            np.fill_diagonal(K, 0.0)
            we = K.sum() / (len(e) * (len(e) - 1))
            _importance = torch.FloatTensor([item[1] / 100 for item in ent2ts[ent]])
            Hlist.append(we * _importance)

        V = len(df)
        noloop_E = len(Elist)
        for v in range(V):
            Elist.append([v])
            Hlist.append([1.0])
        return noloop_E, Elist, Hlist

    def evaluate(self, ground_truths, predictions):
        nmi = metrics.normalized_mutual_info_score(ground_truths, predictions)
        ami = metrics.adjusted_mutual_info_score(ground_truths, predictions)
        ari = metrics.adjusted_rand_score(ground_truths, predictions)
        return nmi, ami, ari


class NNlayer(nn.Module):
    def __init__(self, in_featuresV, in_featuresE, hid_features, out_features, nlayer, norm):
        super().__init__()
        self.nlayer = nlayer
        self.act = nn.ReLU()
        self.dp = 0.2
        self.encoderV = MLP(
            in_featuresV, hid_features, hid_features, num_layers=2, dropout=self.dp, Normalization=norm, InputNorm=True
        )
        self.encoderE = MLP(
            in_featuresE, hid_features, hid_features, num_layers=2, dropout=self.dp, Normalization=norm, InputNorm=True
        )
        self.conv = Conv(hid_features, hid_features, num_layers=2, dropout=self.dp, Normalization=norm, Input_norm=True)
        self.decoder = MLP(
            hid_features + hid_features,
            hid_features,
            out_features,
            num_layers=2,
            dropout=self.dp,
            Normalization=norm,
            InputNorm=False,
        )
        self.reset_parameters()

    def reset_parameters(self):
        self.encoderV.reset_parameters()
        self.encoderE.reset_parameters()
        self.conv.reset_parameters()
        self.decoder.reset_parameters()

    def encode(self, data):
        hv = self.encoderV(data.Xv)
        he = self.encoderE(data.Xe)
        he = self.act(torch.cat([he, hv], dim=0))
        hv0 = hv
        for i in range(self.nlayer):
            hv = self.act(hv)
            hv = self.conv(hv, he, data.vertex, data.edge, data.w)
        return hv, hv0

    def forward(self, data):
        z, hv0 = self.encode(data)
        return z, self.decoder(self.act(torch.cat([hv0, z], dim=-1)))


class Conv(nn.Module):
    def __init__(self, in_features, out_features, num_layers, dropout, Normalization="None", Input_norm=False):
        super().__init__()
        self.W1 = MLP(
            in_features + in_features,
            out_features,
            out_features,
            num_layers,
            dropout=dropout,
            Normalization=Normalization,
            InputNorm=Input_norm,
        )
        self.W2 = MLP(
            in_features + out_features,
            out_features,
            out_features,
            num_layers,
            dropout=dropout,
            Normalization=Normalization,
            InputNorm=Input_norm,
        )

    def reset_parameters(self):
        self.W1.reset_parameters()
        self.W2.reset_parameters()

    def forward(self, Xv, Xe, vertex, edge, w):
        Sv = Xv[..., vertex, :]
        Se = Xe[..., edge, :]
        Xve = self.W1(torch.cat([Se, Sv], dim=-1))
        _Xe = scatter_wmean(Xve, edge, w, dim_size=Xe.shape[-2])
        Xev = self.W2(torch.cat([Sv, _Xe[..., edge, :]], -1))
        _Xv = scatter_wmean(Xev, vertex, w, dim_size=Xv.shape[-2])
        return _Xv
