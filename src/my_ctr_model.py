# =========================================================================
# MMCTRNet - notre modèle CTR pour la Tâche 2 (MM-CTR WWW 2025, MicroLens_1M_x2)
#
# Écrit pour ce projet. Idées dont il s'inspire (citées dans le rapport) :
#   - séquence d'historique encodée par un Transformer (solution gagnante 2025,
#     arXiv:2505.03543) ;
#   - attention ciblée sur l'historique (DIN, Zhou et al., KDD 2018) ;
#   - croisement explicite de features DCNv2 (Wang et al., WWW 2021), avec les
#     couches CrossNetV2 / MLP_Block de la bibliothèque officielle FuxiCTR.
#
# Différences avec la solution gagnante :
#   - le Transformer lit seulement l'historique (+ encodage de position appris),
#     et le masque suit dès le départ la convention de PyTorch (True = ignorer) ;
#   - 3 résumés de l'historique : long terme (moyenne), court terme (k derniers),
#     intérêt ciblé (attention de la vidéo cible sur l'historique) ;
#   - 2 scores de similarité cible / historique, qui exploitent directement
#     l'espace des embeddings contrastifs de la Tâche 1 ;
#   - garde-fous de stabilité intégrés (pas de patch à appliquer).
# =========================================================================

import torch
from torch import nn
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding, MLP_Block, CrossNetV2
from fuxictr.utils import not_in_whitelist


class SequenceEncoder(nn.Module):
    """Encode l'historique et le résume en 3 vecteurs + 2 scores."""

    def __init__(self, dim, max_len=64, num_heads=1, layers=2,
                 dim_feedforward=256, dropout=0.2, short_k=8):
        super().__init__()
        self.short_k = short_k
        self.pos = nn.Embedding(max_len, dim)               # position dans l'historique
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads,
                                           dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.query = nn.Linear(dim, dim)                     # la vidéo cible -> requête
        self.scale = dim ** -0.5

    @staticmethod
    def masked_mean(x, m):
        # x : (B, L, D), m : (B, L) avec 1 = vraie vidéo
        return (x * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)

    def forward(self, target, seq, mask):
        # target : (B, D) ; seq : (B, L, D) ; mask : (B, L), 1 = vraie vidéo, 0 = padding
        B, L, _ = seq.shape
        mask = mask.float()
        has_hist = (mask.sum(1) > 0).float().unsqueeze(-1)   # 0 si historique vide

        # Convention PyTorch : True = position à IGNORER -> on ignore le padding.
        ignore = mask == 0
        # Un historique entièrement vide ferait des NaN dans l'attention :
        # on laisse une position visible, puis on annule le résultat (has_hist).
        ignore[:, -1] = ignore[:, -1] & (mask.sum(1) > 0)

        pos = self.pos(torch.arange(L, device=seq.device)).unsqueeze(0)
        h = self.encoder(seq + pos, src_key_padding_mask=ignore)
        h = h * mask.unsqueeze(-1)                           # padding remis à zéro

        # 1) intérêt à long terme : moyenne sur tout l'historique
        long_term = self.masked_mean(h, mask)

        # 2) intérêt à court terme : moyenne des k dernières vidéos (les plus récentes)
        k = min(self.short_k, L)
        short_term = self.masked_mean(h[:, -k:], mask[:, -k:])

        # 3) intérêt ciblé : la vidéo cible "interroge" l'historique
        scores = torch.einsum("bd,bld->bl", self.query(target), h) * self.scale
        scores = scores.masked_fill(mask == 0, -1e4)
        att = torch.softmax(scores, dim=-1) * mask
        targeted = torch.einsum("bl,bld->bd", att, h)

        # 4) similarités cible / historique dans l'espace d'entrée
        #    (qui contient les embeddings contrastifs de la Tâche 1)
        t = nn.functional.normalize(target, dim=-1)
        s = nn.functional.normalize(seq, dim=-1)
        cos = torch.einsum("bd,bld->bl", t, s)
        sim_max = cos.masked_fill(mask == 0, -1.0).max(dim=1).values.unsqueeze(-1)
        sim_mean = self.masked_mean(cos.unsqueeze(-1), mask)

        out = torch.cat([long_term, short_term, targeted, sim_max, sim_mean], dim=-1)
        return out * has_hist


class MMCTRNet(BaseModel):
    def __init__(self,
                 feature_map,
                 model_id="MMCTRNet",
                 gpu=-1,
                 learning_rate=5e-4,
                 embedding_dim=64,
                 max_len=64,
                 num_heads=1,
                 transformer_layers=2,
                 dim_feedforward=256,
                 transformer_dropout=0.2,
                 short_k=8,
                 dcn_cross_layers=3,
                 dcn_hidden_units=[1024, 512, 256],
                 mlp_hidden_units=[64, 32],
                 hidden_activations="ReLU",
                 net_dropout=0.2,
                 batch_norm=False,
                 accumulation_steps=1,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super().__init__(feature_map, model_id=model_id, gpu=gpu,
                         embedding_regularizer=embedding_regularizer,
                         net_regularizer=net_regularizer, **kwargs)
        self.feature_map = feature_map
        self.accumulation_steps = accumulation_steps

        # Taille du vecteur d'une vidéo (item_id + item_tags + item_emb_d128 de la Tâche 1)
        self.item_dim = 0
        self.other_dim = 0
        for name, spec in feature_map.features.items():
            if spec["type"] == "meta":
                continue
            d = spec.get("embedding_dim", embedding_dim)
            if spec.get("source") == "item":
                self.item_dim += d
            else:
                self.other_dim += d                          # likes_level, views_level

        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        self.seq_encoder = SequenceEncoder(self.item_dim, max_len=max_len,
                                           num_heads=num_heads, layers=transformer_layers,
                                           dim_feedforward=dim_feedforward,
                                           dropout=transformer_dropout, short_k=short_k)

        # entrée = autres features + vidéo cible + 3 résumés + 2 similarités
        in_dim = self.other_dim + 4 * self.item_dim + 2
        self.cross = CrossNetV2(in_dim, dcn_cross_layers)    # croisements explicites
        self.deep = MLP_Block(input_dim=in_dim, output_dim=None,
                              hidden_units=dcn_hidden_units,
                              hidden_activations=hidden_activations,
                              dropout_rates=net_dropout, batch_norm=batch_norm)
        self.head = MLP_Block(input_dim=in_dim + dcn_hidden_units[-1], output_dim=1,
                              hidden_units=mlp_hidden_units,
                              hidden_activations=hidden_activations,
                              output_activation=self.output_activation)

        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        batch_dict, item_dict, mask = self.get_inputs(inputs)
        B = mask.shape[0]

        # vecteurs des vidéos : L vidéos d'historique + la vidéo cible (dernière)
        items = self.embedding_layer(item_dict, flatten_emb=True).view(B, -1, self.item_dim)
        target, seq = items[:, -1], items[:, :-1]

        parts = []
        if batch_dict:
            parts.append(self.embedding_layer(batch_dict, flatten_emb=True))
        parts += [target, self.seq_encoder(target, seq, mask)]
        x = torch.cat(parts, dim=-1)

        y_pred = self.head(torch.cat([self.cross(x), self.deep(x)], dim=-1))
        y_pred = torch.nan_to_num(y_pred, nan=0.5).clamp(1e-6, 1 - 1e-6)
        return {"y_pred": y_pred}

    def get_inputs(self, inputs, feature_source=None):
        batch_dict, item_dict, mask = inputs
        X = {}
        for name, value in batch_dict.items():
            if name in self.feature_map.labels:
                continue
            spec = self.feature_map.features[name]
            if spec["type"] == "meta":
                continue
            if feature_source and not_in_whitelist(spec["source"], feature_source):
                continue
            X[name] = value.to(self.device)
        item_dict = {k: v.to(self.device) for k, v in item_dict.items()}
        return X, item_dict, mask.to(self.device)

    def get_labels(self, inputs):
        y = inputs[0][self.feature_map.labels[0]].to(self.device)
        return y.float().view(-1, 1)

    def get_group_id(self, inputs):
        return inputs[0][self.feature_map.group_id]

    def train_step(self, batch_data):
        out = self.forward(batch_data)
        loss = self.compute_loss(out, self.get_labels(batch_data)) / self.accumulation_steps
        loss.backward()
        if (self._batch_index + 1) % self.accumulation_steps == 0:
            gn = nn.utils.clip_grad_norm_(self.parameters(), self._max_gradient_norm)
            if torch.isfinite(gn):                           # batch "explosé" -> ignoré
                self.optimizer.step()
            self.optimizer.zero_grad()
        return loss
