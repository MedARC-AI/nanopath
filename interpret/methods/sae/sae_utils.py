# interpret/methods/sae/sae_utils.py: the reusable parts of the SAE method: the SAE, its training (train_sae) and the naming of its latents (label_concepts, top_labels).
# inspired by Le et al. 2024 (arXiv 2407.10785).

import torch
import wandb
from scipy.stats import pearsonr
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

# -------------------------------------------------------------------------------------------------
# SPARSE AUTOENCODER
# -------------------------------------------------------------------------------------------------

class SAE(torch.nn.Module):
    # in_channels tile features in, dict_size latents between the two layers
    def __init__(self, in_channels, dict_size, l1_weight):
        super().__init__()
        self._l1_weight = l1_weight
        # use register buffer to save mean and std alongside the trained SAE weights
        self.register_buffer("mean", torch.zeros(in_channels))  # (in_channels,) set from the training tiles by train_sae
        self.register_buffer("std", torch.ones(in_channels))  # (in_channels,), set from the training tiles by train_sae
        self.encoder = torch.nn.Linear(in_channels, dict_size)
        self.decoder = torch.nn.Linear(dict_size, in_channels)

    def _standardize(self, tiles):  # (batch_size, in_channels) -> (batch_size, in_channels)
        return (tiles - self.mean) / self.std

    def encode(self, tiles):  # (batch_size, in_channels) -> (batch_size, dict_size)
        return torch.relu(self.encoder(self._standardize(tiles)))

    def decode(self, sae_embeddings):  # (batch_size, dict_size) -> (batch_size, in_channels)
        return self.decoder(sae_embeddings)

    def forward(self, tiles):  # (batch_size, in_channels) -> (batch_size, in_channels), (batch_size, dict_size)
        sae_embeddings = self.encode(tiles)
        return self.decode(sae_embeddings), sae_embeddings

    # each loss component is averaged over the batch
    def losses(self, tiles):  # (batch_size, in_channels) -> total loss, reconstruction error, l1 term (scalars), (batch_size, dict_size)
        reconstruction, sae_embeddings = self(tiles)  # (batch_size, in_channels), (batch_size, dict_size)
        target = self._standardize(tiles)  # (batch_size, in_channels), standardize to get same scale for every channel's error (so no channel dominates the loss)
        reconstruction_error = torch.nn.functional.mse_loss(reconstruction, target)  # (batch_size, in_channels) -> scalar, averaged over tiles and channels
        l1_term = self._l1_weight * torch.nn.functional.l1_loss(sae_embeddings, torch.zeros_like(sae_embeddings))  # (batch_size, dict_size) -> scalar
        total_loss = reconstruction_error + l1_term
        return total_loss, reconstruction_error, l1_term, sae_embeddings

# -------------------------------------------------------------------------------------------------
# SAE TRAINING
# -------------------------------------------------------------------------------------------------

# Splits the tiles into train, validation, and held-out test set.
# Every split keeps a slide on one side only, and the stratified field keeps its distribution in all of them.
def split_tiles(all_labels, cfg, seed):  # all_labels: {field: (N,)} on the CPU
    strata = all_labels[cfg["stratify"]].numpy()  # (N,)
    groups = all_labels[cfg["leakage_group"]].numpy()  # (N,)
    all_indices = list(range(len(strata)))
    # first split: 1 / num_folds of the tiles is held out (20% with 5 folds), the rest is training
    splitter = StratifiedGroupKFold(n_splits=cfg["num_folds"], shuffle=True, random_state=seed)
    folds = splitter.split(all_indices, strata, groups=groups)
    train_indices, heldout_indices = next(folds)
    # second split: the held-out tiles are halved into validation and test (10% each with 5 folds)
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    halves = splitter.split(heldout_indices, strata[heldout_indices], groups=groups[heldout_indices])
    val_halve, test_halve = next(halves)
    val_indices, test_indices = heldout_indices[val_halve], heldout_indices[test_halve]
    # convert the 3 sets into torch tensors
    train_indices, val_indices, test_indices = torch.from_numpy(train_indices), torch.from_numpy(val_indices), torch.from_numpy(test_indices)  # (N_train,), (N_val,), (N_test,) on the CPU
    return train_indices, val_indices, test_indices

# Trains an SAE on the token vectors of one layer, whatever they are (CLS, mean of patch tokens, etc). The caller makes the splits (split_tiles) and passes the train and validation ones in.
def train_sae(tiles, train_indices, val_indices, cfg, model_cfg, run_name, wandb_dir, weights_path):  # tiles: (N, in_channels) on the device, train_indices and val_indices: (N_train,), (N_val,) on the CPU, wandb_dir and weights_path: Path
    wandb_dir.mkdir(parents=True, exist_ok=True)
    wandb.init(project="nanopath", name=run_name, config={**cfg, **model_cfg}, dir=str(wandb_dir))

    # construct SAE
    in_channels = tiles.shape[1]
    dict_size = model_cfg["expansion"] * in_channels  # expansion x in_channels latents
    sae = SAE(in_channels, dict_size, cfg["l1_weight"]).to(tiles.device)

    # standardize with the statistics of the training tiles only, so no validation tile informs the SAE
    train_tiles = tiles[train_indices]  # (N_train, in_channels)
    sae.mean.copy_(train_tiles.mean(dim=0))
    sae.std.copy_(train_tiles.std(dim=0))
    optimizer = torch.optim.Adam(sae.parameters(), lr=cfg["learning_rate"])

    # train for the epochs; after each epoch, log the loss curves and the ultra-low and dead latent counts
    batch_size = cfg["batch_size"]  # tiles per gradient step
    # the tiles are one (N, C) block already on the device, so batches are plain indexing instead of a DeviceLoader
    for epoch in tqdm(range(cfg["epochs"]), desc="SAE epochs"):
        shuffled_indices = train_indices[torch.randperm(len(train_indices))]  # (N_train,)
        for start in range(0, len(shuffled_indices), batch_size):  # plain loop: a nested tqdm bar writes a new log line per update
            batch = tiles[shuffled_indices[start:start + batch_size]]  # (batch_size, in_channels)
            loss, _, _, _ = sae.losses(batch)  # the paper's loss, one gradient step per batch [paper]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # the epoch's values on the training and the validation tiles, without gradients
        log = {}
        with torch.inference_mode():
            for split_name, indices in (("train", train_indices), ("val", val_indices)):
                total, reconstruction_error, l1_term, sae_embeddings = sae.losses(tiles[indices])  # scalars, (N_split, dict_size)
                active_fraction = (sae_embeddings > 0).float().mean(dim=0)  # (dict_size,) the share of the split's tiles on which each latent fires
                log[f"{split_name}/reconstruction"] = reconstruction_error.item()
                log[f"{split_name}/l1_term"] = l1_term.item()
                log[f"{split_name}/total"] = total.item()
                log[f"{split_name}/num_ultra_low"] = (active_fraction < cfg["ultra_low_fraction"]).sum().item()  # includes the dead latents
                # zero activations get no gradient, so they cannot recover: tracked for that reason [ours]
                log[f"{split_name}/num_dead"] = (active_fraction == 0).sum().item()
        wandb.log({**log, "epoch": epoch})
    torch.save(sae.state_dict(), weights_path)  # the state dict also holds the standardization statistics
    wandb.finish()

    return sae

# -------------------------------------------------------------------------------------------------
# CONCEPT LABELING
# -------------------------------------------------------------------------------------------------

# once per SAE: each latent's Pearson correlation with every label on the given tiles, and its labels ranked by absolute correlation.
def label_concepts(sae_embeddings, targets, labels):  # sae_embeddings: (N, dict_size) on the CPU, targets: (N, T) float on the CPU, labels: T names
    # STEP 1: Pearson correlation of every latent with every label, one scipy call per pair
    embeddings_np, targets_np = sae_embeddings.numpy(), targets.numpy()
    correlations = torch.zeros(embeddings_np.shape[1], targets_np.shape[1])  # (dict_size, T)
    for latent in range(embeddings_np.shape[1]):
        for label in range(targets_np.shape[1]):
            # correlate a certain latent channel's activations across the given tiles with the selected label's raw values on those tiles
            correlations[latent, label] = float(pearsonr(embeddings_np[:, latent], targets_np[:, label])[0])
    # a latent that never fires has zero variance, so pearsonr gives NaN there: its correlation is 0
    correlations = correlations.nan_to_num(0.0)  # (dict_size, T) signed: the sign says which side of the label the latent is on

    # STEP 2: rank each latent's labels by absolute correlation, strongest link first, a strong negative link counts as much as a positive one
    abs_correlations = correlations.abs()  # (dict_size, T) the strength of each link
    ranking = abs_correlations.argsort(dim=1, descending=True).tolist()  # (dict_size, T) label indices, strongest first
    ranked_labels = []
    for latent, latent_ranking in enumerate(ranking):
        ranked_labels.append([(labels[label], correlations[latent, label].item()) for label in latent_ranking])  # (T,) (name, signed correlation) pairs

    return {"ranked_labels": ranked_labels, "correlations": correlations}

# per tile: the top num_latents latents that fire, each with all its labels as (label, signed correlation), strongest link first.
def top_labels(sae_embedding, naming, num_latents):
    values, latents = sae_embedding.topk(num_latents)  # (num_latents,) each
    active = []
    for value, latent_index in zip(values.tolist(), latents.tolist()):
        if value > 0:  # inactive latents are skipped
            active.append({"latent_index": latent_index, "activation": value, "labels": naming["ranked_labels"][latent_index]})
    return active

