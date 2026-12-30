# interpret/methods/sae/confidence_sae.py: discover SAE latents that have the potential to track model confidence.
# 
# we intentionally don't implement labelling experiments that include training some secondary model (eg a linear probe) as
# such an additional training introduces subtle data leakage questions (on what data do you train the secondary model, on what data do you model select it, 
# how do these sets relate to the train/val/test split of the SAE and how can we be sure no subtle leakage is happening between the two trainings, etc.) 
# ie we would rather not fall victim to data leakage that is subtle to reason about and are therefore making the decision to not implement such experiments.

import math
import numpy as np
import random
import torch
from einops import rearrange
from pathlib import Path
from matplotlib import rc_context
from matplotlib.figure import Figure
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import gaussian_blur
from interpret.data import DeviceLoader
from interpret.methods.sae.sae_utils import label_concepts, split_tiles, train_sae

MAX_ROUNDS = 1000  # candidate-loop rounds before a batch's unfilled tiles are skipped

class ConfidenceSAE:
    def __init__(self, activation_datasets, model, device, data_cfg, seed, method_cfg, batch_size, dataset_name, results_dir, wandb_dir):
        self._activation_datasets = activation_datasets  
        self._model = model  
        self._device = device
        self._mean = torch.tensor(data_cfg["mean"]).reshape(3, 1, 1).to(device)
        self._std = torch.tensor(data_cfg["std"]).reshape(3, 1, 1).to(device)
        self._seed = seed  # only for the fold splitter (the seeding policy is in main() of interpret.py)
        self._batch_size = batch_size  # batch size of the candidate loop and the forward pass
        # this dataset's stratification field, picked from its per-dataset entry
        sae_train_cfg = {**method_cfg["train"], "stratify": method_cfg["train"]["stratify"][dataset_name]}
        self._cfg = {**method_cfg, "train": sae_train_cfg}
        self._dataset_name = dataset_name  # for the W&B run
        self._results_dir = Path(results_dir)  # this run's folder, where the SAE weights are saved
        self._wandb_dir = Path(wandb_dir)  # the W&B files go under /data, not the repo (see AGENTS.md)
        self.results = None  # set by run(), the results contract is in run_pipeline of interpret.py

    def run(self):
        layer_name = list(self._activation_datasets.keys())[self._cfg["layer"]]  # the kept layer, by index in forward order
        activation_dataset = self._activation_datasets[layer_name]

        # -------------------------------------------------------------------------------------------------
        # TRAIN SAE
        # -------------------------------------------------------------------------------------------------

        tiles = activation_dataset.get_block("activations", "cls")  # (N, C) on the device
        all_labels = activation_dataset.get_block("labels", to_device=False)  # {field: (N,)} on the CPU
        run_name = f"confidence_sae-{self._dataset_name}-{layer_name}"
        weights_path = self._results_dir / "confidence_sae_weights.pt"  # not sae_weights.pt, which full_image_sae writes here
        train_indices, val_indices, test_indices = split_tiles(all_labels, self._cfg["train"], self._seed)  # (N_train,), (N_val,), (N_test,)
        # NOTE: validation set is used here to report validation curves and for picking the latents later on, ideally we would create a 4-way split so that this set does not serve two purposes
        sae = train_sae(tiles, train_indices, val_indices, self._cfg["train"], self._cfg["model"], run_name, self._wandb_dir, weights_path)

        # -------------------------------------------------------------------------------------------------
        # LABEL THE SAE CHANNELS
        # -------------------------------------------------------------------------------------------------
                
        experiment_names = self._cfg["perturbations"]["methods"]

        # PHASE 1: correlate each latent with each experiment's measured intensity on the validation tiles (val_correlations) 
        _, val_correlations, _ = self._correlate_split(activation_dataset, layer_name, sae, val_indices)  # val_correlations: experiment name to (dict_size,) signed validation correlation of each latent

        # PHASE 2: select the strong latents on validation
        strong_r = self._cfg["selection"]["strong_r"]
        strong_latents = []  # latent indices that pass
        for latent in range(sae.encoder.out_features):  # every SAE channel
            for experiment_name in experiment_names:  # loop over the experiments
                if val_correlations[experiment_name][latent].abs() >= strong_r:
                    strong_latents.append(latent)
                    break  # one strong experiment is enough, avoid appending twice

        # PHASE 3: same as PHASE 1 on the test tiles, for reporting only, selection never reads them
        test_experiments, test_correlations, debug = self._correlate_split(activation_dataset, layer_name, sae, test_indices)  # test_correlations: experiment name to (dict_size,) signed test correlation of each latent
        
        # store results
        test_embeddings = {name: test_experiments[name][0] for name in experiment_names}
        test_targets = {name: test_experiments[name][1] for name in experiment_names}
        self.results = {"layer_name": layer_name, "test_embeddings": test_embeddings, "test_targets": test_targets, "test_correlations": test_correlations, "val_correlations": val_correlations, "strong_latents": strong_latents, "strong_r": strong_r, "debug": debug}

    # runs the experiments on the given split and correlates every latent with each experiment's intensity
    def _correlate_split(self, activation_dataset, layer_name, sae, indices):
        experiments, debug = self._perturbation_experiments(activation_dataset, layer_name, sae, indices)
        correlations = {}  # experiment name to (dict_size,) signed correlation of each latent
        for name, (embeddings, values) in experiments.items():
            correlations[name] = label_concepts(embeddings, values.unsqueeze(1), [name])["correlations"][:, 0]  # column 0 is the single label's vector
        return experiments, correlations, debug

    # runs each experiment type on the given tiles (validation or test) until each intensity bucket holds one tile of every batch, then returns each type's SAE codes against its intensity
    # also returns the first kept tile per (type, bucket) for the debug plot
    def _perturbation_experiments(self, activation_dataset, layer_name, sae, indices):
        # each type walks the given tiles in batches of batch_size tiles, each bucket of its type takes an equal share of every batch
        coverage = self._cfg["perturbations"]["coverage"]
        num_buckets = coverage["buckets"]  # per type
        assert coverage["batch_size"] % num_buckets == 0, "batch_size must be divisible by buckets"
        quota = coverage["batch_size"] // num_buckets  # tiles each bucket takes per batch
        kept = {}  # type name to (kept perturbed tiles on the device, their intensities)
        for name in self._cfg["perturbations"]["methods"]:
            low, high = self._cfg["perturbations"]["strength_ranges"][name]  # this type's range from the config
            cap = coverage["cap"][name]  # this type's highest kept intensity
            loader = DeviceLoader(activation_dataset, self._device, indices, coverage["batch_size"], shuffle=True)  # one pass over the given tiles per type in steps of batch_size
            perturbed_tiles, kept_intensities = [], []  # one entry per kept tile of this type, on the device until the forward pass
            for b, batch in enumerate(loader):
                images = batch["image"]  # (K, 3, H, W) rgb tiles in [0, 1]
                pending = set(range(len(images)))  # tiles of this batch still without a kept perturbation
                counts = [0] * num_buckets  # kept tiles per bucket in this batch
                rounds = 0
                # resample until every tile holds a perturbation with each bucket at quota, so every batch keeps the same number per bucket
                while len(pending) > 0 and rounds < MAX_ROUNDS:
                    rounds += 1
                    for i in sorted(pending):  # fixed order, so the random draws per tile are reproducible
                        strength = random.uniform(low, high)  # seeded by set_seeds in run_pipeline
                        perturbed = self._perturb(batch, i, name, strength)  # (3, H, W) in (-inf, inf), no assumed scale as we may implement a diverse set of perturbations
                        intensity = (perturbed - images[i]).abs().mean().item()  # in [0, inf): some perturbations may leave the perturbed tile outside [0, 1] which can drive the intensity above [0, 1] (not below because we take absolute values)
                        bucket = self._get_bucket_index(intensity, cap)
                        if intensity < cap and counts[bucket] < quota:
                            perturbed_tiles.append(perturbed)  # (3, H, W) on the device
                            kept_intensities.append(intensity)
                            counts[bucket] += 1
                            pending.discard(i)
                if pending: print(f"{name} batch {b}: skipped {len(pending)} tiles after {MAX_ROUNDS} rounds, unfilled buckets {[k for k in range(num_buckets) if counts[k] < quota]}")
            kept[name] = (perturbed_tiles, kept_intensities)
        
        debug = {}
        hook_storage = {}
        self._model.register_interpretability_hooks(hook_storage)
        experiments = {}  # type name to (SAE codes (n, dict_size), intensity (n,))
        for name, (perturbed_tiles, kept_intensities) in kept.items():
            cap = coverage["cap"][name]
            debug[name] = [None] * num_buckets
            # the first kept tile of each bucket, for the debug plot
            for tile, intensity in zip(perturbed_tiles, kept_intensities):
                bucket = self._get_bucket_index(intensity, cap)
                if debug[name][bucket] is None:
                    # perturbed range is unknown, so clamp to [0, 1]: strong perturbations visually saturate here
                    # instead of byte() wrapping out-of-range values, which is the honest display of a very strong perturbation
                    debug[name][bucket] = {"tile": (tile.clamp(0, 1) * 255).byte().cpu(), "intensity": intensity}  # (3, H, W) uint8

            # forward pass over this type's kept tiles, in batches of extract.batch_size
            codes = []  # one (K, dict_size) CPU tensor per chunk, K = batch_size except the last chunk (the remainder)
            for start in range(0, len(perturbed_tiles), self._batch_size):
                perturbed_batch = torch.stack(perturbed_tiles[start:start + self._batch_size])  # (K, 3, H, W) the perturbed tiles
                normalized = (perturbed_batch - self._mean) / self._std  # (K, 3, H, W) the model input
                hook_storage.clear()  # the hooks hold this dict, so clear it in place
                with torch.inference_mode():
                    self._model(normalized)
                    cls = hook_storage[layer_name]["cls"]  # (K, 1, C) the CLS group of the kept layer
                    assert cls.shape[1] == 1, f"'cls' has {cls.shape[1]} tokens at {layer_name}, expected 1"
                    cls = cls.squeeze(1)  # (K, C)
                    sae_codes = sae.encode(cls).cpu()  # (K, dict_size) on the CPU
                    codes.append(sae_codes)
            experiments[name] = (torch.cat(codes), torch.tensor(kept_intensities))
        return experiments, debug

    # chops a (3, H, W) image into (3, N, side, side) blocks, row-major over the block grid
    def _to_blocks(self, image, side):
        # left of the arrow: we chop the original H and W, each into a grid of blocks times the size inside a block
        # H becomes (block_row, h): block_row counts blocks down the image, h is the row inside a block, with H = block_row * side
        # W becomes (block_col, w): block_col counts blocks across the image, w is the column inside a block, with W = block_col * side
        # this chop is well defined because every H index has exactly one (block_row, h) pair and every pair is exactly one H index, same for W
        # no bytes move here: the memory is still the same row-major line, we only add new index dimensions to read it with
        # the indices now have different jobs: block_row and block_col pick the block, h and w pick the position inside it
        # 
        # right of the arrow: we reorder the indices so block_row and block_col sit next to each other, then merge them into one N index
        # permute only swaps which index is outer and which is inner, which again only changes the metadata (strides), no bytes move
        # the merge is the one step that rewrites memory: blocks are no longer contiguous in the original row-major line, so reshape copies them
        # after that copy each block is laid out contiguously, one block after another, so the result is (3, N, side, side)
        # the reordering is well defined because it is a bijection: the same N index always means the same (block_row, block_col) pair
        # 
        # each parenthesis can only infer one dimension, so we give h and w; a bare name like c is read straight from the input shape
        return rearrange(image, "c (block_row h) (block_col w) -> c (block_row block_col) h w", h=side, w=side)  # (3, N, side, side)

    # inverse of _to_blocks: reassembles (3, N, side, side) blocks into an image of the given shape
    def _from_blocks(self, blocks, shape, side):
        blocks_per_col = int(shape[-2] / side)
        blocks_per_row = int(shape[-1] / side)
        return rearrange(blocks, "c (block_row block_col) h w -> c (block_row h) (block_col w)", block_row=blocks_per_col, block_col=blocks_per_row)  # (3, H, W)

    # moves a fraction of the blocks, the same ones in every channel
    def _shuffle(self, blocks, fraction):
        blocks = blocks.clone()  # for shuffle_1 the blocks are a view of the image, so write to a copy
        n = blocks.shape[1]
        count = round(fraction * n)  # how many blocks move
        image_moving_slots = torch.randperm(n)[:count]  # slots (in the image) of the blocks that will move
        moving_blocks = blocks[:, image_moving_slots, :, :]  # grab the blocks that will be moving
        shuffled = moving_blocks[:, torch.randperm(count), :, :]  # shuffle the moving blocks among themselves
        blocks[:, image_moving_slots, :, :] = shuffled  # put them back into their slots in the image
        return blocks

    # perturbations that simulate loss of confidence in the prediction (if they occurred in real life a human practitioner should say "cant diagnose this with confidence")
    def _perturb(self, batch, i, kind, strength):
        images = batch["image"]  # (B, 3, H, W)
        image = images[i]
        if kind == "blur":
            # kernel_size is the width of the blur's square weight grid, in pixels:
            # why 3 *:    ceil(3 * sigma) pixels from the center to the edge on one side, reaching 3 sigma (see https://en.wikipedia.org/wiki/68%E2%80%9395%E2%80%9399.7_rule)
            # why 2 *:    the same ceil(3 * sigma) reach is mirrored on the other side of the center, so the pixels outside the center total 2 * ceil(3 * sigma)
            # why + 1:    the center pixel itself, which is counted in the width, so the total width is 2 * ceil(3 * sigma) + 1 and the kernel has exactly one center pixel
            kernel_size = 2 * math.ceil(3 * strength) + 1  
            perturbed = gaussian_blur(image, [kernel_size] * 2, [strength] * 2)  # the same sigma on both axes
        elif kind == "brightness":
            perturbed = image * strength
        elif kind == "noise":
            perturbed = image + torch.randn_like(image) * strength  # strength is the noise standard deviation
        elif kind == "saturation":
            perturbed = ColorJitter(saturation=strength)(image)
        elif kind == "hue":
            perturbed = ColorJitter(hue=strength)(image)  # torchvision's hue limit is 0.5
        elif kind.startswith("shuffle_"):
            # kind is shuffle_<side>: blocks of side x side pixels (shuffle_1 is pixels)
            side = int(kind.split("_")[1])
            assert image.shape[-2] % side == 0 and image.shape[-1] % side == 0, f"{kind} needs side to divide H and W evenly"

            blocks = self._to_blocks(image, side)  # (3, N, side, side)
            shuffled = self._shuffle(blocks, strength)  # (3, N, side, side)
            perturbed = self._from_blocks(shuffled, image.shape, side)  # (3, H, W)
        elif kind.startswith("mixed_"):
            # kind is mixed_<side>: a strength fraction of this image's blocks, at random positions, is replaced by the partner's blocks at the same positions
            side = int(kind.split("_")[1])
            assert image.shape[-2] % side == 0 and image.shape[-1] % side == 0, f"{kind} needs side to divide H and W evenly"

            # find partner image for mixing from a different class
            # random order, not the first match, so each pass over the dataloader pairs this image with a different partner
            classes = batch["labels"][self._cfg["train"]["stratify"]]  # (B,) the class of each tile, mix partners must differ in it
            image_class = classes[i]
            other_class = [j for j in range(len(images)) if classes[j] != image_class]  # batch indices of the tiles from another class
            partner = random.choice(other_class)  # a uniformly random one of them
            
            blocks = self._to_blocks(image, side)  # (3, N, side, side)
            partner_blocks = self._to_blocks(images[partner], side)  # (3, N, side, side)
            count = round(strength * partner_blocks.shape[1])  # how many blocks come from the partner
            partner_slots = torch.randperm(blocks.shape[1])[:count]  # random slots in the original image
            mixed = blocks.clone()  # blocks is a view for side 1, so write to a copy
            mixed[:, partner_slots] = partner_blocks[:, partner_slots]
            perturbed = self._from_blocks(mixed, image.shape, side)  # (3, H, W)

        assert perturbed.shape == image.shape, f"{kind} changed the tile shape to {tuple(perturbed.shape)}"

        return perturbed

    # bucket i covers [i * bucket_width, (i + 1) * bucket_width), e.g. with cap 0.2 and 10 buckets, bucket_width is 0.02 so 0.05 sits in bucket 2
    def _get_bucket_index(self, intensity, cap):
        bucket_width = cap / self._cfg["perturbations"]["coverage"]["buckets"]
        return math.floor(intensity / bucket_width)

    # -------------------------------------------------------------------------------------------------
    # PLOTTING
    # -------------------------------------------------------------------------------------------------

    def plot(self):
        layer_name = self.results["layer_name"]
        row_names = self._cfg["perturbations"]["methods"]  # one row per perturbation type
        figures = {}

        # one row per experiment: the histogram of every latent's signed correlation over a fixed [-1, 1] axis
        figure = Figure(figsize=(8, 2.4 * len(row_names)), constrained_layout=True)
        axes = figure.subplots(len(row_names), 1, sharex=True, squeeze=False)
        for axis, name in zip(axes[:, 0], row_names):
            axis.hist(self.results["test_correlations"][name].numpy(), bins=50, range=(-1, 1), color="tab:blue", alpha=0.6)  # (dict_size,)
            axis.axvline(0, color="black", linewidth=0.8)
            axis.set_xlim(-1, 1)
            axis.set_title(name, loc="left")
            axis.set_ylabel("latents")
            axis.spines[["top", "right"]].set_visible(False)
        axes[-1, 0].set_xlabel("signed correlation")
        figure.suptitle(f"{layer_name}: latents' correlation with perturbation intensity")
        figures["debug_correlations"] = figure

        # both heatmaps share one style: no spines, white cell gridlines, column labels above the cells
        style = {"font.family": "sans-serif", "font.size": 9, "axes.titleweight": "bold", "axes.titlepad": 14}
        grid_kwargs = {"which": "minor", "color": "white", "linewidth": 2}

        # top 5 latents per type by validation |r|; both splits show the same rows so test stays report-only
        top5 = {name: self.results["val_correlations"][name].abs().topk(5).indices.tolist() for name in row_names}
        found = list(dict.fromkeys(latent for name in row_names for latent in top5[name]))  # unique latents in type order
        with rc_context(style):
            figure = Figure(figsize=(2 * (0.9 * len(row_names) + 2), 0.35 * len(found) + 2.5), constrained_layout=True)
            axes = figure.subplots(1, 2, sharey=True)
            for axis, (key, split) in zip(axes, [("val_correlations", "validation"), ("test_correlations", "test")]):
                matrix = torch.stack([self.results[key][name] for name in row_names], dim=1)[found].numpy()  # (num_found, num_rows) on this split
                image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
                axis.set_title(split)
                axis.set_xticks(range(len(row_names)), row_names, rotation=90)
                axis.set_xticks(np.arange(len(row_names)) - 0.5, minor=True)
                axis.set_yticks(np.arange(len(found)) - 0.5, minor=True)
                axis.grid(**grid_kwargs)
                axis.tick_params(which="minor", length=0)
                axis.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
                axis.spines[:].set_visible(False)
                for i in range(len(found)):
                    for j in range(len(row_names)):
                        axis.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=8)
            axes[0].set_yticks(range(len(found)), [f"latent {latent}" for latent in found])
            figure.colorbar(image, ax=axes, label="signed correlation", shrink=0.6)
            figure.suptitle(f"{layer_name}: top 5 latents per type (picked on validation), correlations on validation and test")
            figures["found_latents"] = figure

        # strong latents were picked on validation in run(); rows are ordered by their validation count, so both splits share the same rows
        strong = self.results["strong_r"]
        picked = torch.tensor(self.results["strong_latents"], dtype=torch.long)  # latents picked on validation
        val_passing = torch.stack([self.results["val_correlations"][name] for name in row_names], dim=1).abs() >= strong  # (dict_size, num_rows) on validation
        latents = picked[val_passing[picked].sum(1).argsort(descending=True)]  # (num_latents,) rows
        with rc_context(style):
            figure = Figure(figsize=(2 * (0.6 * len(row_names) + 2), 0.35 * len(latents) + 2.5), constrained_layout=True)
            axes = figure.subplots(1, 4, sharey=True, gridspec_kw={"width_ratios": [1, len(row_names), 1, len(row_names)]})
            for (count_axis, axis), (key, split) in zip([axes[:2], axes[2:]], [("val_correlations", "validation"), ("test_correlations", "test")]):
                correlations = torch.stack([self.results[key][name] for name in row_names], dim=1)[latents]  # (num_latents, num_rows) on this split
                passing = correlations.abs() >= strong  # (num_latents, num_rows) on this split
                matrix = correlations.masked_fill(~passing, float("nan")).numpy()
                count_axis.set_xticks([0], ["count"])
                count_axis.set_xlim(-0.5, 0.5)
                count_axis.spines[:].set_visible(False)
                for i, count in enumerate(passing.sum(1).tolist()):
                    count_axis.text(0, i, str(count), ha="center", va="center", fontsize=9)
                axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
                axis.set_title(split)
                axis.set_xticks(range(len(row_names)), row_names, rotation=90)
                axis.set_xticks(np.arange(len(row_names)) - 0.5, minor=True)
                axis.set_yticks(np.arange(len(latents)) - 0.5, minor=True)
                axis.grid(**grid_kwargs)
                axis.tick_params(which="minor", length=0)
                axis.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
                axis.spines[:].set_visible(False)
                for i in range(len(latents)):
                    for j in range(len(row_names)):
                        if passing[i, j]:
                            axis.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=9)
            axes[0].set_yticks(range(len(latents)), [str(latent) for latent in latents.tolist()])
            figure.suptitle(f"{layer_name}: latents with |r| >= {strong} for at least one factor on validation\nblank cells are below {strong} in absolute value on that split")
            figures["strong_latents"] = figure

        debug = self.results["debug"]
        num_buckets = self._cfg["perturbations"]["coverage"]["buckets"]
        figure = Figure(figsize=(2.4 * num_buckets + 6, 2.6 * len(row_names)))
        axes = figure.subplots(len(row_names), num_buckets + 3, squeeze=False, gridspec_kw={"width_ratios": [1] * num_buckets + [0.3, 1, 1]})
        for row, name in zip(axes, row_names):
            entries = debug[name]
            for axis, entry in zip(row, entries):
                if entry is None:  # bucket left empty, so no tile
                    axis.axis("off")
                    continue
                axis.imshow(entry["tile"].permute(1, 2, 0).numpy())  # (H, W, 3)
                axis.set_title(f"{name} {entry['intensity']:.3f}", fontsize=9)
                axis.axis("off")
            row[-3].axis("off")
            # latents ranked by absolute validation correlation: index 0 is the top 1, index 9 the top 10
            top_latents = self.results["val_correlations"][name].abs().topk(10).indices.tolist()
            x = self.results["test_targets"][name].numpy()  # the measured intensity of each test tile
            for axis, latent, title in ((row[-2], top_latents[0], "top 1"), (row[-1], top_latents[-1], "top 10")):
                r = self.results["test_correlations"][name][latent].item()  # test correlation
                y = self.results["test_embeddings"][name][:, latent].numpy()
                axis.scatter(x, y, s=4, color="tab:blue", alpha=0.4)
                slope, intercept = np.polyfit(x, y, 1)  # least-squares line through the tiles
                axis.plot([x.min(), x.max()], [slope * x.min() + intercept, slope * x.max() + intercept], color="tab:orange")
                axis.text(0.03, 0.97, f"{title}: latent {latent}\nr {r:+.2f}", transform=axis.transAxes, va="top", fontsize=8)  # inside the axes so it cannot spill into neighbours
        figure.suptitle(f"{layer_name}: perturbed test tiles per intensity bucket, and scatters of the top 1 and top 10 latents per perturbation type")
        figures["debug_perturbations"] = figure
        return figures
