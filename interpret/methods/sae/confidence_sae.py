# interpret/methods/sae/confidence_sae.py: discover SAE latents that have the potential to track model confidence.

import itertools
import math
import numpy as np
import random
import torch
from einops import rearrange
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.transforms import ScaledTranslation
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import gaussian_blur
from interpret.data import DeviceLoader
from interpret.methods.linear_probe import LinearProbe
from interpret.methods.sae.sae_utils import label_concepts, train_sae

BUCKET_TABLE_BATCHES = 100  # batches between bucket tables, printing every batch floods the log


class ConfidenceSAE:
    def __init__(self, activation_datasets, model, device, data_cfg, seed, method_cfg, linear_probe_cfg, batch_size, dataset_name, results_dir, wandb_dir):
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
        self._linear_probe_cfg = linear_probe_cfg
        self._dataset_name = dataset_name  # for the W&B run
        self._results_dir = Path(results_dir)  # this run's folder, where the SAE weights are saved
        self._wandb_dir = Path(wandb_dir)  # the W&B files go under /data, not the repo (see AGENTS.md)
        self.results = None  # set by run(), the results contract is in run_pipeline of interpret.py

    def run(self):
        layer_name = list(self._activation_datasets.keys())[self._cfg["layer"]]  # the kept layer, by index in forward order
        activation_dataset = self._activation_datasets[layer_name]

        # STEP 1: train the SAE on the training folds
        tiles = activation_dataset.get_block("activations", "cls")  # (N, C) on the device
        all_labels = activation_dataset.get_block("labels", to_device=False)  # {field: (N,)} on the CPU
        run_name = f"confidence_sae-{self._dataset_name}-{layer_name}"
        weights_path = self._results_dir / "confidence_sae_weights.pt"  # not sae_weights.pt, which full_image_sae writes here
        sae, train_indices, val_indices = train_sae(tiles, all_labels, self._cfg["train"], self._cfg["model"], self._seed, run_name, self._wandb_dir, weights_path)  # (N_train,), (n_val,) the training and validation tiles

        # STEP 2: collect perturbed validation tiles until every (type, intensity bucket) holds its target count or the try limit is reached
        coverage = self._cfg["perturbations"]["coverage"]
        num_buckets = round(coverage["cap"] / coverage["bucket_width"])  # buckets of bucket_width over [0, cap]
        bucket_target = round(coverage["fraction"] * len(val_indices) / num_buckets)  # tiles per bucket, the same for every type
        assert bucket_target > 0, f"bucket target is {bucket_target} tiles"
        
        strength_ranges = self._cfg["perturbations"]["strength_ranges"]  # {type name: [low, high]}

        kept_counts = [[0] * num_buckets for _ in self._cfg["perturbations"]["methods"]]  # kept tiles per (perturbation_type, bucket)
        kept_tiles, kept_perturbation_ids, kept_intensities = [], [], []  # one entry per kept tile, on the device until STEP 3
        loader = DeviceLoader(activation_dataset, self._device, val_indices, self._batch_size, shuffle=True)
        # the loader repeated forever (each pass is a new shuffle of the validation tiles)
        batches = itertools.chain.from_iterable(itertools.repeat(loader))
        tries = 0  # candidates drawn so far, across all passes
        for batch_index, batch in enumerate(batches):
            images = batch["image"]  # (B, 3, H, W) rgb tiles in [0, 1]
            tries += len(images)
            # random perturbation type and a strength drawn uniformly from that type's range
            perturbation_ids = torch.randint(len(self._cfg["perturbations"]["methods"]), (len(images),)).tolist()
            unit_strengths = torch.rand(len(images)).tolist()  # in [0, 1), mapped onto each type's range below

            for i, (perturbation_id, unit_strength) in enumerate(zip(perturbation_ids, unit_strengths)):
                name = self._cfg["perturbations"]["methods"][perturbation_id]
                low, high = strength_ranges[name]  # this type's range from the config
                strength = low + (high - low) * unit_strength  # unit draw mapped onto that range
                perturbed = self._perturb(batch, i, self._cfg["perturbations"]["methods"][perturbation_id], strength)  # (3, H, W) in (-inf, inf), no assumed scale as we may implement a diverse set of perturbations
                intensity = (perturbed - images[i]).abs().mean().item()  # in [0, inf): some perturbations may leave the perturbed tile outside [0, 1] which can drive the intensity above [0, 1] (not below because we take absolute values)
                bucket = self._get_bucket_index(intensity)
                if intensity < coverage["cap"] and kept_counts[perturbation_id][bucket] < bucket_target:  # discard if intensity is above the cap or when bucket full
                    kept_tiles.append(perturbed)  # (3, H, W) on the device
                    kept_perturbation_ids.append(perturbation_id)
                    kept_intensities.append(intensity)
                    kept_counts[perturbation_id][bucket] += 1

            if batch_index % BUCKET_TABLE_BATCHES == 0:
                print(f"tries {tries}", flush=True)
                print("".ljust(12) + "".join(f"bucket {i}".rjust(10) for i in range(num_buckets)), flush=True)
                for name, counts in zip(self._cfg["perturbations"]["methods"], kept_counts):
                    print(name.ljust(12) + "".join(f"{100 * count / bucket_target:.0f}%".rjust(10) for count in counts), flush=True)
                print()

            # stop once even the emptiest (type, bucket) has reached its target, or after max_tries candidates (an unreachable bucket never fills)
            emptiest = min(min(counts) for counts in kept_counts)
            if emptiest >= bucket_target or tries >= coverage["max_tries"]:
                break

        # the first kept tile of each (type, bucket), for the debug plot
        debug = [[None] * num_buckets for _ in self._cfg["perturbations"]["methods"]]
        for tile, perturbation_id, intensity in zip(kept_tiles, kept_perturbation_ids, kept_intensities):
            bucket = self._get_bucket_index(intensity)
            if debug[perturbation_id][bucket] is None:
                # perturbed range is unknown, so clamp to [0, 1]: strong perturbations visually saturate here
                # instead of byte() wrapping out-of-range values, which is the honest display of a very strong perturbation
                debug[perturbation_id][bucket] = {"tile": (tile.clamp(0, 1) * 255).byte().cpu(), "intensity": intensity}  # (3, H, W) uint8

        # STEP 3: forward pass over the kept tiles, in batches of extract.batch_size
        hook_storage = {}
        self._model.register_interpretability_hooks(hook_storage)
        kept_embeddings = []  # one (K, dict_size) CPU tensor per chunk, K = batch_size except the last chunk (the remainder)
        for start in range(0, len(kept_tiles), self._batch_size):
            perturbed_batch = torch.stack(kept_tiles[start:start + self._batch_size])  # (K, 3, H, W) the perturbed tiles
            normalized = (perturbed_batch - self._mean) / self._std  # (K, 3, H, W) the model input
            hook_storage.clear()  # the hooks hold this dict, so clear it in place
            with torch.inference_mode():
                self._model(normalized)
                cls = hook_storage[layer_name]["cls"]  # (K, 1, C) the CLS group of the kept layer
                assert cls.shape[1] == 1, f"'cls' has {cls.shape[1]} tokens at {layer_name}, expected 1"
                cls = cls.squeeze(1)  # (K, C)
                sae_codes = sae.encode(cls)  # (K, dict_size) on the device
                kept_embeddings.append(sae_codes.cpu())

        # STEP 4: for each group (each type and "all perturbations"), find the top_k latents most strongly correlated with intensity
        sae_embeddings = torch.cat(kept_embeddings)  # (N, dict_size) on the CPU, cat list of per-batch tensors into one tensor
        intensities = torch.tensor(kept_intensities)  # (N,)
        perturbation_ids = torch.tensor(kept_perturbation_ids)  # (N,)
        group_masks = {}  # group name maps to a (N,) boolean-mask over the kept tiles (was this tile perturbed with the selected perturbation)
        for i, name in enumerate(self._cfg["perturbations"]["methods"]):
            group_masks[name] = perturbation_ids == i
        group_masks["all perturbations"] = torch.ones(len(perturbation_ids), dtype=torch.bool)
        ranking, latent_correlations_by_type = {}, {}
        for group_name, in_group in group_masks.items():
            # slice out tile-embeddings and intesities that are in the current perturbation-group
            sae_embeddings_in_group = sae_embeddings[in_group]
            targets_in_group = intensities[in_group]  
            # label_concepts needs a (n, T) targets matrix, T = number of labels; we have one label, so add a dummy dimension of size 1
            targets_in_group = targets_in_group.unsqueeze(1)  # (n, 1)
            concepts = label_concepts(sae_embeddings_in_group, targets_in_group, ["intensity"])
            signed = concepts["correlations"][:, 0]  # label_concepts returns (dict_size, T) with T = 1 label in our context, so we index out the zero position
            top_latent_indices = signed.abs().topk(self._cfg["top_k"]).indices  # (top_k,) latents with the largest absolute correlation with intensity
            ranking[group_name] = {"latents": top_latent_indices.tolist(), "correlations": signed[top_latent_indices].tolist()}
            
            if group_name in self._cfg["perturbations"]["methods"]:  # do not store for "all perturbations" group
                latent_correlations_by_type[group_name] = signed  # (dict_size,)

        # STEP 5: partition the top latents into specific (in the top of exactly one perturbation type) and shared (in the top of two or more types)
        holders = {}  # latent to the perturbation types whose top latents include it
        for name in self._cfg["perturbations"]["methods"]:
            for latent in ranking[name]["latents"]:
                if latent not in holders:
                    holders[latent] = []
                holders[latent].append(name)
        # now that we know what perturbation type each latent is top for, categorize the latents into specific and shared
        specific = {}  # latent to its one perturbation type, in a list
        shared = {}  # latent to the two or more perturbation types, in a list
        for latent, names in holders.items():
            if len(names) == 1:
                specific[latent] = names
            else:
                shared[latent] = names

        # STEP 6: correlate every latent with a linear probe's entropy and correctness on the validation tiles
        target = self._cfg["probe_target"][self._dataset_name]
        probe_cfg = {**self._linear_probe_cfg, "targets": {self._dataset_name: [target]}}
        split = (train_indices.tolist(), val_indices.tolist())
        probe = LinearProbe({layer_name: activation_dataset}, self._device, self._seed, probe_cfg, self._dataset_name, split)
        probe.run()

        best_setting = probe.results[probe.VARIANTS_KEY][target][layer_name]["best_setting"]
        key = (target, layer_name, 0, best_setting)  # fold 0 is the only fold (the split is one run on all training tiles)
        probabilities = probe.val_probabilities[key]  # (n_val, K)
        entropy = torch.distributions.Categorical(probs=probabilities).entropy()  # (n_val,) high means unsure
        predictions = probe.val_predictions[key]  # (n_val,) predicted class in val_indices order
        correct = (predictions == all_labels[target][val_indices]).float()  # (n_val,) 1 if the predicted class is the label

        with torch.inference_mode():
            probe_embeddings = sae.encode(tiles[val_indices]).cpu()  # (n_val, dict_size)

        probe_names = ["entropy", "correct"]
        probe_values = torch.stack([entropy, correct], dim=1)  # (n_val, 2)
        concepts = label_concepts(probe_embeddings, probe_values, probe_names)
        for j, name in enumerate(probe_names):
            signed = concepts["correlations"][:, j]  # (dict_size,)
            top_latent_indices = signed.abs().topk(self._cfg["top_k"]).indices
            ranking[name] = {"latents": top_latent_indices.tolist(), "correlations": signed[top_latent_indices].tolist()}
            latent_correlations_by_type[name] = signed

        self.results = {"layer_name": layer_name, "ranking": ranking, "latent_correlations_by_type": latent_correlations_by_type, "specific": specific, "shared": shared, "debug": debug, "embeddings": sae_embeddings, "intensities": intensities, "perturbation_ids": perturbation_ids, "probe": {"entropy": entropy, "correct": correct, "embeddings": probe_embeddings}}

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

    # bucket i covers [i * width, (i + 1) * width), e.g. 0.12 sits in bucket_index 2 (when using width 0.05)
    def _get_bucket_index(self, intensity):
        return math.floor(intensity / self._cfg["perturbations"]["coverage"]["bucket_width"])
    
    # -------------------------------------------------------------------------------------------------
    # PLOTTING
    # -------------------------------------------------------------------------------------------------

    def plot(self):
        layer_name = self.results["layer_name"]
        ranking = self.results["ranking"]
        figures = {}

        # one row per type and per probe label: the histogram of every latent's signed correlation over a fixed [-1, 1] axis, the top latents as orange markers
        types = self._cfg["perturbations"]["methods"]
        by_type = self.results["latent_correlations_by_type"]
        figure = Figure(figsize=(8, 2.4 * len(by_type)), constrained_layout=True)
        axes = figure.subplots(len(by_type), 1, sharex=True, squeeze=False)
        for axis, name in zip(axes[:, 0], by_type):
            axis.hist(by_type[name].numpy(), bins=50, range=(-1, 1), color="tab:blue", alpha=0.6)  # (dict_size,)
            axis.axvline(0, color="black", linewidth=0.8)
            axis.set_xlim(-1, 1)
            axis.set_title(name, loc="left")
            axis.set_ylabel("latents")
            axis.spines[["top", "right"]].set_visible(False)
            top = ranking[name]["correlations"]
            axis.plot(top, [0] * len(top), "o", color="tab:orange", markersize=6, clip_on=False, label=f"top {len(top)} latents")
            axis.legend(frameon=False)
        axes[-1, 0].set_xlabel("signed correlation")
        figure.suptitle(f"{layer_name}: latents' correlation with perturbation intensity and probe labels")
        figures["debug_correlations"] = figure

        # the found latents: one row per type then per probe label, one column per latent (specific ones first), each cell its signed correlation with that row's target
        holders = {**self.results["specific"], **self.results["shared"]}  # latent to the types it is top for
        found = sorted(holders, key=lambda latent: len(holders[latent]))  # specific (one holder) before shared (several)
        row_names = list(by_type)  # the types, then the probe labels
        matrix = torch.stack([by_type[name][found] for name in row_names]).numpy()  # (num_rows, num_found)
        col_labels = [f"{latent}: {', '.join(holders[latent])}" for latent in found]
        figure = Figure(figsize=(0.6 * len(found) + 3, 0.9 * len(row_names) + 3), constrained_layout=True)
        axis = figure.subplots()
        axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        axis.set_yticks(range(len(row_names)), row_names)
        axis.set_xticks(range(len(found)), col_labels, rotation=90)
        for i in range(len(row_names)):
            for j in range(len(found)):
                axis.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        # green border on each cell where the latent is in that type's top-k: a column with several borders is shared
        for j, latent in enumerate(found):
            for name in holders[latent]:
                axis.add_patch(Rectangle((j - 0.5, types.index(name) - 0.5), 1, 1, fill=False, edgecolor="limegreen", linewidth=4))
        # integer count of green borders per column, placed below the rotated x tick labels (offset by their longest length in points)
        label_points = 0.55 * 10 * max(len(label) for label in col_labels) + 6
        below_labels = axis.get_xaxis_transform() + ScaledTranslation(0, -label_points / 72, figure.dpi_scale_trans)
        for j, latent in enumerate(found):
            axis.text(j, 0, str(len(holders[latent])), transform=below_labels, ha="center", va="top", fontsize=9)
        figure.suptitle(f"{layer_name}: found latents and their correlations per type and probe label")
        figures["found_latents"] = figure

        # rows are types then probe labels: probe labels have no tiles, so their bucket cells stay blank and they only get scatters, against the validation tiles' probe value
        debug = self.results["debug"]
        num_buckets = len(debug[0])
        intensities, perturbation_ids = self.results["intensities"], self.results["perturbation_ids"]
        figure = Figure(figsize=(2.4 * num_buckets + 6, 2.6 * len(by_type)))
        axes = figure.subplots(len(by_type), num_buckets + 3, squeeze=False, gridspec_kw={"width_ratios": [1] * num_buckets + [0.3, 1, 1]})
        for row, name in zip(axes, by_type):
            entries = debug[types.index(name)] if name in types else [None] * num_buckets
            for axis, entry in zip(row, entries):
                if entry is None:  # bucket left empty by the try limit, or a probe label
                    axis.axis("off")
                    continue
                axis.imshow(entry["tile"].permute(1, 2, 0).numpy())  # (H, W, 3)
                axis.set_title(f"{name} {entry['intensity']:.3f}", fontsize=9)
                axis.axis("off")
            row[-3].axis("off")
            # the ranking is sorted by absolute correlation, so index 0 is the top latent and index -1 the K-th
            if name in types:  # the kept perturbed tiles of this type
                mask = perturbation_ids == types.index(name)
                x, embeddings = intensities[mask].numpy(), self.results["embeddings"][mask]
            else:  # the validation tiles, against their probe value
                x, embeddings = self.results["probe"][name].numpy(), self.results["probe"]["embeddings"]
            for axis, rank, title in ((row[-2], 0, "top 1"), (row[-1], -1, f"top {self._cfg['top_k']}")):
                latent = ranking[name]["latents"][rank]
                r = ranking[name]["correlations"][rank]
                y = embeddings[:, latent].numpy()
                axis.scatter(x, y, s=4, color="tab:blue", alpha=0.4)
                slope, intercept = np.polyfit(x, y, 1)  # least-squares line through the tiles
                axis.plot([x.min(), x.max()], [slope * x.min() + intercept, slope * x.max() + intercept], color="tab:orange")
                axis.text(0.03, 0.97, f"{title}: latent {latent}\nr {r:+.2f}", transform=axis.transAxes, va="top", fontsize=8)  # inside the axes so it cannot spill into neighbours
        figure.suptitle(f"{layer_name}: perturbed validation tiles per intensity bucket, and scatters of the top and K-th latents per type and probe label")
        figures["debug_perturbations"] = figure
        return figures
