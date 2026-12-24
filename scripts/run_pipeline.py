"""End-to-end experiment pipeline runner with fast image caching and eval checkpoint resume."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import (
    compute_aurc,
    compute_calibration_metrics,
    compute_deferral_curve,
    fit_calibrator,
    fit_group_temperature_scalers,
)
from src.calibration.deferral import compute_uncertainty_scores
from src.config import load_config
from src.data import (
    ChestXrayDataset,
    build_eval_transform,
    build_train_transform,
    clean_and_deduplicate,
    download_kermany,
    download_nih,
    make_patient_splits,
    parse_kermany_metadata,
    parse_nih_metadata,
    subsample_balanced_patients,
)
from src.data.kaggle_loader import ensure_nih_images_present
from src.evaluation import (
    CorruptedChestXrayDataset,
    compute_classification_metrics,
    evaluate_subgroups,
    export_failure_taxonomy,
    friedman_across_methods,
    pairwise_wilcoxon_holm,
)
from src.models import (
    build_model,
    combine_ensemble_logits,
    predict_logits,
    predict_mc_dropout,
    train_model,
)
from src.reporting import generate_all_figures, generate_all_latex_tables
from src.xai import (
    AttributionExtractor,
    compute_bbox_pointing_and_iou,
    compute_border_attribution_share,
    compute_border_occlusion_delta,
    compute_central_lung_ratio,
    compute_deletion_insertion_auc,
    compute_heatmap_stability,
    compute_morf_lerf_gap,
    run_adebayo_cascading_randomization,
)


def _cache_resized_images(df: pd.DataFrame, cache_dir: Path, prefix: str, target_size: int = 256) -> pd.DataFrame:
    """Save lossless 256x256 RGB PNG copies on Drive so training/eval avoid slow 1024px PNG decoding."""
    if df.empty:
        return df
    cache_dir.mkdir(parents=True, exist_ok=True)
    updated_paths: List[str] = []
    out_df = df.copy()
    for _, row in tqdm(out_df.iterrows(), total=len(out_df), desc=f"Caching {prefix} ({target_size}px)", leave=False):
        stem = Path(str(row["image_id"])).stem
        dst = cache_dir / f"{prefix}_{stem}.png"
        if not dst.exists():
            with Image.open(row["image_path"]) as im:
                im.convert("RGB").resize((target_size, target_size), Image.Resampling.BILINEAR).save(dst, format="PNG")
        updated_paths.append(str(dst))
    out_df["image_path"] = updated_paths
    return out_df


def _remap_and_cache_existing(proc_dir: Path, cfg: Dict[str, Any]) -> bool:
    """Fast path if CSVs already exist: verify cached images or remap from kagglehub without re-cleaning."""
    req_csvs = ["nih_train.csv", "nih_val.csv", "nih_test.csv", "kermany_external.csv"]
    if not all((proc_dir / c).exists() for c in req_csvs):
        return False

    train_df = pd.read_csv(proc_dir / "nih_train.csv")
    if not train_df.empty and Path(str(train_df["image_path"].iloc[0])).exists():
        print("Processed CSVs & cached images already exist on Drive — skipping download/cleaning.")
        return True

    # CSVs exist (e.g., from an earlier Colab session) but point to wiped VM cache -> re-download & cache 256px
    raw_dir = Path(cfg["paths"]["raw_dir"])
    nih_dir = download_nih(raw_dir, cfg["data"]["nih_kaggle_dataset"])
    kermany_dir = download_kermany(raw_dir, cfg["data"]["kermany_kaggle_dataset"])

    nih_lookup = {p.name: str(p) for p in Path(nih_dir).rglob("*.png")}
    ker_lookup = {p.name: str(p) for p in Path(kermany_dir).rglob("*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"}}
    cache_dir = proc_dir / "images_256"

    for csv_name, lookup, pfx in [
        ("nih_train.csv", nih_lookup, "nih"),
        ("nih_val.csv", nih_lookup, "nih"),
        ("nih_test.csv", nih_lookup, "nih"),
        ("nih_other_findings.csv", nih_lookup, "nih_oth"),
        ("kermany_external.csv", ker_lookup, "ker"),
    ]:
        p = proc_dir / csv_name
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["image_path"] = df["image_id"].map(lambda x: lookup.get(str(x), ""))
        df = df[df["image_path"] != ""].reset_index(drop=True)
        df = _cache_resized_images(df, cache_dir, prefix=pfx)
        df.to_csv(p, index=False)

    print("Remapped existing splits and cached 256px PNGs to Drive.")
    return True


def stage_data(cfg: Dict[str, Any]) -> None:
    """Download, clean, deduplicate, cache 256px PNGs, and create strict patient-level splits."""
    raw_dir = Path(cfg["paths"]["raw_dir"])
    proc_dir = Path(cfg["paths"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    if _remap_and_cache_existing(proc_dir, cfg):
        return

    nih_dir = download_nih(raw_dir, cfg["data"]["nih_kaggle_dataset"])
    kermany_dir = download_kermany(raw_dir, cfg["data"]["kermany_kaggle_dataset"])

    include_other = bool(cfg["shift"].get("run_hard_negative_other_findings", False))
    nih_df, other_df = parse_nih_metadata(nih_dir, cfg["evaluation"]["age_bins"], include_other_findings=include_other)

    sampled_nih = subsample_balanced_patients(
        nih_df,
        max_positive_patients=cfg["data"]["nih_max_positive_patients"],
        negative_to_positive_ratio=cfg["data"]["nih_negative_to_positive_ratio"],
        seed=42,
    )
    required_files = set(sampled_nih["image_id"].tolist())
    if not other_df.empty:
        other_sample = other_df.head(min(1500, len(other_df)))
        required_files.update(other_sample["image_id"].tolist())

    ensure_nih_images_present(nih_dir, required_filenames=required_files, dataset_slug=cfg["data"]["nih_kaggle_dataset"])
    nih_df, other_df = parse_nih_metadata(nih_dir, cfg["evaluation"]["age_bins"], include_other_findings=include_other)
    sampled_nih = nih_df[nih_df["image_id"].isin(set(sampled_nih["image_id"]))].reset_index(drop=True)

    cleaned_nih, nih_audit = clean_and_deduplicate(sampled_nih, phash_threshold=cfg["data"]["dedup_phash_threshold"])
    ratios = cfg["data"]["split_ratios"]
    train_df, val_df, test_df, split_summary = make_patient_splits(
        cleaned_nih, train_ratio=ratios["train"], val_ratio=ratios["val"], test_ratio=ratios["test"], seed=42
    )

    kermany_df = parse_kermany_metadata(kermany_dir)
    if cfg["data"]["kermany_max_test_images"] and len(kermany_df) > cfg["data"]["kermany_max_test_images"]:
        kermany_df = kermany_df.sample(n=cfg["data"]["kermany_max_test_images"], random_state=42).reset_index(drop=True)
    cleaned_kermany, ker_audit = clean_and_deduplicate(kermany_df, phash_threshold=cfg["data"]["dedup_phash_threshold"])

    cache_dir = proc_dir / "images_256"
    train_df = _cache_resized_images(train_df, cache_dir, prefix="nih")
    val_df = _cache_resized_images(val_df, cache_dir, prefix="nih")
    test_df = _cache_resized_images(test_df, cache_dir, prefix="nih")
    cleaned_kermany = _cache_resized_images(cleaned_kermany, cache_dir, prefix="ker")

    train_df.to_csv(proc_dir / "nih_train.csv", index=False)
    val_df.to_csv(proc_dir / "nih_val.csv", index=False)
    test_df.to_csv(proc_dir / "nih_test.csv", index=False)
    cleaned_kermany.to_csv(proc_dir / "kermany_external.csv", index=False)
    if not other_df.empty:
        other_clean, _ = clean_and_deduplicate(other_df[other_df["image_path"] != ""].head(1500))
        other_clean = _cache_resized_images(other_clean, cache_dir, prefix="nih_oth")
        other_clean.to_csv(proc_dir / "nih_other_findings.csv", index=False)

    with open(proc_dir / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump({"nih_audit": nih_audit, "kermany_audit": ker_audit, "splits": split_summary}, f, indent=2)


def stage_train(cfg: Dict[str, Any], device: str) -> None:
    """Train configured architectures across configured seeds and preprocessing variants."""
    proc_dir = Path(cfg["paths"]["processed_dir"])
    train_df = pd.read_csv(proc_dir / "nih_train.csv")
    val_df = pd.read_csv(proc_dir / "nih_val.csv")

    img_size = cfg["data"]["image_size"]
    bs = cfg["training"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    for prep_variant in cfg["training"].get("preprocessing_variants", ["standard"]):
        use_clahe = prep_variant == "clahe"
        train_ds = ChestXrayDataset(train_df, transform=build_train_transform(img_size, use_clahe=use_clahe), return_meta=False)
        val_ds = ChestXrayDataset(val_df, transform=build_eval_transform(img_size, use_clahe=use_clahe), return_meta=False)

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

        for arch in cfg["models"]:
            for seed in cfg["seeds"]:
                train_model(
                    arch_name=arch,
                    seed=seed,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    train_labels=train_df["label"].to_numpy(),
                    checkpoints_dir=cfg["paths"]["checkpoints_dir"],
                    cfg=cfg,
                    prep_variant=prep_variant,
                    device=device,
                    resume=True,
                )


def _load_trained_model(arch: str, prep_variant: str, seed: int, ckpt_dir: str | Path, cfg: Dict[str, Any], device: str):
    ckpt_path = Path(ckpt_dir) / f"{arch}_{prep_variant}_seed{seed}_best.pt"
    model = build_model(arch, pretrained=False, dropout_rate=cfg["training"]["dropout_rate"]).to(device)
    payload = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


def stage_eval(cfg: Dict[str, Any], device: str) -> None:
    """Run calibration, deferral, XAI faithfulness/stability/shortcuts, subgroups, and shift with per-model resume."""
    proc_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    eval_cache_dir = out_dir / "eval_cache"
    eval_cache_dir.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_csv(proc_dir / "nih_val.csv")
    test_df = pd.read_csv(proc_dir / "nih_test.csv")
    ker_df = pd.read_csv(proc_dir / "kermany_external.csv") if (proc_dir / "kermany_external.csv").exists() else pd.DataFrame()
    other_df = pd.read_csv(proc_dir / "nih_other_findings.csv") if (proc_dir / "nih_other_findings.csv").exists() else pd.DataFrame()

    img_size = cfg["data"]["image_size"]
    bs = cfg["training"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    n_bins = cfg["evaluation"]["ece_bins"]
    xai_seeds = set(cfg["xai"].get("seeds", cfg["seeds"]))

    cls_cal_rows, bin_rows, defer_rows, sub_rows, shift_rows, xai_rows, adebayo_rows = [], [], [], [], [], [], []
    all_test_preds = []

    for prep_variant in cfg["training"].get("preprocessing_variants", ["standard"]):
        use_clahe = prep_variant == "clahe"
        eval_tf = build_eval_transform(img_size, use_clahe=use_clahe)
        val_loader = DataLoader(ChestXrayDataset(val_df, transform=eval_tf), batch_size=bs, shuffle=False, num_workers=nw)
        test_loader = DataLoader(ChestXrayDataset(test_df, transform=eval_tf), batch_size=bs, shuffle=False, num_workers=nw)

        for arch in cfg["models"]:
            seed_test_logits = []
            t_labels_ref = None

            for seed in cfg["seeds"]:
                cache_file = eval_cache_dir / f"{arch}_{prep_variant}_seed{seed}.pkl"
                if cache_file.exists():
                    print(f"[Eval] Resuming cached result: {arch} | {prep_variant} | seed={seed}")
                    with open(cache_file, "rb") as f:
                        bundle = pickle.load(f)
                    cls_cal_rows.extend(bundle["cls_cal_rows"])
                    bin_rows.extend(bundle["bin_rows"])
                    defer_rows.extend(bundle["defer_rows"])
                    sub_rows.extend(bundle["sub_rows"])
                    shift_rows.extend(bundle["shift_rows"])
                    xai_rows.extend(bundle["xai_rows"])
                    adebayo_rows.extend(bundle["adebayo_rows"])
                    all_test_preds.append(bundle["pred_frame"])
                    seed_test_logits.append(bundle["t_logits"])
                    t_labels_ref = bundle["t_labels"]
                    continue

                print(f"[Eval] Running evaluation: {arch} | {prep_variant} | seed={seed}")
                b_cls_cal, b_bin, b_defer, b_sub, b_shift, b_xai, b_adebayo = [], [], [], [], [], [], []

                model = _load_trained_model(arch, prep_variant, seed, cfg["paths"]["checkpoints_dir"], cfg, device)
                v_logits, v_labels, v_meta = predict_logits(model, val_loader, device=device)
                t_logits, t_labels, t_meta = predict_logits(model, test_loader, device=device)
                seed_test_logits.append(t_logits)
                t_labels_ref = t_labels

                ts_probs = None
                for cal_name in cfg["calibration"]["methods"]:
                    cal = fit_calibrator(cal_name, v_logits, v_labels)
                    probs = cal.predict_proba(t_logits)
                    if cal_name == "temperature_scaling":
                        ts_probs = probs
                    cls_m = compute_classification_metrics(probs, t_labels)
                    cal_m = compute_calibration_metrics(probs, t_labels, n_bins=n_bins)
                    b_cls_cal.append(
                        {"arch": arch, "prep_variant": prep_variant, "seed": seed, "cal_method": cal_name, **cls_m,
                         "ece": cal_m["ece"], "ace": cal_m["ace"], "mce": cal_m["mce"], "brier": cal_m["brier"], "nll": cal_m["nll"]}
                    )
                    for b in cal_m["bins"]:
                        b_bin.append({"arch": arch, "prep_variant": prep_variant, "seed": seed, "cal_method": cal_name, **b})

                probs_for_downstream = ts_probs if ts_probs is not None else (1.0 / (1.0 + np.exp(-t_logits)))

                if cfg["calibration"].get("run_group_calibration", False) and "sex" in v_meta.columns:
                    grp_scalers = fit_group_temperature_scalers(v_logits, v_labels, v_meta["sex"].to_numpy())
                    grp_probs = np.array([
                        grp_scalers.get(str(sx), grp_scalers["__global__"]).predict_proba(np.array([lg]))[0]
                        for sx, lg in zip(t_meta["sex"], t_logits)
                    ])
                    g_cal = compute_calibration_metrics(grp_probs, t_labels, n_bins=n_bins)
                    b_cls_cal.append(
                        {"arch": arch, "prep_variant": prep_variant, "seed": seed, "cal_method": "group_temp_scaling",
                         **compute_classification_metrics(grp_probs, t_labels),
                         "ece": g_cal["ece"], "ace": g_cal["ace"], "mce": g_cal["mce"], "brier": g_cal["brier"], "nll": g_cal["nll"]}
                    )

                for u_mode in (["confidence", "entropy"] if cfg["track"] == "journal" else ["confidence"]):
                    u_scores = compute_uncertainty_scores(probs_for_downstream, mode=u_mode)
                    d_df = compute_deferral_curve(probs_for_downstream, t_labels, cfg["evaluation"]["deferral_rates"], u_scores)
                    d_df["arch"] = arch
                    d_df["seed"] = seed
                    d_df["uncertainty_mode"] = u_mode
                    d_df["aurc"] = compute_aurc(d_df)
                    b_defer.append(d_df)

                if cfg["calibration"].get("run_mc_dropout", False):
                    mc_probs, mc_var, mc_labels = predict_mc_dropout(
                        model, test_loader, device=device, passes=cfg["calibration"].get("mc_dropout_passes", 20)
                    )
                    mc_df = compute_deferral_curve(mc_probs, mc_labels, cfg["evaluation"]["deferral_rates"], mc_var)
                    mc_df["arch"] = arch
                    mc_df["seed"] = seed
                    mc_df["uncertainty_mode"] = "mc_dropout_var"
                    mc_df["aurc"] = compute_aurc(mc_df)
                    b_defer.append(mc_df)

                pred_frame = t_meta.copy()
                pred_frame["label"] = t_labels
                pred_frame["prob_uncal"] = 1.0 / (1.0 + np.exp(-t_logits))
                pred_frame["prob_cal"] = probs_for_downstream
                pred_frame["arch"] = arch
                pred_frame["seed"] = seed
                pred_frame["prep_variant"] = prep_variant

                if prep_variant == "standard":
                    ts_cal = fit_calibrator("temperature_scaling", v_logits, v_labels)
                    b_shift.append(
                        {"arch": arch, "seed": seed, "shift_type": "in_domain_nih", "corruption_name": "none", "severity": 0,
                         **compute_classification_metrics(probs_for_downstream, t_labels),
                         "ece": compute_calibration_metrics(probs_for_downstream, t_labels, n_bins=n_bins)["ece"]}
                    )
                    if cfg["shift"].get("run_kermany_external", True) and not ker_df.empty:
                        ker_loader = DataLoader(ChestXrayDataset(ker_df, transform=eval_tf), batch_size=bs, shuffle=False, num_workers=nw)
                        k_lg, k_lbl, _ = predict_logits(model, ker_loader, device=device)
                        k_probs = ts_cal.predict_proba(k_lg)
                        b_shift.append(
                            {"arch": arch, "seed": seed, "shift_type": "external_kermany", "corruption_name": "none", "severity": 0,
                             **compute_classification_metrics(k_probs, k_lbl),
                             "ece": compute_calibration_metrics(k_probs, k_lbl, n_bins=n_bins)["ece"]}
                        )
                    if cfg["shift"].get("run_hard_negative_other_findings", False) and not other_df.empty:
                        oth_loader = DataLoader(ChestXrayDataset(other_df, transform=eval_tf), batch_size=bs, shuffle=False, num_workers=nw)
                        o_lg, o_lbl, _ = predict_logits(model, oth_loader, device=device)
                        o_probs = ts_cal.predict_proba(o_lg)
                        b_shift.append(
                            {"arch": arch, "seed": seed, "shift_type": "other_findings_hard_neg", "corruption_name": "none", "severity": 0,
                             **compute_classification_metrics(o_probs, o_lbl),
                             "ece": compute_calibration_metrics(o_probs, o_lbl, n_bins=n_bins)["ece"]}
                        )
                    for corr in cfg["shift"].get("corruptions", []):
                        for sev in corr["severities"]:
                            c_ds = CorruptedChestXrayDataset(test_df, corruption_name=corr["name"], severity=sev, image_size=img_size)
                            c_loader = DataLoader(c_ds, batch_size=bs, shuffle=False, num_workers=nw)
                            c_lg, c_lbl, _ = predict_logits(model, c_loader, device=device)
                            c_probs = ts_cal.predict_proba(c_lg)
                            b_shift.append(
                                {"arch": arch, "seed": seed, "shift_type": "corruption", "corruption_name": corr["name"], "severity": sev,
                                 **compute_classification_metrics(c_probs, c_lbl),
                                 "ece": compute_calibration_metrics(c_probs, c_lbl, n_bins=n_bins)["ece"]}
                            )

                    if seed in xai_seeds:
                        xai_subset_df = test_df.head(min(cfg["evaluation"]["xai_eval_samples"], len(test_df))).copy()
                        xai_ds = ChestXrayDataset(xai_subset_df, transform=eval_tf, return_meta=True)
                        extractor = AttributionExtractor(model, arch_name=arch, device=device, seed=seed)

                        for i in tqdm(range(len(xai_ds)), desc=f"[XAI] {arch} seed={seed}", leave=False):
                            img_t, lbl_t, meta = xai_ds[i]
                            border_occ = compute_border_occlusion_delta(
                                model, img_t, border_fraction=cfg["evaluation"]["border_fraction"], device=device
                            )
                            raw_bbox = xai_subset_df.iloc[i].get("bbox")
                            parsed_bbox = ast.literal_eval(raw_bbox) if isinstance(raw_bbox, str) and raw_bbox.startswith("[") else None

                            for method in cfg["xai"]["methods"]:
                                hmap = extractor.generate(img_t, method)
                                faith = compute_deletion_insertion_auc(
                                    model,
                                    img_t,
                                    hmap,
                                    steps=cfg["xai"]["deletion_steps"],
                                    baseline=cfg["xai"]["deletion_baseline"],
                                    device=device,
                                )
                                stab = compute_heatmap_stability(
                                    extractor,
                                    img_t,
                                    method,
                                    sigmas=cfg["xai"]["stability_sigmas"],
                                    trials=cfg["xai"]["stability_trials"],
                                    seed=seed + i,
                                )
                                b_share = compute_border_attribution_share(hmap, cfg["evaluation"]["border_fraction"])
                                lung_ratio = compute_central_lung_ratio(hmap)

                                row = {
                                    "arch": arch,
                                    "seed": seed,
                                    "image_id": meta["image_id"],
                                    "label": int(lbl_t.item()),
                                    "sex": meta["sex"],
                                    "age_group": meta["age_group"],
                                    "xai_method": method,
                                    **faith,
                                    **stab,
                                    "border_share": b_share,
                                    "central_lung_ratio": lung_ratio,
                                    **border_occ,
                                }
                                if cfg["track"] == "journal":
                                    row["morf_lerf_gap"] = compute_morf_lerf_gap(
                                        model, img_t, hmap, steps=cfg["xai"]["deletion_steps"], baseline=cfg["xai"]["deletion_baseline"], device=device
                                    )
                                if cfg["xai"].get("run_bbox_localization", False) and parsed_bbox is not None:
                                    row.update(compute_bbox_pointing_and_iou(hmap, parsed_bbox))
                                b_xai.append(row)

                        if cfg["xai"].get("run_adebayo_sanity", False) and seed == cfg["seeds"][0]:
                            sanity_imgs = [xai_ds[k][0] for k in range(min(25, len(xai_ds)))]
                            for method in [m for m in cfg["xai"]["methods"] if m != "random"]:
                                b_adebayo.extend(run_adebayo_cascading_randomization(model, arch, sanity_imgs, method, device=device))
                            del sanity_imgs

                        extractor.close()
                        del extractor, xai_ds, xai_subset_df

                    seed_xai_df = pd.DataFrame(b_xai) if b_xai else None
                    s_df = evaluate_subgroups(
                        pred_frame,
                        xai_df=seed_xai_df,
                        dimensions=cfg["subgroups"]["dimensions"],
                        intersectional=cfg["subgroups"]["intersectional"],
                        n_bins=n_bins,
                    )
                    s_df["arch"] = arch
                    s_df["seed"] = seed
                    b_sub.append(s_df)

                with open(cache_file, "wb") as f:
                    pickle.dump(
                        {
                            "cls_cal_rows": b_cls_cal,
                            "bin_rows": b_bin,
                            "defer_rows": b_defer,
                            "sub_rows": b_sub,
                            "shift_rows": b_shift,
                            "xai_rows": b_xai,
                            "adebayo_rows": b_adebayo,
                            "pred_frame": pred_frame,
                            "t_logits": t_logits,
                            "t_labels": t_labels,
                        },
                        f,
                    )

                cls_cal_rows.extend(b_cls_cal)
                bin_rows.extend(b_bin)
                defer_rows.extend(b_defer)
                sub_rows.extend(b_sub)
                shift_rows.extend(b_shift)
                xai_rows.extend(b_xai)
                adebayo_rows.extend(b_adebayo)
                all_test_preds.append(pred_frame)

                del model, v_logits, v_labels, v_meta, t_meta
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if cfg["calibration"].get("run_deep_ensemble", False) and len(seed_test_logits) > 1 and prep_variant == "standard":
                ens_probs, ens_var = combine_ensemble_logits(seed_test_logits)
                ens_cal = compute_calibration_metrics(ens_probs, t_labels_ref, n_bins=n_bins)
                ens_cls = compute_classification_metrics(ens_probs, t_labels_ref)
                cls_cal_rows.append(
                    {"arch": arch, "prep_variant": prep_variant, "seed": "ensemble", "cal_method": "deep_ensemble", **ens_cls,
                     "ece": ens_cal["ece"], "ace": ens_cal["ace"], "mce": ens_cal["mce"], "brier": ens_cal["brier"], "nll": ens_cal["nll"]}
                )
                ens_def = compute_deferral_curve(ens_probs, t_labels_ref, cfg["evaluation"]["deferral_rates"], ens_var)
                ens_def["arch"] = arch
                ens_def["seed"] = "ensemble"
                ens_def["uncertainty_mode"] = "deep_ensemble_var"
                ens_def["aurc"] = compute_aurc(ens_def)
                defer_rows.append(ens_def)

    cls_cal_df = pd.DataFrame(cls_cal_rows)
    cls_cal_df.to_csv(out_dir / "classification_calibration_summary.csv", index=False)
    cls_cal_df.to_csv(out_dir / "calibration_metrics.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(out_dir / "calibration_bins.csv", index=False)
    if defer_rows:
        pd.concat(defer_rows, ignore_index=True).to_csv(out_dir / "deferral_curves.csv", index=False)
    if sub_rows:
        pd.concat(sub_rows, ignore_index=True).to_csv(out_dir / "subgroup_metrics.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(out_dir / "shift_metrics.csv", index=False)
    xai_df = pd.DataFrame(xai_rows)
    xai_df.to_csv(out_dir / "xai_metrics.csv", index=False)
    if adebayo_rows:
        pd.DataFrame(adebayo_rows).to_csv(out_dir / "adebayo_sanity.csv", index=False)

    if not xai_df.empty:
        corr_mode = cfg["stats"].get("correction_method", "holm") if cfg["stats"].get("multiple_testing_correction") else None
        friedman_res = friedman_across_methods(xai_df, method_col="xai_method", value_col="deletion_auc", subject_col="image_id")
        wilcoxon_df = pairwise_wilcoxon_holm(
            xai_df, method_col="xai_method", value_col="deletion_auc", subject_col="image_id", correction=corr_mode or ""
        )
        wilcoxon_df.to_csv(out_dir / "xai_wilcoxon_tests.csv", index=False)
        with open(out_dir / "xai_friedman_test.json", "w", encoding="utf-8") as f:
            json.dump(friedman_res, f, indent=2)

    if all_test_preds:
        preds_all = pd.concat(all_test_preds, ignore_index=True)
        preds_all.to_csv(out_dir / "test_predictions.csv", index=False)
        export_failure_taxonomy(preds_all, xai_df, out_dir / "failure_taxonomy.csv")


def stage_report(cfg: Dict[str, Any]) -> None:
    """Generate publication figures and LaTeX tables from saved CSVs."""
    generate_all_figures(cfg["paths"]["output_dir"], cfg["paths"]["figures_dir"])
    generate_all_latex_tables(cfg["paths"]["output_dir"], cfg["paths"]["tables_dir"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Trustworthy Chest X-Ray AI Pipeline")
    parser.add_argument("--track", choices=["conference", "journal"], default="journal")
    parser.add_argument("--stage", choices=["data", "train", "eval", "report", "all"], default="all")
    parser.add_argument("--root-dir", default=str(PROJECT_ROOT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(track=args.track, root_dir=args.root_dir)
    if args.stage in {"data", "all"}:
        stage_data(cfg)
    if args.stage in {"train", "all"}:
        stage_train(cfg, device=args.device)
    if args.stage in {"eval", "all"}:
        stage_eval(cfg, device=args.device)
    if args.stage in {"report", "all"}:
        stage_report(cfg)


if __name__ == "__main__":
    main()
