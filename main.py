import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from multiprocessing import freeze_support, get_context
import os
from pathlib import Path
import warnings

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

import numpy as np
import pandas as pd
import torch

from model import BGUSED
from utils import Event2012, Event2018, in_base_dir


warnings.filterwarnings("ignore")


BLOCK_COLUMNS = ["original_index", "tweet_id", "text", "event_id", "user_id", "created_at", "date"]


def build_dataset(args):
    if args.dataset == "Event2012":
        dataset = Event2012()
        args.language = "English"
    elif args.dataset == "Event2018":
        dataset = Event2018()
        args.language = "French"
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    return dataset


def worker(args):
    dataset = build_dataset(args)
    model = BGUSED(dataset=dataset, blocks=args.block_list, args=args)
    model.preprocess()
    return model.run()


def prepare_llm_cache(args):
    prep_args = copy.deepcopy(args)
    dataset = build_dataset(prep_args)
    model = BGUSED(dataset=dataset, blocks=prep_args.block_list, args=prep_args)
    model.preprocess()

    for block in prep_args.block_list:
        folder = str(in_base_dir(prep_args.dataset, block)) + os.sep
        ent_path = folder + "t2ent.pkl"
        if os.path.exists(ent_path):
            print(f"[LLM Cache] block={block}: reuse {ent_path}")
            continue
        print(f"[LLM Cache] block={block}: generating {ent_path}")
        df = pd.DataFrame(
            data=np.load(f"{folder}{block}.npy", allow_pickle=True),
            columns=BLOCK_COLUMNS,
        )
        model.read_ent(df, ent_path)


def summarize_combo_result(param_values, block_results):
    valid_results = [r for r in block_results if isinstance(r, dict)]
    if not valid_results:
        return {
            "param_values": dict(param_values),
            "block_num": 0,
            "nmi_mean": float("-inf"),
            "ami_mean": float("-inf"),
            "ari_mean": float("-inf"),
        }

    nmi_mean = sum(r["nmi_mean"] for r in valid_results) / len(valid_results)
    ami_mean = sum(r["ami_mean"] for r in valid_results) / len(valid_results)
    ari_mean = sum(r["ari_mean"] for r in valid_results) / len(valid_results)
    return {
        "param_values": dict(param_values),
        "block_num": len(valid_results),
        "nmi_mean": float(nmi_mean),
        "ami_mean": float(ami_mean),
        "ari_mean": float(ari_mean),
        "block_results": valid_results,
    }


def get_search_devices(args):
    devices = getattr(args, "search_devices", None)
    if devices:
        return devices
    return [args.device]


def print_tuning_progress(submitted, completed, total, done=False):
    width = 30
    ratio = completed / total if total else 1.0
    filled = int(round(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(
        f"\r[Tuning Progress] submitted={submitted}/{total} | completed={completed}/{total} | [{bar}] {ratio * 100:5.1f}%",
        end="",
        flush=True,
    )
    if done:
        print()


def get_per_block_best_results(tuning_results):
    per_block_best = {}
    for result in tuning_results:
        param_values = result["param_values"]
        for block_result in result.get("block_results", []):
            block_id = block_result.get("block", "?")
            current = per_block_best.setdefault(block_id, {"best_mean": None})

            mean_candidate = {"param_values": param_values, **block_result}
            if current["best_mean"] is None or (
                mean_candidate.get("nmi_mean", float("-inf")),
                mean_candidate.get("ami_mean", float("-inf")),
                mean_candidate.get("ari_mean", float("-inf")),
            ) > (
                current["best_mean"].get("nmi_mean", float("-inf")),
                current["best_mean"].get("ami_mean", float("-inf")),
                current["best_mean"].get("ari_mean", float("-inf")),
            ):
                current["best_mean"] = mean_candidate
    return per_block_best


def format_best_block_mean_result(block_id, best_mean):
    if not best_mean:
        return f"[Block {block_id}] Best mean: None"
    combo_str = ", ".join(f"{k}={v}" for k, v in best_mean["param_values"].items())
    return (
        f"[Block {block_id}] Best mean: {combo_str} with "
        f"NMI={best_mean.get('nmi_mean', 0.0):.4f}+/-{best_mean.get('nmi_std', 0.0):.4f}, "
        f"AMI={best_mean.get('ami_mean', 0.0):.4f}+/-{best_mean.get('ami_std', 0.0):.4f}, "
        f"ARI={best_mean.get('ari_mean', 0.0):.4f}+/-{best_mean.get('ari_std', 0.0):.4f}, "
        f"DataEvents={best_mean.get('data_event_num')}, "
        f"ModelEvents={best_mean.get('model_event_num_mean', 0.0):.2f}+/-{best_mean.get('model_event_num_std', 0.0):.2f}"
    )


def lookup_block_best(per_block_best, block_id):
    if block_id in per_block_best:
        return per_block_best[block_id]
    try:
        int_block_id = int(block_id)
    except (TypeError, ValueError):
        int_block_id = None
    if int_block_id in per_block_best:
        return per_block_best[int_block_id]
    str_block_id = str(block_id)
    return per_block_best.get(str_block_id, {})


def run_param_block(args, combo, block, device):
    run_args = copy.deepcopy(args)
    for param_name, value in combo.items():
        setattr(run_args, param_name, value)
    run_args.block_list = [block]
    run_args.device = device
    block_results = worker(run_args)
    block_result = next((r for r in block_results if isinstance(r, dict)), None)
    return dict(combo), block, block_result


def tune_params(args, search_space):
    search_keys = [k for k, v in search_space.items() if v]
    if not search_keys:
        return worker(args)

    print("[LLM Cache] preparing one extraction pass before parameter tuning")
    prepare_llm_cache(args)
    print("[LLM Cache] ready; starting parameter tuning")

    candidate_lists = [search_space[k] for k in search_keys]
    combos = [dict(zip(search_keys, values)) for values in product(*candidate_lists)]
    combo_order = {tuple(combo.items()): idx for idx, combo in enumerate(combos)}
    block_order = {block: idx for idx, block in enumerate(args.block_list)}
    search_devices = get_search_devices(args)
    base_tasks = [(combo, block) for combo in combos for block in args.block_list]
    tasks = [(combo, block, search_devices[i % len(search_devices)]) for i, (combo, block) in enumerate(base_tasks)]
    max_workers = max(1, int(getattr(args, "search_workers", 1)))
    use_cuda_search = any(getattr(device, "type", "") == "cuda" for device in search_devices)
    combo_block_results = {tuple(combo.items()): [] for combo in combos}
    submitted = 0
    completed = 0
    total_tasks = len(tasks)
    print_tuning_progress(submitted, completed, total_tasks)
    if max_workers == 1 or len(tasks) == 1:
        for combo, block, device in tasks:
            submitted += 1
            print_tuning_progress(submitted, completed, total_tasks)
            result_combo, _, block_result = run_param_block(args, combo, block, device)
            if block_result is not None:
                combo_block_results[tuple(result_combo.items())].append(block_result)
            completed += 1
            print_tuning_progress(submitted, completed, total_tasks, done=completed == total_tasks)
    else:
        workers = min(max_workers, len(tasks), len(search_devices) if use_cuda_search else max_workers)
        executor_kwargs = {"max_workers": workers}
        if use_cuda_search:
            executor_kwargs["mp_context"] = get_context("spawn")
        with ProcessPoolExecutor(**executor_kwargs) as executor:
            future_to_task = {}
            for combo, block, device in tasks:
                future = executor.submit(run_param_block, args, combo, block, device)
                future_to_task[future] = (combo, block)
                submitted += 1
                print_tuning_progress(submitted, completed, total_tasks)
            for future in as_completed(future_to_task):
                result_combo, _, block_result = future.result()
                if block_result is not None:
                    combo_block_results[tuple(result_combo.items())].append(block_result)
                completed += 1
                print_tuning_progress(submitted, completed, total_tasks, done=completed == total_tasks)

    tuning_results = []
    for combo in combos:
        block_results = sorted(combo_block_results[tuple(combo.items())], key=lambda r: block_order.get(r.get("block"), len(block_order)))
        tuning_results.append(summarize_combo_result(combo, block_results))

    tuning_results.sort(key=lambda r: combo_order[tuple(r["param_values"].items())])
    best_result = max(tuning_results, key=lambda x: (x["nmi_mean"], x["ami_mean"], x["ari_mean"]))
    tuned_names = ", ".join(search_keys)
    print(f"\n=========== {tuned_names.upper()} TUNING SUMMARY ===========")
    for result in tuning_results:
        combo_str = ", ".join(f"{k}={v}" for k, v in result["param_values"].items())
        print(
            f"{combo_str}: NMI={result['nmi_mean']:.4f}, AMI={result['ami_mean']:.4f}, ARI={result['ari_mean']:.4f}"
        )
    best_combo_str = ", ".join(f"{k}={v}" for k, v in best_result["param_values"].items())
    print(
        f"[Best combo] {best_combo_str} with "
        f"NMI={best_result['nmi_mean']:.4f}, "
        f"AMI={best_result['ami_mean']:.4f}, "
        f"ARI={best_result['ari_mean']:.4f}"
    )
    per_block_best = get_per_block_best_results(tuning_results)
    print("\n=========== PER-BLOCK BEST SUMMARY ===========")
    for block in args.block_list:
        block_best = lookup_block_best(per_block_best, block)
        print(format_best_block_mean_result(block, block_best.get("best_mean")))
    return tuning_results, best_result


if __name__ == "__main__":
    freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--num_seed", type=int, default=3)

    parser.add_argument("--dataset", type=str, default="Event2018")
    parser.add_argument("--block_list", nargs="+", type=int, default=[1])

    # parser.add_argument("--dataset", type=str, default="Event2012")
    # parser.add_argument("--block_list", nargs="+", type=int, default=list(range(1,22)))

    parser.add_argument("--_K", type=int, default=96)
    parser.add_argument("--pretrain_epochs", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=300)

    parser.add_argument("--h", type=int, default=128)
    parser.add_argument("--wrcs", type=int, default=10)
    parser.add_argument("--wreg", type=int, default=10)
    parser.add_argument("--attribute_feature", type=str, default="none", choices=["none", "tweet_mean", "name"])
    parser.add_argument("--importance_threshold",type=float,default=0.0)

    parser.add_argument("--extract_batch_size", type=int, default=20)
    parser.add_argument("--max_gleanings", type=int, default=3)

    # parser.add_argument("--h_values", nargs="*", type=int, default=[128,256,512])
    # parser.add_argument("--K_values", nargs="*", type=int, default=[64,96,128])
    # parser.add_argument("--importance_threshold_values",nargs="*",type=float,default=[0,50])
    # parser.add_argument("--wrcs_values", nargs="*", type=int, default=[1,10,100])
    # parser.add_argument("--wreg_values", nargs="*", type=int, default=[1,10,100])

    parser.add_argument("--h_values", nargs="*", type=int, default=[])
    parser.add_argument("--K_values", nargs="*", type=int, default=[])
    parser.add_argument("--importance_threshold_values",nargs="*",type=float,default=[])
    parser.add_argument("--wrcs_values", nargs="*", type=int, default=[])
    parser.add_argument("--wreg_values", nargs="*", type=int, default=[])

    parser.add_argument("--search_workers", type=int, default=8, help="Number of processes for parameter search.")

    args = parser.parse_args()
    args.device = torch.device("cuda:" + args.device if torch.cuda.is_available() else "cpu")
    args.search_devices = (
        [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available()
        else [args.device]
    )

    search_space = {
        "h": args.h_values,
        "_K": args.K_values,
        "importance_threshold": args.importance_threshold_values,
        "wrcs": args.wrcs_values,
        "wreg": args.wreg_values,
    }

    if not any(search_space.values()):
        worker(args)
    else:
        tune_params(args, search_space)
