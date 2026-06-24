#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pull TCGA WSI files for SlideBench-VQA-TCGA from a remote server.

Input CSV columns expected:
  Slide: SlideBench slide id, e.g. TCGA-2F-A9KO-01Z-00-DX1
  Tumor: TCGA cancer code, e.g. BLCA

Remote storage expected:
  <remote_base>/TCGA-BLCA/WSI/TCGA-2F-A9KO-01Z-00-DX1.<UUID>.svs
  or any path under <remote_base> that matches */WSI/*.svs

Local output default:
  <out_base>/TCGA-BLCA/WSI/TCGA-2F-A9KO-01Z-00-DX1.svs

Example:
  python pull_slidebench_vqa_tcga_wsi.py \
    --csv '/path/to/SlideBench-VQA-TCGA(1).csv' \
    --remote yuhaowang@REMOTE_IP \
    --remote-base /mnt/data/yuhaowang/data/pathology/TCGA \
    --out-base /mnt/data/yuhaowang/data/pathology/SlideBench_VQA_TCGA_WSI \
    --jobs 1

Password issue:
  This version enables SSH connection multiplexing by default. If you use password login,
  the script asks password only once at startup; all subsequent rsync jobs reuse it.
  For fully passwordless runs, configure SSH key login or pass --ssh-key ~/.ssh/id_rsa.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

# SlideBench CSV uses TCGT in some versions, while TCGA official acronym/folder is TGCT.
TUMOR_FOLDER_FIX = {
    "TCGT": "TGCT",
}


@dataclass
class RemoteFile:
    size: int
    path: str
    basename: str


@dataclass
class PullItem:
    slide: str
    tumor: str
    tumor_folder: str
    remote_path: str
    remote_size: int
    local_path: str
    status: str = "planned"
    reason: str = ""


def run_cmd(cmd: List[str], *, check: bool = True, text: bool = True) -> subprocess.CompletedProcess:
    print("[CMD] " + " ".join(shlex.quote(x) for x in cmd), flush=True)
    return subprocess.run(cmd, check=check, text=text, capture_output=True)


# --------------------------
# SSH multiplexing utilities
# --------------------------
# 目的：原脚本每下载一个文件都会新建一次 rsync/ssh 连接，因此密码会被反复询问。
# 这里使用 OpenSSH ControlMaster/ControlPath/ControlPersist 复用同一条 SSH 连接：
#   1) 脚本开始时只建立一次 master 连接；
#   2) 后续 manifest 扫描和所有 rsync 下载都复用这个连接；
#   3) 如果你配置了 SSH key，则整个流程一次密码都不用输。


def _control_path_parent(control_path: str) -> Path:
    """Return parent directory for an OpenSSH ControlPath pattern."""
    expanded = os.path.expanduser(control_path)
    return Path(expanded).parent


def build_ssh_options(args, *, control_master: str = "auto") -> List[str]:
    opts: List[str] = []

    if args.ssh_key:
        opts += ["-i", os.path.expanduser(args.ssh_key)]
    if args.ssh_port and args.ssh_port > 0:
        opts += ["-p", str(args.ssh_port)]

    # Keep long transfers more stable.
    opts += [
        "-o", "ServerAliveInterval=60",
        "-o", "ServerAliveCountMax=10",
    ]

    if not args.no_ssh_mux:
        opts += [
            "-o", f"ControlMaster={control_master}",
            "-o", f"ControlPath={os.path.expanduser(args.ssh_control_path)}",
            "-o", f"ControlPersist={args.ssh_control_persist}",
        ]
    return opts


def build_ssh_cmd(args, *, control_master: str = "auto") -> List[str]:
    return ["ssh"] + build_ssh_options(args, control_master=control_master)


def build_rsync_ssh_shell(args) -> str:
    """rsync -e expects one shell-like string, not a list."""
    return " ".join(shlex.quote(x) for x in build_ssh_cmd(args, control_master="auto"))


def ensure_ssh_master(args) -> None:
    """
    Start one persistent SSH master connection before running many rsync commands.
    With password login: asks password once per script run, not once per file.
    With SSH key login: asks no password.
    """
    if args.no_ssh_mux:
        return

    _control_path_parent(args.ssh_control_path).mkdir(parents=True, exist_ok=True)

    # If a master connection already exists, reuse it.
    check_cmd = build_ssh_cmd(args, control_master="auto") + ["-O", "check", args.remote]
    check = subprocess.run(check_cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if check.returncode == 0:
        print("[INFO] SSH master连接已存在，将复用该连接。", flush=True)
        return

    print("[INFO] 正在建立SSH master连接。若未配置SSH key，这里只需要输入一次密码。", flush=True)
    start_cmd = build_ssh_cmd(args, control_master="yes") + ["-MNf", args.remote]
    print("[CMD] " + " ".join(shlex.quote(x) for x in start_cmd), flush=True)
    subprocess.run(start_cmd, check=True)
    print("[INFO] SSH master连接建立完成；后续每个rsync不会再重复询问密码。", flush=True)


def close_ssh_master(args) -> None:
    if args.no_ssh_mux:
        return
    cmd = build_ssh_cmd(args, control_master="auto") + ["-O", "exit", args.remote]
    subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def read_slidebench_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"Slide", "Tumor"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV缺少必要列: {missing}. 当前列为: {list(df.columns)}")
    df = df[["Slide", "Tumor"]].dropna().copy()
    df["Slide"] = df["Slide"].astype(str).str.strip()
    df["Tumor"] = df["Tumor"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates().sort_values(["Tumor", "Slide"]).reset_index(drop=True)
    return df


def build_or_load_manifest(args) -> List[RemoteFile]:
    manifest_path = Path(args.manifest)
    if manifest_path.exists() and not args.refresh_manifest:
        print(f"[INFO] 使用已有manifest: {manifest_path}", flush=True)
        return load_manifest(manifest_path)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    remote_base_q = shlex.quote(args.remote_base.rstrip("/"))
    # GNU find on Linux. It returns size and full path separated by tab.
    remote_find = f"find {remote_base_q} -path '*/WSI/*.svs' -type f -printf '%s\\t%p\\n'"
    print("[INFO] 正在远端扫描SVS文件，生成manifest...", flush=True)
    cp = run_cmd(build_ssh_cmd(args, control_master="auto") + [args.remote, remote_find], check=True)
    manifest_path.write_text(cp.stdout, encoding="utf-8")
    print(f"[INFO] manifest已保存: {manifest_path}", flush=True)
    return parse_manifest_text(cp.stdout)


def parse_manifest_text(text: str) -> List[RemoteFile]:
    files: List[RemoteFile] = []
    bad = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            size_str, path = line.split("\t", 1)
            size = int(size_str)
        except Exception:
            bad += 1
            continue
        if path.lower().endswith(".svs"):
            files.append(RemoteFile(size=size, path=path, basename=os.path.basename(path)))
    print(f"[INFO] manifest解析完成: {len(files)} 个svs文件; 异常行 {bad} 条", flush=True)
    return files


def load_manifest(path: Path) -> List[RemoteFile]:
    return parse_manifest_text(path.read_text(encoding="utf-8", errors="ignore"))


def slide_matches_basename(slide: str, basename: str) -> bool:
    """
    Match examples:
      slide = TCGA-2F-A9KO-01Z-00-DX1
      basename = TCGA-2F-A9KO-01Z-00-DX1.195576CF-B739-4BD9-B15B-4A70AE287D3E.svs
      basename = TCGA-2F-A9KO-01Z-00-DX1.svs
    """
    b = basename
    if not b.lower().endswith(".svs"):
        return False
    stem = b[:-4]
    return stem == slide or stem.startswith(slide + ".") or stem.startswith(slide + "_")


def choose_best_candidate(candidates: List[RemoteFile], tumor_folder: str) -> RemoteFile:
    wanted = f"/TCGA-{tumor_folder}/WSI/"

    def score(rf: RemoteFile) -> Tuple[int, int, int]:
        p = rf.path
        b = rf.basename
        # Higher is better.
        s_tumor = 1 if wanted in p else 0
        s_not_merge = 0 if "/TCGA-merge" in p else 1
        s_exact = 1 if b.endswith(".svs") and b[:-4].count(".") == 0 else 0
        return (s_tumor, s_not_merge, s_exact)

    return sorted(candidates, key=score, reverse=True)[0]


def build_plan(df: pd.DataFrame, remote_files: List[RemoteFile], args) -> Tuple[List[PullItem], List[Dict[str, str]]]:
    # Index by first 23 chars because SlideBench slide ids are 23 chars.
    # This avoids O(N_slide * N_remote) when manifest is large.
    by_prefix: Dict[str, List[RemoteFile]] = {}
    for rf in remote_files:
        by_prefix.setdefault(rf.basename[:23], []).append(rf)

    planned: List[PullItem] = []
    missing: List[Dict[str, str]] = []

    for _, row in df.iterrows():
        slide = row["Slide"]
        tumor = row["Tumor"]
        tumor_folder = TUMOR_FOLDER_FIX.get(tumor, tumor)
        candidates = [rf for rf in by_prefix.get(slide, []) if slide_matches_basename(slide, rf.basename)]
        if args.strict_tumor:
            wanted = f"/TCGA-{tumor_folder}/WSI/"
            candidates = [rf for rf in candidates if wanted in rf.path]

        if not candidates:
            missing.append({
                "Slide": slide,
                "Tumor": tumor,
                "Tumor_folder": f"TCGA-{tumor_folder}",
                "reason": "manifest中没有找到以该Slide为前缀的.svs；可检查远端是否未下载该癌种/是否文件夹名不同",
            })
            continue

        best = choose_best_candidate(candidates, tumor_folder)
        if args.flat:
            local_path = str(Path(args.out_base) / f"{slide}.svs")
        else:
            local_path = str(Path(args.out_base) / f"TCGA-{tumor_folder}" / "WSI" / f"{slide}.svs")

        planned.append(PullItem(
            slide=slide,
            tumor=tumor,
            tumor_folder=f"TCGA-{tumor_folder}",
            remote_path=best.path,
            remote_size=best.size,
            local_path=local_path,
        ))
    return planned, missing


def write_csv(path: Path, rows: Iterable[dict], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        if rows:
            fieldnames = list(rows[0].keys())
        else:
            fieldnames = []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def quote_remote_path_for_rsync(path: str) -> str:
    # rsync uses a remote shell; quote the remote path so spaces/special chars are safe.
    return shlex.quote(path)


def pull_one(item: PullItem, args) -> PullItem:
    local_path = Path(item.local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    if local_path.exists() and local_path.stat().st_size == item.remote_size and not args.overwrite:
        item.status = "skipped"
        item.reason = "local_exists_size_matched"
        return item

    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    remote_spec = f"{args.remote}:{quote_remote_path_for_rsync(item.remote_path)}"

    cmd = [
        "rsync",
        "-avP",
        "--partial",
        "--append-verify",
        "-e",
        build_rsync_ssh_shell(args),
    ]
    if args.bwlimit and args.bwlimit > 0:
        cmd += [f"--bwlimit={args.bwlimit}"]
    cmd += [remote_spec, str(tmp_path)]

    try:
        cp = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if cp.returncode != 0:
            item.status = "failed"
            item.reason = f"rsync_returncode={cp.returncode}; tail={cp.stdout[-500:].replace(chr(10), ' | ')}"
            return item
        if not tmp_path.exists():
            item.status = "failed"
            item.reason = "rsync_finished_but_tmp_missing"
            return item
        local_size = tmp_path.stat().st_size
        if local_size != item.remote_size:
            item.status = "failed"
            item.reason = f"size_mismatch remote={item.remote_size} local={local_size}"
            return item
        if local_path.exists() and args.overwrite:
            local_path.unlink()
        tmp_path.replace(local_path)
        item.status = "done"
        item.reason = "ok"
        return item
    except Exception as e:
        item.status = "failed"
        item.reason = repr(e)
        return item


def main():
    parser = argparse.ArgumentParser(description="Pull SlideBench-VQA TCGA WSI files from remote server by prefix matching and rename locally.")
    parser.add_argument("--csv", required=True, help="SlideBench-VQA-TCGA csv path")
    parser.add_argument("--remote", required=True, help="SSH remote, e.g. yuhaowang@10.0.0.1 or an SSH config alias")
    parser.add_argument("--ssh-key", default="", help="optional SSH private key path, e.g. ~/.ssh/id_rsa; recommended for fully passwordless login")
    parser.add_argument("--ssh-port", type=int, default=0, help="optional SSH port; 0 means default port 22 or SSH config")
    parser.add_argument("--no-ssh-mux", action="store_true", help="disable SSH ControlMaster multiplexing; not recommended when using password login")
    parser.add_argument("--ssh-control-path", default="~/.ssh/cm-%C", help="OpenSSH ControlPath for connection reuse; default uses hashed %%C to avoid path length issues")
    parser.add_argument("--ssh-control-persist", default="12h", help="how long the master SSH connection persists, e.g. 2h, 12h, 1d")
    parser.add_argument("--close-ssh-master", action="store_true", help="close the SSH master connection when this script finishes")
    parser.add_argument("--remote-base", default="/mnt/data/yuhaowang/data/pathology/TCGA", help="remote TCGA root containing TCGA-*/WSI")
    parser.add_argument("--out-base", required=True, help="local output root")
    parser.add_argument("--manifest", default="remote_tcga_svs_manifest.tsv", help="local manifest cache path")
    parser.add_argument("--refresh-manifest", action="store_true", help="force re-scan remote instead of using cached manifest")
    parser.add_argument("--strict-tumor", action="store_true", help="only accept files under matching TCGA-<Tumor>/WSI folder; default also allows fallback match in TCGA-merge*/WSI")
    parser.add_argument("--flat", action="store_true", help="put all svs into out-base directly instead of out-base/TCGA-XXX/WSI")
    parser.add_argument("--dry-run", action="store_true", help="only build plan and missing csv, do not download")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing local files")
    parser.add_argument("--jobs", type=int, default=1, help="parallel rsync jobs; recommended 1-2 for multi-GB WSI")
    parser.add_argument("--limit", type=int, default=0, help="download only first N planned files for testing")
    parser.add_argument("--bwlimit", type=int, default=0, help="rsync bandwidth limit in KB/s; 0 means unlimited")
    parser.add_argument("--plan-csv", default="pull_plan.csv", help="output plan csv")
    parser.add_argument("--missing-csv", default="missing_slides.csv", help="output missing csv")
    parser.add_argument("--log-csv", default="download_log.csv", help="output download log csv")
    args = parser.parse_args()

    t0 = time.time()
    df = read_slidebench_csv(args.csv)
    print(f"[INFO] CSV unique slides: {len(df)}", flush=True)
    print("[INFO] Tumor counts:")
    print(df["Tumor"].value_counts().sort_index().to_string(), flush=True)

    manifest_path = Path(args.manifest)
    need_remote_scan = args.refresh_manifest or (not manifest_path.exists())
    need_download = not args.dry_run
    if need_remote_scan or need_download:
        ensure_ssh_master(args)

    remote_files = build_or_load_manifest(args)
    planned, missing = build_plan(df, remote_files, args)

    plan_path = Path(args.plan_csv)
    missing_path = Path(args.missing_csv)
    write_csv(plan_path, [asdict(x) for x in planned])
    write_csv(missing_path, missing, fieldnames=["Slide", "Tumor", "Tumor_folder", "reason"])
    print(f"[INFO] matched/planned: {len(planned)}; missing: {len(missing)}", flush=True)
    print(f"[INFO] plan saved: {plan_path.resolve()}", flush=True)
    print(f"[INFO] missing saved: {missing_path.resolve()}", flush=True)

    if args.dry_run:
        print("[DRY-RUN] 不下载。请检查pull_plan.csv和missing_slides.csv。", flush=True)
        return

    if args.limit and args.limit > 0:
        planned = planned[:args.limit]
        print(f"[INFO] limit enabled: downloading first {len(planned)} files", flush=True)

    results: List[PullItem] = []
    print(f"[INFO] 开始下载: {len(planned)} files; jobs={args.jobs}", flush=True)
    if args.jobs <= 1:
        for i, item in enumerate(planned, 1):
            print(f"\n[{i}/{len(planned)}] {item.slide} -> {item.local_path}", flush=True)
            res = pull_one(item, args)
            print(f"[RESULT] {res.status}: {res.slide}; {res.reason}", flush=True)
            results.append(res)
            write_csv(Path(args.log_csv), [asdict(x) for x in results])
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(pull_one, item, args): item for item in planned}
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                print(f"[{i}/{len(planned)}] {res.status}: {res.slide}; {res.reason}", flush=True)
                results.append(res)
                write_csv(Path(args.log_csv), [asdict(x) for x in results])

    status_counts: Dict[str, int] = {}
    for r in results:
        status_counts[r.status] = status_counts.get(r.status, 0) + 1
    print(f"[DONE] status_counts={status_counts}; elapsed={(time.time()-t0)/60:.1f} min", flush=True)
    print(f"[DONE] log saved: {Path(args.log_csv).resolve()}", flush=True)

    if args.close_ssh_master:
        close_ssh_master(args)
        print("[INFO] SSH master连接已关闭。", flush=True)


if __name__ == "__main__":
    main()




# python pull_slidebench_vqa_tcga_wsi.py \
#   --csv ./SlideBench-VQA-TCGA.csv \
#   --remote yuhaowang@172.16.120.21 \
#   --remote-base /mnt/data/yuhaowang/data/pathology/TCGA \
#   --out-base /data/yuhaowang/WSILLM/Slidebench-TCGA \
#   --dry-run \
#   --refresh-manifest
#
# 正式下载：默认启用 SSH 连接复用，只会在脚本启动时输入一次密码，而不是每个文件一次：
# python pull_slidebench_vqa_tcga_wsi_nomultipass.py \
#   --csv ./SlideBench-VQA-TCGA.csv \
#   --remote yuhaowang@172.16.120.21 \
#   --remote-base /mnt/data/yuhaowang/data/pathology/TCGA \
#   --out-base /data/yuhaowang/WSILLM/Slidebench-TCGA \
#   --jobs 1 \
#   --ssh-control-persist 12h
#
# 如果已经配置SSH key，可加：--ssh-key ~/.ssh/id_rsa