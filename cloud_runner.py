"""
Headless Cloud Runner for the BTCC AI Trading Agent System.
Uses DashboardController so remote cloud runs produce the exact same Unified Trade Plans,
Confidence %, Price Ladder & Time Estimations, and natural-language Telegram chat responses.

Zero-Pages-Build Architecture:
  Live runtime state (`state.json`, `state/portfolio_state.json`, `state/cloud_alert_cache.json`)
  is synced exclusively to a dedicated orphan branch (`live-state`), NEVER pushing to `main`.
  Because GitHub Pages builds only from `main`, live phone dashboard updates occur via
  `raw.githubusercontent.com/.../live-state/state.json` with ZERO GitHub Pages builds!
"""

from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

LIVE_STATE_BRANCH = "live-state"
LIVE_STATE_WORKTREE = Path("/tmp/btcc_live_state_wt")


def _remote_branch_exists(repo_root: Path, branch: str = LIVE_STATE_BRANCH) -> bool:
    res = subprocess.run(
        ["git", "rev-parse", "--verify", f"origin/{branch}"],
        cwd=str(repo_root),
        check=False,
        capture_output=True,
        timeout=5,
    )
    return res.returncode == 0


def hydrate_from_live_state(repo_root: Path | None = None) -> bool:
    """
    Fetch `origin/live-state` and hydrate local `state/portfolio_state.json` and
    `state/cloud_alert_cache.json` before starting DashboardController.
    Falls back cleanly to `main`'s files if `origin/live-state` does not exist yet.
    """
    root = repo_root or Path(__file__).resolve().parent
    if not (root / ".git").exists():
        return False
    try:
        subprocess.run(
            ["git", "fetch", "origin", LIVE_STATE_BRANCH, "--depth=1", "--quiet"],
            cwd=str(root),
            check=False,
            capture_output=True,
            timeout=12,
        )
        if not _remote_branch_exists(root, LIVE_STATE_BRANCH):
            return False

        state_dir = root / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        hydrated = False

        # 1. Hydrate portfolio_state.json if remote is newer or equal
        r_port = subprocess.run(
            ["git", "show", f"origin/{LIVE_STATE_BRANCH}:state/portfolio_state.json"],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
            timeout=6,
        )
        if r_port.returncode == 0 and r_port.stdout.strip():
            rem_port = json.loads(r_port.stdout)
            loc_file = state_dir / "portfolio_state.json"
            loc_ver = 0.0
            if loc_file.exists():
                try:
                    loc_ver = float(json.loads(loc_file.read_text()).get("positions_version_ts", 0.0))
                except Exception:
                    loc_ver = 0.0
            rem_ver = float(rem_port.get("positions_version_ts", 0.0))
            if (not loc_file.exists()) or rem_ver >= loc_ver:
                loc_file.write_text(json.dumps(rem_port, indent=2))
                hydrated = True

        # 2. Hydrate cloud_alert_cache.json (merge safely so cooldowns & last_update_id never regress)
        r_cache = subprocess.run(
            ["git", "show", f"origin/{LIVE_STATE_BRANCH}:state/cloud_alert_cache.json"],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
            timeout=6,
        )
        if r_cache.returncode == 0 and r_cache.stdout.strip():
            rem_cache = json.loads(r_cache.stdout)
            loc_file = state_dir / "cloud_alert_cache.json"
            loc_cache = {}
            if loc_file.exists():
                try:
                    loc_cache = json.loads(loc_file.read_text())
                except Exception:
                    loc_cache = {}

            merged_cd = {str(k): float(v) for k, v in (loc_cache.get("cooldowns") or {}).items()}
            for k, v in (rem_cache.get("cooldowns") or {}).items():
                merged_cd[str(k)] = max(float(v), merged_cd.get(str(k), 0.0))

            merged_keys = sorted(
                set(str(x) for x in (loc_cache.get("alerted_bar_keys") or []))
                | set(str(x) for x in (rem_cache.get("alerted_bar_keys") or []))
            )[-200:]

            merged_slots = dict(loc_cache.get("pending_alert_slots") or {})
            for sym, val in (rem_cache.get("pending_alert_slots") or {}).items():
                if isinstance(val, dict):
                    cur = merged_slots.get(sym)
                    if not cur or float(val.get("ts", 0.0)) >= float(cur.get("ts", 0.0)):
                        merged_slots[sym] = val

            merged = dict(rem_cache)
            merged["cooldowns"] = merged_cd
            merged["alerted_bar_keys"] = merged_keys
            merged["pending_alert_slots"] = merged_slots
            merged["last_update_id"] = max(
                int(loc_cache.get("last_update_id") or 0),
                int(rem_cache.get("last_update_id") or 0),
            )
            loc_digest = str(loc_cache.get("last_daily_digest_date") or "")
            rem_digest = str(rem_cache.get("last_daily_digest_date") or "")
            merged["last_daily_digest_date"] = max(loc_digest, rem_digest)
            loc_file.write_text(json.dumps(merged, indent=2))
            hydrated = True

        return hydrated
    except Exception as e:
        print(f"[LIVE-STATE HYDRATE WARN] {e}", flush=True)
        return False


def get_local_daemon_heartbeat_age(max_age_sec: float = 360.0) -> tuple[bool, float]:
    """
    Check if a local desktop daemon (`runner_id == 'local'`) pushed a fresh heartbeat recently.
    Checks `origin/live-state` first, then falls back to `origin/main`.
    """
    root = Path(__file__).resolve().parent
    try:
        for ref in (LIVE_STATE_BRANCH, "main"):
            subprocess.run(
                ["git", "fetch", "origin", ref, "--depth=1", "--quiet"],
                cwd=str(root),
                check=False,
                capture_output=True,
                timeout=10,
            )
            res = subprocess.run(
                ["git", "show", f"origin/{ref}:state.json"],
                cwd=str(root),
                check=False,
                capture_output=True,
                text=True,
                timeout=6,
            )
            if res.returncode == 0 and res.stdout:
                data = json.loads(res.stdout)
                if isinstance(data, dict) and data.get("runner_id") == "local":
                    hb = float(data.get("heartbeat_epoch") or 0.0)
                    if hb > 0:
                        age = max(0.0, time.time() - hb)
                        return (age <= max_age_sec), age
                return False, 999999.0
    except Exception:
        pass
    return False, 999999.0


def _ensure_live_state_worktree(repo_root: Path, wt_dir: Path) -> bool:
    """Create or refresh a dedicated git worktree checked out on the orphan `live-state` branch."""
    subprocess.run(
        ["git", "fetch", "origin", LIVE_STATE_BRANCH, "--depth=1", "--quiet"],
        cwd=str(repo_root),
        check=False,
        capture_output=True,
        timeout=15,
    )
    has_remote = _remote_branch_exists(repo_root, LIVE_STATE_BRANCH)

    if (wt_dir / ".git").exists():
        if has_remote:
            subprocess.run(
                ["git", "reset", "--hard", f"origin/{LIVE_STATE_BRANCH}"],
                cwd=str(wt_dir),
                check=False,
                capture_output=True,
                timeout=10,
            )
        return True

    if wt_dir.exists():
        shutil.rmtree(wt_dir, ignore_errors=True)
    subprocess.run(["git", "worktree", "prune"], cwd=str(repo_root), check=False, capture_output=True, timeout=8)

    if has_remote:
        add_cmd = ["git", "worktree", "add", "--force", "-B", LIVE_STATE_BRANCH, str(wt_dir), f"origin/{LIVE_STATE_BRANCH}"]
    else:
        add_cmd = ["git", "worktree", "add", "--orphan", "-b", LIVE_STATE_BRANCH, str(wt_dir)]

    res = subprocess.run(add_cmd, cwd=str(repo_root), check=False, capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        print(f"[LIVE-STATE WORKTREE WARN] {res.stderr.strip()}", flush=True)
        return False
    return True


def sync_state_to_git(controller=None, commit_msg: str | None = None) -> bool:
    """
    Commit and push live runtime state (`state.json`, `state/portfolio_state.json`,
    `state/cloud_alert_cache.json`) ONLY to the `live-state` orphan branch.
    Never touches `main`, so ZERO GitHub Pages builds are ever triggered!
    """
    lock = getattr(controller, "_git_lock", None)
    if lock is not None:
        lock.acquire()
    try:
        repo_root = getattr(controller, "_repo_root", None) or Path(__file__).resolve().parent
        if not (repo_root / ".git").exists():
            return False

        if controller is not None:
            controller._save_alert_cache()
            controller.export_static_cloud_dashboard()

        if not _ensure_live_state_worktree(repo_root, LIVE_STATE_WORKTREE):
            return False

        wt = LIVE_STATE_WORKTREE
        (wt / "state").mkdir(parents=True, exist_ok=True)
        files_to_sync = [
            (repo_root / "state.json", wt / "state.json"),
            (repo_root / "state" / "portfolio_state.json", wt / "state" / "portfolio_state.json"),
            (repo_root / "state" / "cloud_alert_cache.json", wt / "state" / "cloud_alert_cache.json"),
        ]
        staged_names = []
        for src, dst in files_to_sync:
            if src.exists():
                shutil.copy2(src, dst)
                staged_names.append(str(dst.relative_to(wt)))

        if not staged_names:
            return False

        subprocess.run(["git", "add"] + staged_names, cwd=str(wt), check=False, capture_output=True, timeout=10)
        diff = subprocess.run(["git", "diff", "--staged", "--quiet"], cwd=str(wt), check=False, timeout=5)
        if diff.returncode == 0:
            return False

        eng = getattr(getattr(controller, "orchestrator", None), "engine_label", "Krypton V5")
        msg = commit_msg or f"chore(live-state): sync {eng} cloud state"
        subprocess.run(["git", "commit", "-m", msg], cwd=str(wt), check=False, capture_output=True, timeout=10)

        for attempt in range(2):
            ps = subprocess.run(
                ["git", "push", "origin", f"HEAD:{LIVE_STATE_BRANCH}"],
                cwd=str(wt),
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            )
            if ps.returncode == 0:
                return True
            if attempt == 0:
                # Re-fetch & rebase once if another runner pushed concurrently
                subprocess.run(
                    ["git", "fetch", "origin", LIVE_STATE_BRANCH, "--depth=1", "--quiet"],
                    cwd=str(wt),
                    check=False,
                    capture_output=True,
                    timeout=12,
                )
                rb = subprocess.run(
                    ["git", "rebase", "-X", "theirs", f"origin/{LIVE_STATE_BRANCH}"],
                    cwd=str(wt),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if rb.returncode != 0:
                    subprocess.run(["git", "rebase", "--abort"], cwd=str(wt), check=False, capture_output=True, timeout=5)
                    # Force-refresh files on top of remote HEAD as final fallback
                    subprocess.run(
                        ["git", "reset", "--hard", f"origin/{LIVE_STATE_BRANCH}"],
                        cwd=str(wt),
                        check=False,
                        capture_output=True,
                        timeout=10,
                    )
                    for src, dst in files_to_sync:
                        if src.exists():
                            shutil.copy2(src, dst)
                    subprocess.run(["git", "add"] + staged_names, cwd=str(wt), check=False, capture_output=True, timeout=10)
                    subprocess.run(["git", "commit", "-m", msg], cwd=str(wt), check=False, capture_output=True, timeout=10)
            else:
                print(f"[LIVE-STATE PUSH WARN] {ps.stderr.strip()}", flush=True)
        return False
    except Exception as e:
        print(f"[LIVE-STATE SYNC ERR] {e}", flush=True)
        return False
    finally:
        if lock is not None:
            lock.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="BTCC AI Trading Agent Cloud Runner")
    parser.add_argument("--timeframe", default="4h", help="Timeframe to scan (default: 4h)")
    parser.add_argument(
        "--duration-minutes",
        type=float,
        default=0.0,
        help="0 = single cloud pass & exit; >0 = short Telegram polling window for N minutes",
    )
    parser.add_argument(
        "--send-summary",
        action="store_true",
        help="Force-send the full simplified signal sheet to Telegram on startup",
    )
    parser.add_argument(
        "--git-sync",
        action="store_true",
        help="Sync live state to the dedicated `live-state` branch (zero GitHub Pages builds)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    if args.git_sync:
        hydrate_from_live_state(repo_root)

    from gui_dashboard import DashboardController

    controller = DashboardController(port=8765)
    controller.runner_id = "cloud"
    controller.timeframe = args.timeframe

    print(
        f"☁️ Starting BTCC Cloud Scanner | Timeframe: {controller.timeframe} | "
        f"Alert Threshold: {controller.alert_confidence_threshold}% | Duration: {args.duration_minutes}m"
    )

    local_alive, hb_age = get_local_daemon_heartbeat_age()
    dirty = False
    if local_alive and not args.send_summary:
        print(
            f"🟢 Local daemon active (heartbeat {hb_age:.0f}s ago) — entering hot-standby mode "
            "to prevent split-brain Telegram polling & duplicate alerts."
        )
        if args.duration_minutes <= 0:
            return
    else:
        # 1. Process any pending Telegram messages/commands first
        if controller.orchestrator.telegram.token:
            if controller.orchestrator.telegram.poll_commands(controller.handle_telegram_command):
                controller._save_alert_cache()
                dirty = True

        # 2. Run full 12-asset market scan (auto-sends active alerts, +2R pyramids, & 1x/day heartbeat digest)
        controller.run_single_scan()
        dirty = True

        # 3. Poll again in case a message arrived during scan
        if controller.orchestrator.telegram.token:
            if controller.orchestrator.telegram.poll_commands(controller.handle_telegram_command):
                controller._save_alert_cache()

    if args.send_summary and controller.orchestrator.telegram.is_configured:
        controller.orchestrator.telegram.send_message(controller.build_simple_telegram_sheet())

    if args.duration_minutes <= 0:
        if args.git_sync and dirty:
            sync_state_to_git(controller)
        print(f"✅ Single cloud scan pass completed ({len(controller.asset_cards)} assets).")
        return

    # Short Telegram reply window — pushes ONLY once at end (or immediately if a user command changes state)
    end_time = time.time() + (args.duration_minutes * 60.0)
    last_scan = time.time()
    last_hb_check = time.time()
    while time.time() < end_time:
        time.sleep(4)
        if time.time() - last_hb_check >= 60.0:
            last_hb_check = time.time()
            local_alive, hb_age = get_local_daemon_heartbeat_age()
        if local_alive:
            continue
        if controller.orchestrator.telegram.token:
            if controller.orchestrator.telegram.poll_commands(controller.handle_telegram_command):
                controller._save_alert_cache()
                dirty = True
                if args.git_sync:
                    sync_state_to_git(controller, commit_msg="chore(live-state): sync Telegram command update")
                    dirty = False
        # Only re-scan during extended manual sessions (every 5 min, not every 60s)
        if time.time() - last_scan >= 300.0:
            last_scan = time.time()
            controller.run_single_scan()
            dirty = True

    if args.git_sync and dirty:
        sync_state_to_git(controller)

    print("☁️ Cloud session completed cleanly.")


if __name__ == "__main__":
    main()
