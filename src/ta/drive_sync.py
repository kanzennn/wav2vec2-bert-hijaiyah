"""Salin log, hasil per unit, dan checkpoint ke folder Google Drive selama training (untuk Colab).

Training tetap menulis ke disk lokal (cepat); `DriveMirror` menyalinnya ke `<mirror>/<run_id>/` pada dua saat:
- akhir tiap epoch: checkpoint unit yang sedang dilatih + log;
- akhir tiap unit (sifat, seed, cv/test/ligo, fold): prediksi dan riwayat unit itu, lalu checkpoint-nya dihapus.

Bila sesi terputus, `python -m ta.train --resume <run_id> --mirror <folder>` menyalin balik isi Drive ke disk lokal
dan melanjutkan dari epoch terakhir yang lengkap.

Checkpoint di Drive memakai nama per epoch (`<unit>.ep3.pt`, `<unit>.best_ep2.pt`) dan sidecar JSON berisi ukuran dan
SHA-256. Sidecar ditulis terakhir, jadi salinan yang terpotong tidak pernah dianggap sah; pemulihan mundur ke
checkpoint sebelumnya (default menyimpan 2 terakhir).
"""
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

LOG_NAME = "train.log"


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _copy(src, dst):
    """Salin lewat berkas sementara lalu rename, supaya nama akhirnya tidak pernah menunjuk berkas setengah jadi."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _discard(path):
    """Kosongkan lalu hapus: Drive memindahkan berkas terhapus ke Sampah, dan isinya masih memakan kuota."""
    if path.exists():
        path.write_bytes(b"")
        path.unlink()


def _check_mounted(root):
    """Tanpa mount, /content/drive hanya folder biasa di VM dan ikut hilang bersama sesinya."""
    if Path(root).as_posix().startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise SystemExit("Google Drive belum di-mount; jalankan drive.mount('/content/drive') dulu")


class DriveMirror:
    def __init__(self, root, run_dir, keep=2):
        _check_mounted(root)
        self.run_dir, self.dest, self.keep = Path(run_dir), Path(root) / Path(run_dir).name, keep
        self.ckpts = self.dest / "checkpoints"
        self.dest.mkdir(parents=True, exist_ok=True)

    def _safely(self, what, fn):
        """Gangguan Drive (kuota penuh, koneksi) tidak boleh mematikan training; cukup beri peringatan jelas."""
        t = time.time()
        try:
            fn()
            print(f"  [drive] {what} tersimpan ({time.time() - t:.0f}s)", flush=True)
        except OSError as e:
            print(f"  [drive] PERINGATAN: {what} GAGAL disimpan ke Drive: {e}", flush=True)

    def _sync_small(self):
        """Semua berkas selain checkpoint yang baru atau berubah (log, config, metrik, prediksi)."""
        files = [p for p in self.run_dir.rglob("*") if p.is_file() and not p.name.endswith(".tmp")
                 and p.relative_to(self.run_dir).parts[0] != "checkpoints"]
        # JSON unit = tanda unit selesai, jadi disalin setelah CSV-nya
        for p in sorted(files, key=lambda p: (p.suffix == ".json", p.as_posix())):
            d = self.dest / p.relative_to(self.run_dir)
            if not d.exists() or d.stat().st_size != p.stat().st_size or d.stat().st_mtime < p.stat().st_mtime:
                _copy(p, d)

    def sync(self, what="log dan hasil"):
        self._safely(what, self._sync_small)

    def save_checkpoint(self, ckpt, epoch, best_path=None, best_epoch=0):
        """Dipanggil setelah checkpoint epoch ditulis ke disk lokal."""
        def run():
            key, meta = ckpt.stem, {"epoch": epoch, "files": {}}
            pairs = {f"{key}.ep{epoch}.pt": ckpt}
            if best_path is not None and best_epoch:
                pairs[f"{key}.best_ep{best_epoch}.pt"] = best_path
            for name, src in pairs.items():
                d = self.ckpts / name
                info = {"size": src.stat().st_size, "sha256": sha256(src), "local": src.name}
                if not (d.exists() and any(m["files"].get(name) == info for m in self._sidecars(key))):
                    _copy(src, d)
                meta["files"][name] = info
            side = self.ckpts / f"{key}.ep{epoch}.json"
            side.with_name(side.name + ".part").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            os.replace(side.with_name(side.name + ".part"), side)
            self._prune(key, self.keep)
            self._sync_small()
        self._safely(f"checkpoint {ckpt.stem} epoch {epoch}", run)

    def unit_done(self, key):
        def run():
            self._sync_small()
            self._prune(key, 0)
        self._safely(f"hasil unit {key}", run)

    def _sidecars(self, key):
        """Sidecar unit ini, epoch terbaru dulu."""
        out = []
        for p in self.ckpts.glob(f"{key}.ep*.json"):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return sorted(out, key=lambda m: -m["epoch"])

    def _prune(self, key, keep):
        kept = self._sidecars(key)[:keep]
        names = {n for m in kept for n in m["files"]} | {f"{key}.ep{m['epoch']}.json" for m in kept}
        for p in list(self.ckpts.glob(f"{key}.*")):
            if p.name not in names:
                _discard(p)

    def restore(self):
        """Salin balik run dari Drive ke disk lokal; tiap unit memakai checkpoint terbaru yang utuh."""
        if not (self.dest / "run_args.json").exists():
            raise SystemExit(f"run {self.dest.name} tidak ada di {self.dest.parent}")
        for p in self.dest.rglob("*"):
            rel = p.relative_to(self.dest)
            if p.is_file() and rel.parts[0] != "checkpoints" and p.suffix != ".part":
                _copy(p, self.run_dir / rel)
        for meta in (self.run_dir / "units").glob("*.json"):
            csv = meta.with_suffix(".csv")
            if not csv.exists() or csv.stat().st_size == 0:
                meta.unlink()      # unit tidak lengkap: dilatih ulang
        keys = {m.group(1) for p in self.ckpts.glob("*.json") if (m := re.fullmatch(r"(.+)\.ep\d+\.json", p.name))}
        for key in sorted(keys):
            if (self.run_dir / "units" / f"{key}.json").exists():
                continue
            for m in self._sidecars(key):
                if self._restore_checkpoint(m):
                    print(f"  [drive] checkpoint {key} epoch {m['epoch']} dipulihkan", flush=True)
                    break
                print(f"  [drive] checkpoint {key} epoch {m['epoch']} tidak utuh, coba yang sebelumnya", flush=True)

    def _restore_checkpoint(self, meta):
        local = self.run_dir / "checkpoints"
        for name, info in meta["files"].items():
            src = self.ckpts / name
            if not src.exists() or src.stat().st_size != info["size"]:
                return False
            _copy(src, local / info["local"])
            if sha256(local / info["local"]) != info["sha256"]:
                for i in meta["files"].values():
                    (local / i["local"]).unlink(missing_ok=True)
                return False
        return True


def find_unfinished(root, suffix):
    """run_id terbaru di folder mirror yang namanya berakhiran `suffix` dan belum selesai (tanpa metrics.json)."""
    runs = [p.name for p in Path(root).glob(f"*_{suffix}")
            if (p / "run_args.json").exists() and not (p / "metrics.json").exists()]
    return max(runs, default=None)


class _Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, s):
        self.file.write(s)
        self.file.flush()
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log(run_dir):
    """Gandakan stdout dan stderr ke run_dir/train.log (ditambahkan, jadi log sesi sebelumnya tetap ada)."""
    f = open(Path(run_dir) / LOG_NAME, "a", encoding="utf-8")
    sys.stdout, sys.stderr = _Tee(sys.stdout, f), _Tee(sys.stderr, f)
