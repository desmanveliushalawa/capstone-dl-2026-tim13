"""Model Autoencoder (AE) untuk Klasifikasi 8 Gestur Tangan Meja 5V.
NIM: 123450114 (Desman Velius Halawa - Tim 13)

Penggunaan:
    python models/123450114/run.py --seed 1
    python models/123450114/run.py --seed 1 --final
    python models/123450114/run.py --seed 1 --ablation end2end       # End-to-end tanpa pre-training
    python models/123450114/run.py --seed 1 --ablation nobottleneck   # Tanpa bottleneck (63D -> classifier)
    python models/123450114/run.py --seed 1 --ablation G1 --geser 1   # Geser label
    python models/123450114/run.py --seed 1 --ablation S1             # Split per partisipan
    python models/123450114/run.py --seeds 1 2 3                      # 3 seed konfigurasi akhir
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "ae"                                   # cnn | tl | rnn | trf | ae


def _geser_label(kondisi: np.ndarray, geser: int) -> np.ndarray:
    """Geser label kondisi: kondisi k dipasangkan dengan frame k+geser."""
    return kondisi + geser


def _siapkan_split(data_detail: dict, split_mode: str, lipat: str | None = None):
    """Siapkan indeks latih/validasi sesuai mode split."""
    if split_mode == "S0":
        # Acak 10% (tidak per partisipan)
        from src.common import split
        n = len(data_detail["y_latih"]) + len(data_detail["y_validasi"])
        X_all = np.concatenate([data_detail["X_latih"], data_detail["X_validasi"]], axis=0)
        y_all = np.concatenate([data_detail["y_latih"], data_detail["y_validasi"]], axis=0)
        tr_idx, va_idx = split.indeks(n, porsi_val=0.1, seed=2026)
        return {
            "X_latih": X_all[tr_idx], "y_latih": y_all[tr_idx],
            "X_validasi": X_all[va_idx], "y_validasi": y_all[va_idx],
            "peserta_latih": data_detail["peserta_latih"][tr_idx] if len(data_detail["peserta_latih"]) == n else None,
            "peserta_validasi": data_detail["peserta_validasi"][va_idx] if len(data_detail["peserta_validasi"]) == n else None,
            "kondisi_latih": data_detail["kondisi_latih"][tr_idx] if len(data_detail["kondisi_latih"]) == n else None,
            "kondisi_validasi": data_detail["kondisi_validasi"][va_idx] if len(data_detail["kondisi_validasi"]) == n else None,
        }
    else:  # S1 - per partisipan (default GroupKFold)
        return data_detail


def latih_dan_prediksi(seed: int, final: bool, ablation: str = "pretrain", geser: int = 0,
                       latent_dim: int = 16, split_mode: str = "S1",
                       lipat: str | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Melatih Autoencoder (rekonstruksi laten) + Classifier Head untuk prediksi gestur.
    
    Args:
        ablation: "pretrain" (pre-train MSE + fine-tune, default) | "end2end" (end-to-end CE only)
        geser: jumlah geser untuk ablation G (0, 1, 2, 3)
        latent_dim: dimensi bottleneck (16 default, 63 untuk nobottleneck)
        split_mode: "S0" (acak 10%) | "S1" (per partisipan GroupKFold)
    """
    import torch
    import torch.nn as nn

    # 1. Reproduksibilitas seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 2. Muat data melalui protokol resmi tim yang dibekukan
    if lipat is None:
        Xtr, ytr, Xva, _, Xte, _ = data.muat()

        # Standarisasi per koordinat memakai statistik data latih saja (sesuai PROTOKOL.md)
        Xtr_np = np.asarray(Xtr, dtype=np.float32)
        Xva_np = np.asarray(Xva, dtype=np.float32)
        mu = Xtr_np.mean(axis=0, keepdims=True)
        sd = np.where(Xtr_np.std(axis=0, keepdims=True) < 1e-6, 1.0, Xtr_np.std(axis=0, keepdims=True))
        Xtr_np = (Xtr_np - mu) / sd
        Xva_np = (Xva_np - mu) / sd
        Xte_np = (np.asarray(Xte, dtype=np.float32) - mu) / sd if Xte is not None else None
        ytr = ytr
    else:
        # GroupKFold per partisipan
        _, d = data.muat_detail(lipat=lipat)
        d = _siapkan_split(d, split_mode, lipat)
        Xtr_np = np.asarray(d["X_latih"], dtype=np.float32)
        Xva_np = np.asarray(d["X_validasi"], dtype=np.float32)
        Xte_np = np.asarray(d["X_uji"], dtype=np.float32) if final else None
        ytr = d["y_latih"]
        # Standarisasi sudah dilakukan di muat_detail

    def ke_tensor(arr: np.ndarray | None) -> torch.Tensor | None:
        if arr is None:
            return None
        return torch.tensor(arr, dtype=torch.float32).reshape(len(arr), -1)

    X_train = ke_tensor(Xtr_np)
    y_train = torch.tensor(np.asarray(ytr), dtype=torch.long)
    X_val = ke_tensor(Xva_np)
    X_test = ke_tensor(Xte_np) if final and Xte_np is not None else None

    in_dim = X_train.shape[1]  # 21 titik x 3 koordinat = 63 fitur
    num_classes = 8            # 8 gestur tangan statis

    # 3. Definisi Arsitektur Autoencoder
    #    Encoder: 63 -> 32 -> latent_dim (representasi laten tahan noise getaran sensor)
    #    Decoder: latent_dim -> 32 -> 63 (rekonstruksi titik koordinat)
    #    Classifier: latent_dim -> 8 (klasifikasi gestur berbasis representasi laten)
    class AutoencoderGesture(nn.Module):
        def __init__(self, in_features: int = 63, latent_dim: int = 16, n_classes: int = 8):
            super().__init__()
            self.latent_dim = latent_dim
            self.encoder = nn.Sequential(
                nn.Linear(in_features, 32),
                nn.ReLU(),
                nn.Linear(32, latent_dim),
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 32),
                nn.ReLU(),
                nn.Linear(32, in_features),
            )
            self.classifier = nn.Linear(latent_dim, n_classes)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z = self.encoder(x)
            x_rec = self.decoder(z)
            logits = self.classifier(z)
            return z, x_rec, logits

    model = AutoencoderGesture(in_features=in_dim, latent_dim=latent_dim, n_classes=num_classes)

    # 4. Pelatihan - dua mode ablation
    batch_size = 32
    n_samples = len(X_train)
    
    use_pretrain = (ablation != "end2end")
    
    if use_pretrain:
        # Tahap 1: Pre-training Rekonstruksi Autoencoder (Unsupervised)
        # Tujuan: Memaksa bottleneck laten mempelajari struktur koordinat tangan yang valid
        opt_recon = torch.optim.AdamW(
            list(model.encoder.parameters()) + list(model.decoder.parameters()),
            lr=0.005,
            weight_decay=1e-4,
        )
        criterion_recon = nn.MSELoss()

        pretrain_epochs = 40

        model.train()
        for _ in range(pretrain_epochs):
            perm = torch.randperm(n_samples)
            for i in range(0, n_samples, batch_size):
                b_idx = perm[i : i + batch_size]
                batch_x = X_train[b_idx]

                opt_recon.zero_grad()
                _, x_rec, _ = model(batch_x)
                loss_rec = criterion_recon(x_rec, batch_x)
                loss_rec.backward()
                opt_recon.step()

    # Tahap 2: Supervised Fine-Tuning + Training Classifier Head
    # Tujuan: Menyesuaikan representasi laten untuk memisahkan 8 kelas gestur
    opt_cls = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_recon = nn.MSELoss()
    finetune_epochs = 40

    for _ in range(finetune_epochs):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            b_idx = perm[i : i + batch_size]
            batch_x = X_train[b_idx]
            batch_y = y_train[b_idx]

            opt_cls.zero_grad()
            _, x_rec, logits = model(batch_x)
            loss_rec = criterion_recon(x_rec, batch_x)
            loss_cls = criterion_cls(logits, batch_y)
            # Joint loss: utamakan klasifikasi sambil tetap menjaga regularisasi rekonstruksi
            total_loss = loss_cls + (0.1 * loss_rec if use_pretrain else 0.0)
            total_loss.backward()
            opt_cls.step()

    # 6. Evaluasi / Inferensi
    model.eval()
    with torch.no_grad():
        _, _, logits_val = model(X_val)
        pred_val = logits_val.argmax(dim=1).numpy()

        pred_test = None
        if final and X_test is not None:
            _, _, logits_te = model(X_test)
            pred_test = logits_te.argmax(dim=1).numpy()

    print(
        f"[{NIM}|{JALUR}] sumber={data.sumber_aktif()} | ablation={ablation} latent_dim={latent_dim} geser={geser} split={split_mode} | "
        f"input_train={tuple(X_train.shape)} | input_val={tuple(X_val.shape)} | "
        f"output={tuple(logits_val.shape)} | pred_val={pred_val.shape}"
    )
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="beberapa seed sekali jalan; hasil tiap seed ditulis ke berkas terpisah")
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--ablation", default="pretrain", choices=["pretrain", "end2end", "nobottleneck", "G0", "G1", "G2", "G3", "S0", "S1"],
                    help="varian ablation: pretrain/end2end (pre-training), nobottleneck (63D), G0-G3 (geser), S0/S1 (split)")
    ap.add_argument("--geser", type=int, default=0, choices=[0, 1, 2, 3],
                    help="Jumlah geser kondisi untuk ablation G (0=tidak geser)")
    ap.add_argument("--latent-dim", type=int, default=16,
                    help="Dimensi bottleneck laten (16 default, 63 untuk nobottleneck)")
    ap.add_argument("--split-mode", default="S1", choices=["S0", "S1"],
                    help="Mode split: S0=acak 10%, S1=per partisipan GroupKFold")
    ap.add_argument("--lipat", default=None, help="GroupKFold: partisipan yang menjadi uji, mis. P04")
    a = ap.parse_args()
    
    # Validasi kombinasi ablation
    if a.ablation.startswith("G") and a.geser == 0:
        a.geser = int(a.ablation[1])
    if a.ablation == "nobottleneck":
        a.latent_dim = 63
    if a.ablation.startswith("S"):
        a.split_mode = a.ablation

    seeds = a.seeds if a.seeds else [a.seed]
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        t0 = time.time()
        pred_val, pred_test = latih_dan_prediksi(seed, a.final, a.ablation, a.geser,
                                                  a.latent_dim, a.split_mode, a.lipat)
        durasi = time.time() - t0
        
        # Nama file dengan tag ablation
        ablation_tag = f"_{a.ablation}"
        if a.ablation.startswith("G") and a.geser > 0:
            ablation_tag += f"_geser{a.geser}"
        if a.ablation == "nobottleneck":
            ablation_tag += f"_latent{a.latent_dim}"
        if a.ablation.startswith("S"):
            ablation_tag += f"_{a.split_mode}"
        if a.lipat:
            ablation_tag += f"_lipat{a.lipat}"
        
        np.save(out / f"pred_val{ablation_tag}_seed{seed}.npy", np.asarray(pred_val))
        perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR,
                    "--seed", str(seed), "--pred-val", str(out / f"pred_val{ablation_tag}_seed{seed}.npy"),
                    "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
        if pred_test is not None:
            np.save(out / f"pred_test{ablation_tag}_seed{seed}.npy", np.asarray(pred_test))
            perintah += ["--pred-test", str(out / f"pred_test{ablation_tag}_seed{seed}.npy")]

        subprocess.run(perintah, check=True, cwd=AKAR, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


if __name__ == "__main__":
    main()