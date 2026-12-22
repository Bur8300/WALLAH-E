# P1 pilot deneyleri (Colab, 04.11.2026)

Proposal'daki pilot sayılarını üreten kodlar. Orijinal klasör silindiği için
22.12.2026'da oturum kaydından kurtarıldı; o tarihten sonra yeniden çalıştırılmadı.

| Dosya | İş |
|---|---|
| `setup_openvla.sh` | OpenVLA + LIBERO kurulumu. Pilotta adım adım yapılan düzeltmelerin birleştirilmiş hali; tek parça olarak hiç çalıştırılmadı. |
| `smoke_inner.py` | Simülatör ve GPU kontrolü |
| `pilot_openvla.py` | LIBERO-10 rollout'ları, kontrol hızı ve hidden state kaydı |
| `start_all.py` | 5 paralel worker, 10 görev x 5 deneme |
| `analyze.py` | Başarı oranı ve basit probe'un AUROC'u |
| `setup_lr.sh`, `start_smol.py` | SmolVLA kurulumu ve `lerobot-eval` koşusu |

Sıra: `setup_openvla.sh` -> `smoke_inner.py` -> `start_all.py` -> `analyze.py`.
Yollar Colab'a göre sabit: dosyalar `/content/` altında olmalı.
`start_all.py` ve `start_smol.py` Colab'ın Python'u ile, diğer `.py` dosyaları
`/content/venv/bin/python` ile çalışır.

## Sonuçlar

- OpenVLA-7B: 28/50 (%56). Görev 0-9: 3, 5, 3, 1, 2, 4, 3, 3, 2, 2 (5 üzerinden).
- Tek worker: 4.8 Hz, 127 ms/adım, ~15.5 GB VRAM (tek episode ölçümü).
- Basit probe AUROC (episode'un %25/50/75/100'ü): 0.425 / 0.425 / 0.372 / 0.385; sinyal yok.
- SmolVLA: 21/50 (%42).

Hidden state `.npy` dosyaları, `summary.json`, loglar ve videolar indirilmedi;
Colab VM'i kapanınca silindi. Gerekirse pilot yeniden koşulmalı.
