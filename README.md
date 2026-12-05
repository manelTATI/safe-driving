# Safe Driving Radar (tâche WP4 : vitesse)

## Où tout se passe
Rien à installer sur le PC. Ouvrir `colab_radar.ipynb` dans Google Colab (GPU) :
il récupère ce dépôt GitHub, lit/écrit les données dans Google Drive
(`MyDrive/safe_driving_radar/`) et enchaîne toutes les étapes ci-dessous.
Les données et les poids ne vont jamais sur GitHub (voir `.gitignore`).

## Installation (seulement hors Colab)
    pip install -r requirements.txt

## Étapes
1. Filmer depuis un point fixe en hauteur (caméra immobile).
2. `python scripts/extract_frames.py videos/ data/frames`
3. Roboflow : annoter la classe `plate`, découper par vidéo, exporter au format YOLOv8.
4. Colab : `yolo detect train data=data.yaml model=yolov8n.pt epochs=60 imgsz=640`
   puis copier `best.pt` vers `weights/plate.pt`.
5. Découper les caractères : `python scripts/crop_chars.py crop data/roboflow data/chars_raw`,
   taper le texte de chaque plaque dans `data/chars_raw/plates.csv`, puis
   `python scripts/crop_chars.py sort data/chars_raw data/chars`
   (rangement dans `data/chars/{train,val,test}/{0..9,tunis}/`, séparé par vidéo ;
   viser environ 2000 caractères). Ensuite `python train_cnn.py`.
6. Calibrer : mesurer 4 points au sol et remplir `config.yaml`.
7. `python main.py videos/test.mp4`  (`--anonymize` avant toute diffusion ;
   les visages ne sont pas floutés par ce code).

## Évaluation de la vitesse
Faire passer une voiture à vitesse connue (GPS), à plusieurs vitesses,
et calculer l'erreur moyenne absolue en km/h.

## Tests
    python tests/test_core.py
