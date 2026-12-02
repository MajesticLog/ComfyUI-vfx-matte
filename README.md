# ComfyUI-vfx-matte

Isoler les **FX d'eau générés** (embruns, gerbes, écume, éléments) dans des plans **hybrides** : une plaque réelle retravaillée par un modèle vidéo génératif (LTX-2.5). On veut obtenir un **alpha réel** et des **passes de compositing séparées**, comme en production, au lieu d'un rendu IA « tout ou rien ».

> État : **R&D, étape 0 terminée sur un plan de référence**. Des scripts Python produisent déjà des passes EXR multicouches exploitables dans Nuke. Le pack de nœuds ComfyUI est la prochaine étape d'intégration.

---

## Le problème

Quand on ajoute des éclaboussures à un plan d'océan avec un modèle vidéo, celui-ci **réécrit toute l'image** : la couleur dérive, le grain change, il y a du micro-mouvement et toute la surface de l'eau est régénérée. On ne peut donc :
- ni détourer les gerbes ;
- ni récupérer les pixels natifs (ciel, bateaux du fond).

Une simple différence avec la plaque donne des résultats médiocres.

Le besoin réel :
- **surface de l'eau** : régénérée, isolée par un masque de zone ;
- **gerbes / embruns** devant des zones natives : **alpha réel** et couleur prémultipliée ;
- **écume** et **éléments** (ici des tentacules et un bateau projeté) : passes séparées.

## Plan de référence : W5C

- Une plaque d'océan verticale (1088×1920, 121 images à 24 i/s) avec des cargos au fond et un bateau au premier plan.
- Des **tentacules** surgissent de l'eau et projettent le bateau.
- Le rendu est fait par LTX-2.5 à partir d'une référence composée (plaque + tentacules + bateau animé).

## Ce qui fonctionne aujourd'hui

### 1. Matte par LTX Alpha Gen (local, 16 Go de VRAM)

- **Modèle** : IC-LoRA officiel Lightricks `ltx-2.5-22b-ic-lora-alpha-gen-0.9` (accès sur demande, LTX-2 Community License) sur la base **distillée NVFP4**.
- **Workflow** : généré depuis l'exemple officiel par [`matting/make_alphagen_workflow.py`](matting/make_alphagen_workflow.py), puis enregistré dans [`matting/workflows/W5C_alphagen_distilled_nvfp4.json`](matting/workflows/W5C_alphagen_distilled_nvfp4.json). Modifications :
  - transformer NVFP4 ;
  - sigmas distillés manuels (8 pas) ;
  - suppression propre d'une entrée de sous-graphe ;
  - sortie **PNG 16 bits sans perte** du matte.
- **Durée** : environ 15 min pour 121 images sur une RTX 5080 Laptop (16 Go). Ne pas lancer ComfyUI avec `--highvram` : on manque alors de mémoire.

### 2. Comp « plaque par défaut »

Les pixels générés ne sont utilisés que là où c'est justifié ([`matting/w5c_comp_v3.py`](matting/w5c_comp_v3.py)).

| Étape | Méthode |
|---|---|
| Étalonnage | Courbe par canal par **appariement de quantiles** (512), apprise sur les pixels à α≈0 de tout le plan. Appliquée à 50 % sur les éléments opaques, pour ne pas noircir les tentacules. |
| Plancher statique | Le voile immobile du matte (brume du fond) est retiré comme une couche de voile : `α' = (α − f)/(1 − f)`. `f` est le minimum glissant sur ±12 images. |
| Protection des cargos | Poids gaussien vertical, sans bord dur, pour ne pas faire de coupures rectangulaires. |
| **Porte de différence** | Un alpha faible n'est gardé que là où le rendu étalonné diffère vraiment de la plaque. Mesure : 70 à 90 % du voile d'Alpha Gen se trouvait là où rendu ≈ plaque. |
| Zone d'eau | Masque animé tiré du matte, dilaté, adouci et lissé dans le temps. |
| Dé-mélange | `fx = clip(rendu − (1−α)·fond, 0, α)`, puis `final = fx + (1−α)·fond` |

**Preuve des pixels** ([`matting/pixel_proof.py`](matting/pixel_proof.py)) : on compare l'image finale à la plaque, pixel par pixel. Moyenne des pixels **identiques au bit près** à la plaque :

| Version | Pixels natifs (moyenne sur 121 images) |
|---|---|
| v1 (ligne de comp fixe) | 41,3 % |
| v2 (plaque par défaut) | 69,3 % |
| v3 (sans coupures rectangulaires) | 68,2 % |
| **v3 + porte de différence** | **73,1 %** (88,9 % au-dessus de l'horizon) |

### 3. Passes de production en EXR multicouche

[`matting/w5c_passes.py`](matting/w5c_passes.py) écrit un EXR par image (`passes.####.exr`, half float, linéaire, ZIP). Les calques sont nommés pour être lus directement par un `Shuffle` dans Nuke :

| Calque | Contenu |
|---|---|
| `plate` | plaque native, identique au bit près |
| `background` | fond propre : plaque, avec l'eau générée dans la zone d'eau (vrai bateau effacé) |
| `water_fx` | eau générée étalonnée (RGBA, A = zone d'eau) |
| `tentacles`, `boat`, `spray`, `foam` | éléments en **RGBA prémultiplié** |
| `graded` | rendu LTX étalonné complet |
| `mattes` | ID : R tentacules, G bateau, B embruns, A écume |

- **Principe** : on multiplie l'alpha doux d'Alpha Gen par une identité par élément. Cette identité vient des **couches de la référence** données à LTX, reconstruites au bit près par [`matting/w5c_ref_layers.py`](matting/w5c_ref_layers.py). LTX garde le cadrage au pixel près.
  - Les embruns sont ce qu'aucun objet n'explique.
  - L'écume est leur partie à la surface de l'eau.
- **Contrôle** :
  - `Σ passes + (1−α)·background` redonne le comp (95 % de pixels identiques, écart maximal 20/255 dans les fondus de la zone d'eau) ;
  - `plate` est identique au bit près.
- **Dans Nuke** : `Read`, un `Shuffle` par calque, puis chaque élément en `Merge (over)` sur `background`.

## Limites connues

- **Un seul alpha** : chaque pixel appartient à un seul élément. Il n'y a pas de couches superposées ; la brume devant un tentacule part dans la passe tentacules. Il faudrait Omnimatte ou un modèle entraîné.
- **Voile sur la mer** : Alpha Gen voit de la transparence dans la texture des vagues. La mesure montre une corrélation nulle avec l'éclaircissement de l'eau. La porte de différence ne peut pas trier ce voile, puisque LTX réécrit toute l'eau.
- **Séparation écume / embruns** : elle se fait par la hauteur dans l'image. C'est une approximation.
- **Paramètres propres à W5C** : ellipse du bateau, hauteur des cargos, ligne d'horizon. Ils supposent une caméra fixe, et un plan en mouvement (drone) demandera de les adapter.

## Feuille de route

Tâches détaillées et prochaines étapes : [`TODO.md`](TODO.md).

0. **Tests sans entraînement** : LTX Alpha Gen ✅. Generative Omnimatte et keying de secours restent à faire.
1. **Dataset synthétique Blender** (FLIP Fluids compilé localement, gratuit) :
   - paires avec et sans FX ;
   - EXR multicouches : RGBA des embruns, écume, Cryptomatte, surface de l'eau ;
   - dérive volontaire de type LTX entre la plaque et le composite.
2. **Option A** : réseau de matting léger **conditionné par la plaque** (entrée : plaque + rendu ; sortie : alpha, FX prémultipliés, écume). Étape 2 bis : fine-tuning Omnimatte.
3. **Option B** : IC-LoRA LTX qui génère directement composite, alpha et FX.
4. **Pack de nœuds ComfyUI** reproduisant les passes : Grade Match, Matte Cleanup, Element Split, Water Zone, Write Multilayer EXR, Pixel Proof.

## Installation (scripts)

- Python 3.13 ; dépendances dans [`requirements.txt`](requirements.txt) : av, numpy, OpenEXR, pillow.
- `ffmpeg` dans le PATH, pour les vidéos d'aperçu.
- Pour le matte : ComfyUI avec [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo), LTX-2.5 22B distillé NVFP4, et le LoRA Alpha Gen (accès sur demande).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy config.example.toml config.local.toml   # puis adapter les chemins (non versionné)
$env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python.exe matting\w5c_ref_layers.py     # couches de la référence
.venv\Scripts\python.exe matting\w5c_comp_v3.py        # comp + porte de différence (--no-gate pour l'ancien)
.venv\Scripts\python.exe matting\pixel_proof.py --comp data\composed\W5C_v3\preview --out data\composed\W5C_v3\preuve_pixels --matte png
.venv\Scripts\python.exe matting\w5c_passes.py --check # EXR multicouches
```

Les médias (plaques, rendus, mattes, EXR) ne sont **pas** versionnés. Les chemins de la machine (dossier ComfyUI, sorties) sont lus dans `config.local.toml` par [`matting/config.py`](matting/config.py).

## Compilation de FLIP Fluids (étape 1)

Le simulateur [FLIP Fluids](https://github.com/rlguy/Blender-FLIP-Fluids) 1.8.9 est compilé depuis ses sources (moteur MIT, add-on GPLv3). Les binaires « Demo » publiés sur GitHub ajoutent un filigrane aux maillages ; le code source n'en contient pas.

- Compilateur : MSVC (Visual Studio Build Tools), avec CMake et Ninja fournis par Visual Studio. Le support MSVC est prévu par le CMakeLists du projet.
- Sans Alembic (`-DWITH_ALEMBIC=OFF`) : il ne sert qu'à l'export Alembic expérimental, inutile ici.
- Script : [`blender/build_flip_msvc.bat`](blender/build_flip_msvc.bat), avec les sources dans `third_party/Blender-FLIP-Fluids` (non versionné). Zipper ensuite `build/bl_flip_fluids/flip_fluids_addon`, puis l'installer dans Blender ≥ 4.5 par *Preferences > Add-ons > Install from Disk*.
- Certains antivirus mettent en quarantaine l'exécutable de test de CMake (`CMakeCXXCompilerId.exe`, détection générique). Si la configuration échoue, exclure le dossier `build` de l'analyse.

## Licences et données

- Tout reste gratuit et open source.
- **LTX-2.5 / Alpha Gen** : LTX-2 Community License. Un modèle entraîné sur des sorties LTX en devient un « dérivé ». On n'entraîne donc **pas** l'option A sur des mattes Alpha Gen : le dataset viendra de Blender.
- Les plaques de ce plan ne sont pas distribuées ici.

## Organisation

```
matting/        scripts du matte, du comp et des passes ; workflow ComfyUI
blender/        (étape 1) scripts bpy de simulation et de rendu
data/           médias locaux, non versionnés
iclora/         (option B, plus tard)
```
